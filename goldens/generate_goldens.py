r"""
goldens/generate_goldens.py — Generate new synthetic RAG goldens from `data/*.vtt`
using DeepEval's Synthesizer backed by the local Ollama judge (`qwen2.5:7b`).

Usage:
    .\.venv\Scripts\python.exe goldens/generate_goldens.py --num-chunks 10 --out goldens/generated_goldens.json
"""

import argparse
import glob
import json
import os
import random
import re
from pathlib import Path

from dotenv import load_dotenv
from deepeval.synthesizer import Synthesizer
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

from src.config import get_judge_model

load_dotenv()


def load_chunks_with_sources() -> list[tuple[str, str]]:
    """Load, clean, and chunk `data/*.vtt`, keeping each chunk's source session."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    pairs: list[tuple[str, str]] = []
    for path in sorted(glob.glob("data/*.vtt")):
        name = Path(path).stem
        m = re.search(r"Session\s+\d+", name, re.IGNORECASE)
        source = m.group(0) if m else name
        with open(path, encoding="utf-8") as f:
            lines = [
                ln.strip()
                for ln in f
                if ln.strip() and ln.strip() != "WEBVTT" and "-->" not in ln
            ]
        text = " ".join(lines)
        for chunk in splitter.split_text(text):
            if len(chunk.strip()) >= 200:
                pairs.append((chunk, source))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic RAG goldens locally.")
    parser.add_argument("--num-chunks", type=int, default=10, help="Number of chunks to sample.")
    parser.add_argument(
        "--out",
        default="goldens/generated_goldens.json",
        help="Output JSON path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    random.seed(args.seed)
    all_pairs = load_chunks_with_sources()
    sample = random.sample(all_pairs, min(args.num_chunks, len(all_pairs)))
    contexts = [[chunk] for chunk, _ in sample]
    sources = [src for _, src in sample]

    synthesizer = Synthesizer(model=get_judge_model(), async_mode=False)
    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=True,
        max_goldens_per_context=1,
    )

    rows = []
    for i, g in enumerate(goldens, 1):
        src = sources[i - 1] if i - 1 < len(sources) else "unknown"
        rows.append(
            {
                "id": f"gen_{i:03d}",
                "query": g.input,
                "ideal_answer": g.expected_output,
                "source": src,
            }
        )

    os.makedirs(Path(args.out).parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(rows)} draft goldens -> {args.out}")
    print("Review every entry for grounding before promoting into a benchmark dataset.")


if __name__ == "__main__":
    main()
