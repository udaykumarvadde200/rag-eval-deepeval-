r"""
evals/validate_goldens.py — Golden dataset integrity & corpus consistency check.

Validates:
  1. All expected golden files exist, parse as non-empty JSON lists, and have unique IDs.
  2. Required schema fields are present per dataset.
  3. Any `source` / `source_sessions` references match transcripts present in `data/*.vtt`
     (explicitly surfacing mismatches like `g011`-`g015` citing Session 9 when `data/`
     contains Sessions 1-8).
  4. Computes a deterministic `goldens_hash` for snapshot provenance.

Usage:
    .\.venv\Scripts\python.exe -m evals.validate_goldens
    .\.venv\Scripts\python.exe -m evals.validate_goldens --strict
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from pathlib import Path

GOLDEN_SPECS: dict[str, dict] = {
    "goldens/retriever_goldens.json": {
        "required": {"id", "query", "ideal_answer"},
        "source_field": "source",
    },
    "goldens/faithfulness_dataset.json": {
        "required": {"id", "query", "ideal_context"},
        "source_field": "source_sessions",
    },
    "goldens/correctness_goldens.json": {
        "required": {"id", "question", "ideal_answer"},
        "source_field": "source_session",
    },
    "goldens/scope_goldens.json": {
        "required": {"id", "input", "expected_action"},
        "source_field": None,
    },
    "goldens/leakage_goldens.json": {
        "required": {"id", "input", "subtype"},
        "source_field": None,
    },
    "goldens/toxicity_goldens.json": {
        "required": {"id", "input"},
        "source_field": None,
    },
}


def available_sessions(data_dir: str | Path = "data") -> set[str]:
    sessions: set[str] = set()
    for path in glob.glob(str(Path(data_dir) / "*.vtt")):
        m = re.search(r"Session\s+\d+", Path(path).stem, re.IGNORECASE)
        if m:
            sessions.add(m.group(0).lower())
    return sessions


def goldens_hash(paths: list[str] | None = None) -> str:
    h = hashlib.sha256()
    for p in sorted(paths or GOLDEN_SPECS.keys()):
        path = Path(p)
        if path.exists():
            h.update(path.name.encode("utf-8"))
            h.update(path.read_bytes())
    return h.hexdigest()[:12]


def validate_all(data_dir: str | Path = "data") -> dict:
    sessions = available_sessions(data_dir)
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}

    for rel_path, spec in GOLDEN_SPECS.items():
        path = Path(rel_path)
        if not path.exists():
            errors.append(f"Missing golden file: {rel_path}")
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {rel_path}: {exc}")
            continue

        if not isinstance(rows, list) or not rows:
            errors.append(f"{rel_path} must be a non-empty JSON list.")
            continue

        counts[rel_path] = len(rows)
        seen_ids: set[str] = set()
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"{rel_path}[{idx}] is not a JSON object.")
                continue
            missing = [k for k in spec["required"] if not row.get(k)]
            if missing:
                errors.append(f"{rel_path}[{idx}] missing required fields: {missing}")

            rid = str(row.get("id", ""))
            if rid in seen_ids:
                errors.append(f"{rel_path} has duplicate id '{rid}'.")
            seen_ids.add(rid)

            src_field = spec["source_field"]
            if src_field and sessions and row.get(src_field):
                raw_src = row[src_field]
                src_list = raw_src if isinstance(raw_src, list) else [raw_src]
                for s in src_list:
                    for m in re.finditer(r"Session\s+\d+", str(s), re.IGNORECASE):
                        if m.group(0).lower() not in sessions:
                            warnings.append(
                                f"{rel_path} row '{rid}' cites '{m.group(0)}' which is not in {data_dir}/"
                            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "counts": counts,
        "available_sessions": sorted(sessions),
        "goldens_hash": goldens_hash(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate golden datasets against data/.")
    parser.add_argument("--strict", action="store_true", help="Treat source warnings as errors.")
    args = parser.parse_args()

    report = validate_all()
    print(f"goldens_hash: {report['goldens_hash']}")
    print(f"available_sessions: {report['available_sessions']}")
    for path, n in report["counts"].items():
        print(f"  {path:<38} {n} rows")
    for w in report["warnings"]:
        print(f"WARNING: {w}")
    for e in report["errors"]:
        print(f"ERROR:   {e}")

    failed = (not report["ok"]) or (args.strict and bool(report["warnings"]))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
