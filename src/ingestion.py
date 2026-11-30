"""
src/ingestion.py — Per-user voice & document ingestion into ChromaDB.

Supports:
  - Audio files (.mp3, .wav, .m4a, .ogg, .webm, .flac, .aac) via local
    faster-whisper (CPU int8, so it never competes with qwen2.5:7b for 6 GB VRAM)
  - Text / transcript / PDF files (.txt, .md, .vtt, .pdf)

Chunks are stored in a dedicated `user_uploads` Chroma collection under
`chroma_store/` tagged with `user_id` and `file_id` so each signed-in user's
uploads stay private and isolated from other users and from the base course store.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_embeddings

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".flac", ".aac"}
TEXT_EXTENSIONS = {".txt", ".md", ".vtt"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | TEXT_EXTENSIONS | PDF_EXTENSIONS

CHROMA_DIR = "chroma_store"
USER_UPLOADS_COLLECTION = "user_uploads"
DEFAULT_META_DIR = Path("uploads_meta")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")

_whisper_model = None
_uploads_store: Chroma | None = None


def _get_whisper_model():
    """Load faster-whisper lazily on CPU int8 to preserve GPU VRAM for qwen2.5:7b."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )
    return _whisper_model


def get_uploads_store(persist_dir: str = CHROMA_DIR) -> Chroma:
    """Return the dedicated Chroma collection for per-user uploaded files."""
    global _uploads_store
    if _uploads_store is None or persist_dir != CHROMA_DIR:
        store = Chroma(
            collection_name=USER_UPLOADS_COLLECTION,
            persist_directory=persist_dir,
            embedding_function=get_embeddings(),
        )
        if persist_dir == CHROMA_DIR:
            _uploads_store = store
        return store
    return _uploads_store


def _safe_user_id(user_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (user_id or "default").strip()).strip("_")
    return slug[:64] or "default"


def _clean_vtt(raw: str) -> str:
    """Strip WebVTT headers and timestamps into clean readable prose."""
    lines: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s == "WEBVTT" or "-->" in s or re.fullmatch(r"\d+", s):
            continue
        lines.append(s)
    return "\n".join(lines)


def extract_text_from_bytes(filename: str, content: bytes) -> tuple[str, str]:
    """Extract plain text from audio, PDF, VTT, or text bytes.

    Returns (extracted_text, kind) where kind is 'audio' | 'pdf' | 'text'.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext in AUDIO_EXTENSIONS:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            model = _get_whisper_model()
            segments, _info = model.transcribe(str(tmp_path), beam_size=5)
            transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        finally:
            tmp_path.unlink(missing_ok=True)
        return transcript.strip(), "audio"

    if ext in PDF_EXTENSIONS:
        from pypdf import PdfReader
        import io

        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip()), "pdf"

    raw_text = content.decode("utf-8", errors="replace")
    if ext == ".vtt":
        return _clean_vtt(raw_text), "text"
    return raw_text.strip(), "text"


class UserUploadManager:
    """Manages per-user uploaded file metadata and ChromaDB vector indexing."""

    def __init__(
        self,
        meta_dir: str | Path = DEFAULT_META_DIR,
        chroma_dir: str = CHROMA_DIR,
    ):
        self.meta_dir = Path(meta_dir)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir = chroma_dir
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )

    def _manifest_path(self, user_id: str) -> Path:
        return self.meta_dir / f"{_safe_user_id(user_id)}.json"

    def list_files(self, user_id: str) -> list[dict[str, Any]]:
        path = self._manifest_path(user_id)
        if not path.exists():
            return []
        try:
            return list(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            return []

    def _save_manifest(self, user_id: str, items: list[dict[str, Any]]) -> None:
        self._manifest_path(user_id).write_text(
            json.dumps(items, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def ingest_bytes(
        self,
        user_id: str,
        filename: str,
        content: bytes,
    ) -> dict[str, Any]:
        """Transcribe/parse uploaded bytes, chunk, embed into Chroma, and record manifest."""
        text, kind = extract_text_from_bytes(filename, content)
        if not text:
            raise ValueError(f"No speech or text content could be extracted from '{filename}'.")

        file_id = uuid.uuid4().hex[:12]
        chunks = self.splitter.split_text(text)
        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "user_id": user_id,
                    "file_id": file_id,
                    "filename": filename,
                    "kind": kind,
                    "chunk_index": idx,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

        store = get_uploads_store(self.chroma_dir)
        store.add_documents(docs)

        entry = {
            "file_id": file_id,
            "filename": filename,
            "kind": kind,
            "chunks": len(docs),
            "chars": len(text),
            "preview": text[:220] + ("..." if len(text) > 220 else ""),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        items = self.list_files(user_id)
        items.insert(0, entry)
        self._save_manifest(user_id, items)
        return entry

    def delete_file(self, user_id: str, file_id: str) -> bool:
        items = self.list_files(user_id)
        remaining = [item for item in items if item.get("file_id") != file_id]
        if len(remaining) == len(items):
            return False

        store = get_uploads_store(self.chroma_dir)
        store.delete(where={"$and": [{"user_id": user_id}, {"file_id": file_id}]})
        self._save_manifest(user_id, remaining)
        return True

    def search(self, query: str, user_id: str, k: int = 10) -> list[Document]:
        if not self.list_files(user_id):
            return []
        store = get_uploads_store(self.chroma_dir)
        return store.similarity_search(query, k=k, filter={"user_id": user_id})
