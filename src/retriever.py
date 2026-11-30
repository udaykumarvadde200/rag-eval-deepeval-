import os
import re
import glob

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import get_embeddings

load_dotenv()

DATA_DIR = "data"
DB_DIR = "chroma_store"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 120


# ---------------------------------------------------------------------------
# FILLER CLEANING — remove conversational noise from lecture VTT transcripts.
# This directly attacks the Contextual Relevancy score by removing irrelevant
# statements (greetings, fillers, classroom management) that the DeepEval
# claim-level relevancy judge would otherwise penalise.
# ---------------------------------------------------------------------------

# Full-line patterns: lines that are PURELY filler (removed entirely)
_FILLER_LINE_PATTERNS = re.compile(
    r"^("
    r"hi guys?[.,!]?|hello[.,!]?|good (?:morning|afternoon|evening)[.,!]?"
    r"|hey[.,!]?|okay[.,!]?|ok[.,!]?|fine[.,!]?|good[.,!]?"
    r"|right[.,!]?|alright[.,!]?|correct[.,!]?"
    r"|thank you[.,!]?|thanks[.,!]?"
    r"|am i audible\??|can you (?:see|hear) (?:my screen|me)\??"
    r"|let(?:'s| us) wait.*|we are waiting.*"
    r"|(?:just|around) \w+ (?:people|guys?) (?:are )?(?:there|here).*"
    r"|i (?:am|will) shar(?:e|ing) (?:my )?screen.*"
    r"|tell me if you can see.*"
    r"|any (?:other )?questions\??"
    r"|more than sufficient[.,!]?"
    r"|nice[.,!]?"
    r")$",
    re.IGNORECASE,
)

# Inline filler phrases: removed from within otherwise-useful sentences
_INLINE_FILLER = re.compile(
    r"\b("
    r"so basically|you know what I(?: a|')m saying|you know"
    r"|basically|right so|okay so|so like|like you know"
    r"|isn(?:'t|t) it|na|hai na"
    r"|I mean|kind of|sort of"
    r"|let me tell you|let me explain"
    r"|as I (?:said|mentioned|told you)"
    r")\b",
    re.IGNORECASE,
)

# Repeated consecutive words ("the the", "so so")
_REPEATED_WORDS = re.compile(r"\b(\w+)(?:\s+\1){1,}\b", re.IGNORECASE)

# Excessive whitespace
_MULTI_SPACE = re.compile(r"\s{2,}")


def clean_transcript_text(text: str) -> str:
    """Clean conversational filler from a concatenated VTT transcript."""
    # Split into sentences (roughly) for line-level filtering
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = []
    for sent in sentences:
        stripped = sent.strip()
        if not stripped:
            continue
        # Remove pure-filler lines
        if _FILLER_LINE_PATTERNS.match(stripped):
            continue
        # Remove inline filler phrases
        stripped = _INLINE_FILLER.sub("", stripped)
        # Remove repeated consecutive words
        stripped = _REPEATED_WORDS.sub(r"\1", stripped)
        # Collapse whitespace
        stripped = _MULTI_SPACE.sub(" ", stripped).strip()
        if stripped and len(stripped) > 3:
            cleaned.append(stripped)
    return " ".join(cleaned)


# 1. LOAD ---- read each transcript, strip timestamps + clean filler
def load_transcripts():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line == "WEBVTT" or "-->" in line:
                    continue
                lines.append(line)
        text = " ".join(lines)

        # Clean conversational filler to improve chunk quality
        text = clean_transcript_text(text)

        session = re.search(r"Session[ _]*(\d+)", path).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def load_store():
    embeddings = get_embeddings()

    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    ).split_documents(docs)

    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what is regression testing?")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")