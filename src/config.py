"""
src/config.py — Central model & runtime configuration for local RAG + DeepEval.

All chat, embedding, and DeepEval judge settings live here so the pipeline and
evaluation scripts share the same 6 GB VRAM-safe configuration (single 4-bit
7B model, num_ctx=4096, sequential DeepEval execution).
"""

import os
from dotenv import load_dotenv
from deepeval.evaluate import AsyncConfig
from deepeval.models import OllamaModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b")
OLLAMA_JUDGE_MODEL = os.getenv("OLLAMA_JUDGE_MODEL", "qwen2.5:7b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0"))

HF_EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")


def get_chat_llm(
    temperature: float | None = None,
    num_ctx: int | None = None,
) -> ChatOllama:
    """Return the local Ollama chat model for RAG generation."""
    return ChatOllama(
        model=OLLAMA_CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_TEMPERATURE if temperature is None else temperature,
        num_ctx=OLLAMA_NUM_CTX if num_ctx is None else num_ctx,
    )


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the local Hugging Face embedding model for ChromaDB."""
    return HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)


def get_judge_model(temperature: float = 0.0) -> OllamaModel:
    """Return the local DeepEval Ollama judge model."""
    return OllamaModel(
        model=OLLAMA_JUDGE_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        generation_kwargs={"num_ctx": OLLAMA_NUM_CTX},
    )


def get_eval_async_config() -> AsyncConfig:
    """Run DeepEval metrics sequentially to avoid thrashing 6 GB VRAM."""
    return AsyncConfig(run_async=False)
