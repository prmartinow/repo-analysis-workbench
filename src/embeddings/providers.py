from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Iterable, List, Sequence


DEFAULT_HASHING_MODEL = "hashing-tfidf-v2"
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"
DEFAULT_QWEN_MODEL = "text"
OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"
DEFAULT_QWEN_EMBEDDINGS_URL = "http://127.0.0.1:18200/v1/embeddings"


def resolve_embedding_provider(provider: str | None = None, model: str | None = None) -> dict[str, object]:
    normalized = (provider or os.environ.get("REPO_ANALYSIS_EMBEDDING_PROVIDER") or "qwen").strip().lower()
    model_name = (model or os.environ.get("REPO_ANALYSIS_EMBEDDING_MODEL") or "").strip() or None

    if normalized in {"auto", ""}:
        normalized = "qwen"

    if normalized == "openai":
        return {
            "provider": "openai",
            "model": model_name or DEFAULT_OPENAI_MODEL,
            "model_backed": True,
        }

    if normalized in {"qwen", "qwen-local", "local-qwen"}:
        return {
            "provider": "qwen",
            "model": model_name or DEFAULT_QWEN_MODEL,
            "model_backed": True,
        }

    if normalized == "hashing":
        return {
            "provider": "hashing",
            "model": model_name or DEFAULT_HASHING_MODEL,
            "model_backed": False,
        }

    raise ValueError(f"Unsupported embedding provider: {provider or normalized}")


def openai_embeddings_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def qwen_embeddings_url() -> str:
    return os.environ.get("REPO_ANALYSIS_QWEN_EMBEDDINGS_URL", DEFAULT_QWEN_EMBEDDINGS_URL)


def qwen_embeddings_available() -> bool:
    return bool(qwen_embeddings_url())


def embed_with_openai(texts: Sequence[str], model: str) -> List[List[float]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    request = urllib.request.Request(
        OPENAI_EMBEDDINGS_URL,
        data=json.dumps({"input": list(texts), "model": model}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=None) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI embeddings request failed: {exc.code} {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI embeddings request failed: {exc}") from exc

    data = payload.get("data", [])
    vectors = [item.get("embedding", []) for item in sorted(data, key=lambda item: int(item.get("index", 0)))]
    if len(vectors) != len(texts):
        raise RuntimeError("OpenAI embeddings response size did not match request size")
    return [normalize_dense_vector([float(value) for value in vector]) for vector in vectors]


def _qwen_response(texts: Sequence[str], model: str, *, headers: dict[str, object] | None = None) -> dict:
    request_headers = {
        "Content-Type": "application/json",
        "X-Caller": "repo-analysis",
        "X-Workload": "batch",
    }
    for key, value in (headers or {}).items():
        if value is None:
            continue
        request_headers[str(key)] = str(value)

    request = urllib.request.Request(
        qwen_embeddings_url(),
        data=json.dumps({"input": list(texts), "model": model}).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=None) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qwen embeddings request failed: {exc.code} {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Qwen embeddings request failed: {exc}") from exc

    return payload


def qwen_vectors(payload: dict, size: int) -> List[List[float]]:
    rows = sorted(payload.get("data", []), key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(size)):
        raise RuntimeError("Embedding response indices do not match request inputs")
    return [normalize_dense_vector(row["embedding"]) for row in rows]


def check_contract(contract: dict) -> None:
    if not isinstance(contract, dict) or contract.get("schema_version") != 1:
        raise RuntimeError("Local embedding identity is missing. Rebuild the index against a contract-aware service.")
    for key in ("id", "input_prompt_hash"):
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", str(contract.get(key, ""))):
            raise RuntimeError(f"Local embedding identity has an invalid {key}")
    if not isinstance(contract.get("dimensions"), int) or contract["dimensions"] <= 0:
        raise RuntimeError("Local embedding identity has invalid dimensions")


def qwen_batch_with_contract(texts: Sequence[str], model: str, *, headers=None):
    payload = _qwen_response(texts, model, headers=headers)
    contract = payload.get("embedding_contract")
    check_contract(contract)
    vectors = qwen_vectors(payload, len(texts))
    if any(len(vector) != contract["dimensions"] for vector in vectors):
        raise RuntimeError("Local embedding width does not match the embedding contract")
    return vectors, contract


def embed_with_qwen(texts: Sequence[str], model: str, *, headers: dict[str, object] | None = None) -> List[List[float]]:
    return qwen_vectors(_qwen_response(texts, model, headers=headers), len(texts))


def normalize_dense_vector(vector: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0 for _ in vector]
    return [float(value) / norm for value in vector]
