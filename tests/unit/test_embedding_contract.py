import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from embeddings.indexer import query_embedding_index, require_compatible_contract
from embeddings.providers import qwen_batch_with_contract


CONTRACT = {"schema_version": 1, "id": "sha256:" + "a" * 64, "dimensions": 2,
            "input_prompt_hash": "sha256:" + "b" * 64}


class EmbeddingContractTests(unittest.TestCase):
    def test_equal_width_different_model_or_prompt_is_rejected(self):
        for key in ("id", "input_prompt_hash"):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "identity changed"):
                require_compatible_contract(CONTRACT, {**CONTRACT, key: "sha256:" + "c" * 64})

    def test_legacy_index_requires_rebuild_before_sending_query(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "old"
            directory.mkdir()
            (directory / "embedding_index.json").write_text(json.dumps({
                "provider": "qwen", "model": "text", "dimensions": 2,
                "documents": [], "vector_format": "dense"
            }))
            with patch("embeddings.indexer.qwen_batch_with_contract") as backend:
                with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                    query_embedding_index(Path(root), "old", "query")
                backend.assert_not_called()

    def test_inference_response_width_must_agree_with_contract(self):
        response = {"embedding_contract": CONTRACT, "data": [{"index": 0, "embedding": [1.0]}]}
        with patch("embeddings.providers._qwen_response", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "width"):
                qwen_batch_with_contract(["hello"], "text")
