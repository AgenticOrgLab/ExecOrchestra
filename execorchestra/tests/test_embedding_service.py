"""Exercise the service with a CPU test model and no external server."""
import asyncio
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "separate embedding service dependencies not installed")
class EmbeddingServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import embedding_server
        cls.service = embedding_server

    def test_pinned_identity_matches_framework_template(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/embedding_release.example.json").read_text())['runtime']
        self.assertEqual(self.service.REVISION, config['revision'])
        self.assertEqual(self.service.DIMENSION, config['output_dimension'])
        self.assertEqual(self.service.MAX_TOKENS, config['max_tokens'])
        self.assertEqual(self.service.MODEL_ID, config['api_model_id'])

    def test_no_model_is_loaded_on_import(self):
        self.assertEqual(self.service.state, {})
        with self.assertRaises(self.service.HTTPException) as caught:
            self.service.health()
        self.assertEqual(caught.exception.status_code, 503)

    def test_request_requires_private_key(self):
        body = self.service.EmbeddingRequest(model=self.service.MODEL_ID, input="hello")
        with patch.dict('os.environ', {"SGAR_EMBEDDING_API_KEY": "service-test-only"}):
            with self.assertRaises(self.service.HTTPException) as caught:
                self.service.embeddings(body, authorization="Bearer wrong-key")
        self.assertEqual(caught.exception.status_code, 401)

    def test_dimensions_and_encoding_are_checked_before_inference(self):
        for values in [{"dimensions": 1024}, {"encoding_format": "base64"}, {"model": "other"}]:
            body = self.service.EmbeddingRequest(**{"model": self.service.MODEL_ID, "input": "hello", **values})
            with patch.dict('os.environ', {"SGAR_EMBEDDING_API_KEY": "service-test-only"}):
                with self.assertRaises(self.service.HTTPException) as caught:
                    self.service.embeddings(body, authorization="Bearer service-test-only")
            self.assertEqual(caught.exception.status_code, 400)

    def test_request_size_is_bounded_before_inference(self):
        for inputs in [[], ["hello"] * 65]:
            body = self.service.EmbeddingRequest(model=self.service.MODEL_ID, input=inputs)
            with patch.dict('os.environ', {"SGAR_EMBEDDING_API_KEY": "service-test-only"}):
                with self.assertRaises(self.service.HTTPException) as caught:
                    self.service.embeddings(body, authorization="Bearer service-test-only")
            self.assertEqual(caught.exception.status_code, 400)

    def test_startup_requires_explicit_allocation(self):
        async def attempt():
            async with self.service.lifespan(None):
                self.fail("model must not start without an allocation")
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Slurm GPU allocation"):
                asyncio.run(attempt())

    @contextmanager
    def running_service(self, cache_capacity=None):
        import torch
        from fastapi.testclient import TestClient
        from transformers import AutoModel, AutoTokenizer

        calls = []
        tensor = torch.tensor

        def tokenize(inputs, **kwargs):
            return {"input_ids": [list(text.encode("utf-8")) for text in inputs]}

        def forward(input_ids):
            calls.append(bytes(input_ids[0].tolist()).decode("utf-8"))
            hidden = torch.zeros((1, input_ids.shape[1], self.service.DIMENSION))
            hidden[:, :, 0] = input_ids.cumsum(dim=1)
            hidden[:, :, 1] = 1
            return SimpleNamespace(last_hidden_state=hidden)

        model = Mock(side_effect=forward)
        model.config.hidden_size = self.service.DIMENSION
        model.to.return_value = model
        model.eval.return_value = model
        environment = {
            "SGAR_EMBEDDING_API_KEY": "service-test-only",
            "SGAR_EMBEDDING_DEDICATED_GPU": "1",
        }
        if cache_capacity is not None:
            environment["SGAR_EMBEDDING_CACHE_MAX_ENTRIES"] = str(cache_capacity)
        with (
            patch.dict("os.environ", environment, clear=True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch, "tensor", side_effect=lambda values, *, device: tensor(values)),
            patch.object(AutoTokenizer, "from_pretrained", return_value=tokenize),
            patch.object(AutoModel, "from_pretrained", return_value=model),
            TestClient(self.service.app, headers={"Authorization": "Bearer service-test-only"}) as client,
        ):
            yield client, calls

    def post_embeddings(self, client, inputs, **kwargs):
        return client.post(
            "/v1/embeddings", json={"model": self.service.MODEL_ID, "input": inputs}, **kwargs,
        )

    def test_disabled_cache_keeps_all_inference_calls(self):
        for capacity in (None, 0):
            with self.subTest(capacity=capacity), self.running_service(capacity) as (client, calls):
                inputs = ["one", "two", "one"]
                first = self.post_embeddings(client, inputs)
                second = self.post_embeddings(client, inputs)
                self.assertEqual(first.status_code, 200)
                self.assertEqual(second.content, first.content)
                self.assertEqual(calls, inputs + inputs)
                payload = first.json()
                self.assertEqual([row["index"] for row in payload["data"]], [0, 1, 2])
                self.assertEqual(payload["data"][0]["embedding"], payload["data"][2]["embedding"])
                self.assertNotEqual(payload["data"][0]["embedding"], payload["data"][1]["embedding"])
                self.assertEqual(payload["usage"], {"prompt_tokens": 9, "total_tokens": 9})

    def test_cache_hits_preserve_mixed_response_and_skip_inference(self):
        inputs = ["two", "one", "three", "two"]
        with self.running_service() as (client, calls):
            expected = self.post_embeddings(client, inputs)
            self.assertEqual(expected.status_code, 200)
            self.assertEqual(calls, inputs)

        with self.running_service(4) as (client, calls):
            self.assertEqual(self.post_embeddings(client, "one").status_code, 200)
            hit = self.post_embeddings(client, ["one", "one"])
            self.assertEqual(hit.status_code, 200)
            self.assertEqual(calls, ["one"])

            mixed = self.post_embeddings(client, inputs)
            self.assertEqual(mixed.status_code, 200)
            self.assertEqual(mixed.content, expected.content)
            self.assertEqual(calls, ["one", "two", "three"])

            denied = self.post_embeddings(client, "one", headers={"Authorization": "Bearer invalid"})
            self.assertEqual(denied.status_code, 401)
            self.assertEqual(self.post_embeddings(client, ["one", ""]).status_code, 400)
            self.assertEqual(calls, ["one", "two", "three"])

    def test_cache_evicts_old_entries_and_starts_empty_again(self):
        with self.running_service(2) as (client, calls):
            for text in ("one", "two", "one", "three", "one", "two"):
                self.assertEqual(self.post_embeddings(client, text).status_code, 200)
            self.assertEqual(calls, ["one", "two", "three", "two"])

        with self.running_service(2) as (client, calls):
            self.assertEqual(self.post_embeddings(client, "two").status_code, 200)
            self.assertEqual(calls, ["two"])

    def test_invalid_cache_capacity_is_rejected_at_startup(self):
        async def attempt():
            async with self.service.lifespan(None):
                self.fail("model must not start with an invalid cache capacity")

        for capacity in ("-1", "4097", "invalid"):
            with self.subTest(capacity=capacity), patch.dict("os.environ", {
                "SGAR_EMBEDDING_CACHE_MAX_ENTRIES": capacity,
                "SGAR_EMBEDDING_API_KEY": "service-test-only",
                "SGAR_EMBEDDING_DEDICATED_GPU": "1",
            }, clear=True):
                with self.assertRaisesRegex(RuntimeError, "SGAR_EMBEDDING_CACHE_MAX_ENTRIES"):
                    asyncio.run(attempt())
