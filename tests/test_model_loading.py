"""실제 모델·네트워크·기억 DB 없이 로딩 경로를 확인한다."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import config
import model_loading
import prepare_models


class CacheMissError(Exception):
    pass


class ModelLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.revision = "a" * 40
        self.cache_dir = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="baby-model-cache-")))
        self.snapshot = self.cache_dir / "models--sentence-transformers--model/snapshots" / self.revision
        self.hub = types.ModuleType("huggingface_hub")
        self.hub.hf_hub_download = Mock(return_value=str(self.snapshot / "modules.json"))
        self.hub.snapshot_download = Mock(return_value=str(self.snapshot))
        errors = types.ModuleType("huggingface_hub.errors")
        errors.LocalEntryNotFoundError = CacheMissError
        constants = types.ModuleType("huggingface_hub.constants")
        constants.HF_HUB_CACHE = str(self.cache_dir)
        self.sentence_transformers = types.ModuleType("sentence_transformers")
        self.constructor = Mock(return_value=object())
        self.sentence_transformers.SentenceTransformer = self.constructor
        self.enterContext(patch.dict(sys.modules, {
            "huggingface_hub": self.hub,
            "huggingface_hub.errors": errors,
            "huggingface_hub.constants": constants,
            "sentence_transformers": self.sentence_transformers,
        }))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(config, "USE_LOCAL_MODEL_CACHE_ONLY", True))
        self.enterContext(patch.object(config, "EMBEDDING_MODEL_REVISION", None))
        self.enterContext(patch.object(config, "VLM_MODEL_REVISION", None))
        self.enterContext(patch.dict(os.environ, {"SENTENCE_TRANSFORMERS_HOME": str(self.cache_dir)}))

    def cache_main(self, repo_id: str) -> Path:
        repo_dir = self.cache_dir / ("models--" + repo_id.replace("/", "--"))
        ref = repo_dir / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(self.revision, encoding="utf-8")
        return repo_dir

    def test_embedding_load_is_explicitly_offline_and_uses_the_cached_revision(self) -> None:
        def check_offline(**kwargs):
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertTrue(kwargs["local_files_only"])
            return str(self.snapshot / "modules.json")

        self.hub.hf_hub_download.side_effect = check_offline
        encoder = model_loading.load_embedding_model()
        self.assertIs(encoder, self.constructor.return_value)
        self.constructor.assert_called_once_with(
            config.EMBEDDING_MODEL_NAME, local_files_only=True, revision=self.revision,
        )

    def test_missing_manifest_stops_before_a_fallback_model_can_be_created(self) -> None:
        error = CacheMissError("modules.json is not cached")
        self.hub.hf_hub_download.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "python prepare_models.py embedding") as raised:
            model_loading.load_embedding_model()
        self.assertIs(raised.exception.__cause__, error)
        self.assertIn(config.EMBEDDING_MODEL_NAME, str(raised.exception))
        self.constructor.assert_not_called()

    def test_missing_weights_also_report_the_preparation_command(self) -> None:
        error = CacheMissError("weights are not cached")
        self.constructor.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "python prepare_models.py embedding") as raised:
            model_loading.load_embedding_model()
        self.assertIs(raised.exception.__cause__, error)

    def test_library_failures_are_not_misreported_as_missing_downloads(self) -> None:
        for error in (ImportError("unsupported dependency"), OSError("incompatible model weights")):
            with self.subTest(error=type(error).__name__):
                self.constructor.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    model_loading.load_embedding_model()
                self.assertIs(raised.exception, error)

    def test_local_model_paths_do_not_contact_the_hub(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baby-model-") as directory:
            self.enterContext(patch.object(config, "EMBEDDING_MODEL_NAME", directory))
            with self.assertRaisesRegex(FileNotFoundError, "modules.json"):
                model_loading.load_embedding_model()
            self.constructor.assert_not_called()
            Path(directory, "modules.json").write_text("[]", encoding="utf-8")
            model_loading.load_embedding_model()
            self.constructor.assert_called_once_with(directory, local_files_only=True)
            self.assertEqual(model_loading.resolve_visual_model_path(directory), directory)
            self.hub.hf_hub_download.assert_not_called()
            self.hub.snapshot_download.assert_not_called()

    def test_vision_resolves_a_local_snapshot_with_the_offline_policy(self) -> None:
        result = model_loading.resolve_visual_model_path(config.VLM_MODEL_PATH)
        self.assertEqual(result, str(self.snapshot))
        kwargs = self.hub.snapshot_download.call_args.kwargs
        self.assertEqual(kwargs["repo_id"], config.VLM_MODEL_PATH)
        self.assertTrue(kwargs["local_files_only"])
        self.assertIn("*.safetensors", kwargs["allow_patterns"])
        self.assertNotIn("*.onnx", kwargs["allow_patterns"])
        error = CacheMissError("missing model shard")
        self.hub.snapshot_download.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "python prepare_models.py vision") as raised:
            model_loading.resolve_visual_model_path(config.VLM_MODEL_PATH)
        self.assertIs(raised.exception.__cause__, error)

    def test_preparation_reuses_the_revision_and_does_not_start_baby(self) -> None:
        # 모델 파일이 없어도 refs/main은 남아 있을 수 있다.
        self.cache_main(model_loading._embedding_repo_id())
        modules_before = set(sys.modules)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            prepare_models.main(["embedding"])
        kwargs = self.constructor.call_args.kwargs
        self.assertEqual(kwargs["revision"], self.revision)
        self.assertEqual(kwargs["device"], "cpu")
        self.assertFalse(kwargs["local_files_only"])
        self.assertNotIn("HF_HUB_OFFLINE", os.environ)
        self.assertIn(self.revision, output.getvalue())
        self.assertFalse({"main", "emotion", "memory"} & (set(sys.modules) - modules_before))
        self.hub.hf_hub_download.assert_called_once()
        self.assertEqual(self.hub.hf_hub_download.call_args.kwargs["revision"], self.revision)
        self.hub.snapshot_download.assert_not_called()

    def test_vision_preparation_downloads_the_cached_revision_without_loading_weights(self) -> None:
        self.cache_main(config.VLM_MODEL_PATH)
        self.snapshot.mkdir(parents=True)
        (self.snapshot / "config.json").write_text("{}", encoding="utf-8")
        (self.snapshot / "model.safetensors").touch()
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_models.main(["vision"])
        kwargs = self.hub.snapshot_download.call_args.kwargs
        self.assertEqual(kwargs["repo_id"], config.VLM_MODEL_PATH)
        self.assertEqual(kwargs["revision"], self.revision)
        self.assertFalse(kwargs["local_files_only"])
        self.constructor.assert_not_called()

    def test_sha_only_cache_is_not_treated_as_a_first_download(self) -> None:
        repo_path = self.cache_dir / ("models--" + model_loading._embedding_repo_id().replace("/", "--"))
        snapshot = repo_path / "snapshots" / self.revision
        snapshot.mkdir(parents=True)
        manifest = snapshot / "modules.json"
        manifest.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "model revision in config.py"):
            prepare_models.main(["embedding"])
        self.hub.hf_hub_download.assert_not_called()
        self.constructor.assert_not_called()
        self.assertEqual(manifest.read_text(encoding="utf-8"), "[]")
        self.assertFalse((repo_path / "refs").exists())

    def test_configured_revisions_are_used_for_preparation_and_runtime(self) -> None:
        self.enterContext(patch.object(config, "EMBEDDING_MODEL_REVISION", self.revision))
        self.enterContext(patch.object(config, "VLM_MODEL_REVISION", self.revision))
        self.snapshot.mkdir(parents=True)
        (self.snapshot / "config.json").write_text("{}", encoding="utf-8")
        (self.snapshot / "model.safetensors").touch()
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_models.main(["all"])
            model_loading.load_embedding_model()
            model_loading.resolve_visual_model_path(config.VLM_MODEL_PATH)
        for call in self.hub.hf_hub_download.call_args_list + self.hub.snapshot_download.call_args_list:
            self.assertEqual(call.kwargs["revision"], self.revision)

    def test_local_vision_requires_configuration_and_all_declared_weight_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baby-vision-") as directory:
            model_path = Path(directory)
            self.enterContext(patch.object(config, "VLM_MODEL_PATH", directory))
            for missing in ("config.json or params.json", "safetensors weight files"):
                output = io.StringIO()
                with contextlib.redirect_stdout(output), self.assertRaisesRegex(FileNotFoundError, missing):
                    prepare_models.main(["vision"])
                self.assertNotIn("ready:", output.getvalue())
                (model_path / "params.json").write_text("{}", encoding="utf-8")

            (model_path / "model-00001.safetensors").touch()
            (model_path / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"one": "model-00001.safetensors", "two": "model-00002.safetensors"},
            }), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "model-00002.safetensors"):
                prepare_models.main(["vision"])
            (model_path / "model-00002.safetensors").touch()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                prepare_models.main(["vision"])
            self.assertIn("Visual model files ready:", output.getvalue())
            self.hub.snapshot_download.assert_not_called()
            self.constructor.assert_not_called()

    def test_first_preparation_can_download_but_failure_does_not_report_ready(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            prepare_models.main(["embedding"])
        self.hub.hf_hub_download.assert_called_once()
        self.assertIsNone(self.hub.hf_hub_download.call_args.kwargs["revision"])
        self.assertEqual(self.constructor.call_args.kwargs["revision"], self.revision)
        self.assertIn("ready:", output.getvalue())

        error = ImportError("native library could not be loaded")
        self.constructor.side_effect = error
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(ImportError) as raised:
            prepare_models.main(["embedding"])
        self.assertIs(raised.exception, error)
        self.assertNotIn("ready:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
