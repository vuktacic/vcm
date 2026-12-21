"""Tests for GGUF discovery, baseline-matched Qwen3.5 Modelfile rendering, and Ollama import."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vcm import sft_ollama
from vcm.convert import InputError

EXPORT_SCRIPT = Path(__file__).resolve().parents[1] / "training" / "export_gguf.py"


def _load_export_module():
    spec = importlib.util.spec_from_file_location("vcm_export_gguf", EXPORT_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_render_and_write_modelfile_matches_qwen35_baseline(tmp_path):
    (tmp_path / "vcm-qwen3.5-2b-Q8_0.gguf").write_bytes(b"weights")
    (tmp_path / "mmproj-F16.gguf").write_bytes(b"projector")

    modelfile = sft_ollama.write_modelfile(tmp_path)
    text = modelfile.read_text()
    assert "FROM ./vcm-qwen3.5-2b-Q8_0.gguf\n" in text
    assert "FROM ./mmproj-F16.gguf\n" in text
    assert "TEMPLATE {{ .Prompt }}\n" in text
    assert "RENDERER qwen3.5\n" in text
    assert "PARSER qwen3.5\n" in text
    assert "PARAMETER temperature 1\n" in text
    assert "PARAMETER top_k 20\n" in text
    assert "PARAMETER top_p 0.95\n" in text
    assert "PARAMETER presence_penalty 1.5\n" in text


def test_missing_mmproj_is_rejected_by_default(tmp_path):
    (tmp_path / "model-Q8_0.gguf").write_bytes(b"weights")
    with pytest.raises(InputError, match="mmproj"):
        sft_ollama.write_modelfile(tmp_path)

    modelfile = sft_ollama.write_modelfile(tmp_path, require_mmproj=False)
    assert "FROM ./model-Q8_0.gguf" in modelfile.read_text()


def test_import_to_ollama_invokes_cli_and_writes_metadata(tmp_path):
    (tmp_path / "model-Q8_0.gguf").write_bytes(b"weights")
    (tmp_path / "mmproj-F16.gguf").write_bytes(b"projector")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["cwd"] = kwargs["cwd"]
        return SimpleNamespace(returncode=0, stdout="success", stderr="")

    record = sft_ollama.import_to_ollama(tmp_path, "vcm-qwen3.5-2b:sft1", runner=fake_run)
    assert seen["cmd"] == ["ollama", "create", "vcm-qwen3.5-2b:sft1", "-f", "Modelfile"]
    assert seen["cwd"] == tmp_path
    assert record["ollama_name"] == "vcm-qwen3.5-2b:sft1"
    assert record["mmproj_gguf"] == "mmproj-F16.gguf"
    assert (tmp_path / "ollama_import.json").is_file()


def test_import_rejects_bad_tag_and_cli_failure(tmp_path):
    (tmp_path / "model.gguf").write_bytes(b"w")
    (tmp_path / "mmproj.gguf").write_bytes(b"p")
    with pytest.raises(InputError, match="invalid Ollama model name"):
        sft_ollama.import_to_ollama(tmp_path, "bad name!")

    def failing_run(*_args, **_kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="disk full")

    with pytest.raises(InputError, match="disk full"):
        sft_ollama.import_to_ollama(tmp_path, "vcm-test", runner=failing_run)


def test_export_script_resolves_train_run_defaults(tmp_path):
    mod = _load_export_module()
    run_file = tmp_path / "train_run.json"
    run_file.write_text(
        json.dumps(
            {
                "adapter_dir": str(tmp_path / "adapter"),
                "git_commit": "abc123",
                "config": {
                    "model_name": "unsloth/Qwen3.5-2B",
                    "gguf_quantization": "q8_0",
                    "finetune_vision_layers": True,
                },
                "dataset_info": {"preset": "starter", "sha256": {"train.parquet": "deadbeef"}},
            }
        )
    )
    adapter, quant, prov = mod.resolve_export_inputs(
        train_run=run_file, adapter_dir=None, quantization=None
    )
    assert adapter == tmp_path / "adapter"
    assert quant == "q8_0"
    assert prov["base_model"] == "unsloth/Qwen3.5-2B"


def test_collect_gguf_outputs_moves_unsloth_sibling_dir(tmp_path):
    mod = _load_export_module()
    out_dir = tmp_path / "export"
    out_dir.mkdir()
    sibling = tmp_path / "export_gguf"
    sibling.mkdir()
    (sibling / "Qwen3.5-2B.Q8_0.gguf").write_bytes(b"weights")
    (sibling / "Qwen3.5-2B.BF16-mmproj.gguf").write_bytes(b"projector")

    mod._collect_gguf_outputs(out_dir)

    model_gguf, mmproj_gguf = sft_ollama.find_gguf_files(out_dir)
    assert model_gguf.name == "Qwen3.5-2B.Q8_0.gguf"
    assert mmproj_gguf is not None and mmproj_gguf.name == "Qwen3.5-2B.BF16-mmproj.gguf"
