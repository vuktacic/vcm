"""Tests for the traceback repair loop in convert(), Ollama, and OpenAICompat."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import BOX, reply

from vcm.build import BuildResult, Measurements, Outcome
from vcm.convert import InputError, convert
from vcm.model import ModelReply, format_repair_message
from vcm.ollama import Ollama
from vcm.openai_compat import OpenAICompat


@dataclass
class FakeRepairModel:
    replies: list[ModelReply]
    calls: list[tuple[str, list[dict[str, str]]]]

    def __init__(self, replies: list[ModelReply]):
        self.replies = list(replies)
        self.calls = []

    def settings(self) -> dict:
        return {
            "model": "fake-sft",
            "effort": "no thinking",
            "prompt_sha256": "p",
            "schema_sha256": "s",
        }

    def generate(self, drawing: Path, out: Path) -> ModelReply:
        self.calls.append(("generate", []))
        r = self.replies.pop(0)
        (out / "response.json").write_text(reply(r.script or "", r.unresolved))
        return r

    def repair(self, drawing: Path, out: Path, *, history: list[dict[str, str]]) -> ModelReply:
        self.calls.append(("repair", [dict(m) for m in history]))
        r = self.replies.pop(0)
        (out / "response.json").write_text(reply(r.script or "", r.unresolved))
        return r


def test_convert_single_shot_backward_compatible(drawing, tmp_path, monkeypatch):
    monkeypatch.setattr("vcm.convert.require_tools", lambda: None)
    monkeypatch.setattr(
        "vcm.convert.build",
        lambda script, out, side: BuildResult(Outcome.SCRIPT_ERROR, "NameError: x"),
    )
    fake = FakeRepairModel(
        [ModelReply(Outcome.OK, "", "x + 1", [], {"input_tokens": 10, "output_tokens": 5})]
    )
    res = convert(drawing, tmp_path / "out", fake, max_repairs=0)
    assert res["outcome"] == Outcome.SCRIPT_ERROR
    assert "max_repairs" not in res["settings"]
    assert "repairs_used" not in res
    assert len(fake.calls) == 1


def test_convert_repairs_script_error_and_archives_attempt(drawing, tmp_path, monkeypatch):
    monkeypatch.setattr("vcm.convert.require_tools", lambda: None)
    builds = iter(
        [
            BuildResult(Outcome.SCRIPT_ERROR, "NameError: name 'side0_r' is not defined"),
            BuildResult(
                Outcome.OK,
                "",
                Measurements(1, True, 1000.0, [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
            ),
        ]
    )

    def fake_build(script: Path, out: Path, side: str) -> BuildResult:
        b = next(builds)
        if b.outcome is Outcome.SCRIPT_ERROR:
            (out / f"{side}.log").write_text(
                "Traceback (most recent call last):\n"
                "  line 4\n"
                "NameError: name 'side0_r' is not defined\n"
            )
        return b

    monkeypatch.setattr("vcm.convert.build", fake_build)
    fake = FakeRepairModel(
        [
            ModelReply(
                Outcome.OK,
                "",
                "side_r = 10\nresult = side0_r",
                [],
                {"input_tokens": 100, "output_tokens": 40},
            ),
            ModelReply(Outcome.OK, "", BOX, [], {"input_tokens": 160, "output_tokens": 45}),
        ]
    )
    out = tmp_path / "out"
    res = convert(drawing, out, fake, max_repairs=2)

    assert res["outcome"] == Outcome.OK
    assert res["repairs_used"] == 1
    assert res["settings"]["max_repairs"] == 2
    assert res["usage"] == {"input_tokens": 260, "output_tokens": 85}
    assert len(res["repair_history"]) == 1
    assert res["repair_history"][0]["outcome"] == "script_error"
    assert (out / "attempt-1" / "generated.py").is_file()
    assert (out / "attempt-1" / "generated.log").is_file()
    assert (out / "generated.py").read_text() == BOX

    assert [kind for kind, _ in fake.calls] == ["generate", "repair"]
    repair_history = fake.calls[1][1]
    assert repair_history[0]["role"] == "assistant"
    assert "side0_r" in repair_history[0]["content"]
    assert repair_history[1]["role"] == "user"
    assert "NameError: name 'side0_r' is not defined" in repair_history[1]["content"]


def test_convert_stops_after_max_repairs_and_rejects_negative(drawing, tmp_path, monkeypatch):
    monkeypatch.setattr("vcm.convert.require_tools", lambda: None)
    monkeypatch.setattr(
        "vcm.convert.build",
        lambda script, out, side: BuildResult(
            Outcome.INVALID_SOLID, "expected 1 solid, found 3 solids"
        ),
    )
    fake = FakeRepairModel(
        [
            ModelReply(Outcome.OK, "", "a = 1", [], {"input_tokens": 10, "output_tokens": 5}),
            ModelReply(Outcome.OK, "", "a = 2", [], {"input_tokens": 12, "output_tokens": 6}),
            ModelReply(Outcome.OK, "", "a = 3", [], {"input_tokens": 14, "output_tokens": 7}),
        ]
    )
    res = convert(drawing, tmp_path / "out", fake, max_repairs=2)
    assert res["outcome"] == Outcome.INVALID_SOLID
    assert res["repairs_used"] == 2
    assert len(res["repair_history"]) == 2
    assert len(fake.calls) == 3

    with pytest.raises(InputError, match="non-negative"):
        convert(drawing, tmp_path / "neg", fake, max_repairs=-1)


def test_ollama_and_openai_repair_include_multiturn_history(drawing, tmp_path, monkeypatch):
    seen_ollama = []

    def fake_ollama_chat(self, messages, out):
        seen_ollama.append(messages)
        return ModelReply(Outcome.OK, "", BOX, [], {"input_tokens": 50, "output_tokens": 20})

    monkeypatch.setattr(Ollama, "_chat", fake_ollama_chat)
    history = [
        {"role": "assistant", "content": json.dumps({"script": "bad()", "unresolved": []})},
        {"role": "user", "content": format_repair_message(Outcome.SCRIPT_ERROR, "NameError: bad")},
    ]
    Ollama("vcm-test").repair(drawing, tmp_path, history=history)
    assert [m["role"] for m in seen_ollama[0]] == ["system", "user", "assistant", "user"]
    assert "images" in seen_ollama[0][1]
    assert "NameError: bad" in seen_ollama[0][3]["content"]

    seen_oai = []

    def fake_oai_chat(self, messages, out):
        seen_oai.append(messages)
        return ModelReply(Outcome.OK, "", BOX, [], {"input_tokens": 50, "output_tokens": 20})

    monkeypatch.setattr(OpenAICompat, "_chat", fake_oai_chat)
    OpenAICompat("vcm-test").repair(drawing, tmp_path, history=history)
    assert [m["role"] for m in seen_oai[0]] == ["system", "user", "assistant", "user"]
    assert seen_oai[0][3]["content"] == history[1]["content"]
