import json
import re
import tomllib
from pathlib import Path

import pytest
from conftest import BOX, reply

from vcm import codex
from vcm.build import Outcome


@pytest.fixture
def ask(fake_codex, drawing, tmp_path):
    def _ask(*steps):
        if steps:
            fake_codex.plays(*steps)
        out = tmp_path / "out"
        out.mkdir()
        return codex.generate(drawing, out, fake_codex.bin), out

    return _ask


def test_success(ask):
    result, out = ask({"reply": reply(unresolved=["hole depth not shown"])})
    assert result.outcome is Outcome.OK
    assert result.script == BOX
    assert result.unresolved == ["hole depth not shown"]
    assert result.usage["input_tokens"] == 9000
    assert '"turn.completed"' in (out / "events.jsonl").read_text()
    assert (out / "response.json").read_text() == reply(unresolved=["hole depth not shown"])


def test_isolation(ask, fake_codex, monkeypatch):
    monkeypatch.setenv("VCM_SECRET", "do-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-leak")
    ask()
    (call,) = fake_codex.calls
    profile = str(codex.PROFILE)
    assert call["env"]["HOME"] == call["env"]["CODEX_HOME"] == profile
    # LC_CTYPE is added by Python itself when the locale is unset.
    assert set(call["env"]) <= {"HOME", "CODEX_HOME", "PATH", "LANG", "LC_CTYPE"}
    assert call["files"] == ["drawing.png"]  # the part's own name is hidden too
    assert "part-42" not in str(call["args"]) + call["prompt"]


def test_request_is_pinned(ask, fake_codex):
    ask()
    (call,) = fake_codex.calls
    args = call["args"]
    assert args[args.index("-m") + 1] == "gpt-6.3-astra"
    assert args[args.index("-s") + 1] == "read-only"
    assert {"--ignore-rules", "--json"} <= set(args)
    assert "--ephemeral" not in args  # ccusage reads the saved session logs
    assert "`result`" in call["prompt"]
    config = tomllib.loads((codex.PROFILE / "config.toml").read_text())
    assert config["model_reasoning_effort"] == "medium"
    assert config["web_search"] == "disabled"
    assert config["features"]["shell_tool"] is False
    assert config["agents"]["enabled"] is False


def test_model_entry_offers_no_tools(ask):
    ask()
    config = tomllib.loads((codex.PROFILE / "config.toml").read_text())
    (model,) = json.loads(Path(config["model_catalog_json"]).read_text())["models"]
    assert model == {
        "slug": "gpt-6.3-astra",
        "tool_mode": "direct",
        "apply_patch_tool_type": None,
        "experimental_supported_tools": [],
        "context_window": 272000,
    }


def test_unknown_model_pauses(ask, fake_codex):
    fake_codex.plays({"reply": reply()}, models=[{"slug": "gpt-other"}])
    with pytest.raises(codex.RunPaused, match="gpt-6.3-astra"):
        ask()


def test_profile_rewrite_keeps_the_login(fake_codex):
    codex.write_profile(fake_codex.bin)
    (codex.PROFILE / "auth.json").write_text("login")
    (codex.PROFILE / "config.toml").write_text("model = 'something-else'")
    codex.write_profile(fake_codex.bin)
    assert (codex.PROFILE / "auth.json").read_text() == "login"
    assert "gpt-6.3-astra" in (codex.PROFILE / "config.toml").read_text()


@pytest.mark.parametrize("kind", ["command_execution", "web_search", "something_new"])
def test_tool_use(ask, kind):
    result, _ = ask({"items": [kind], "reply": reply()})
    assert result.outcome is Outcome.TOOL_USE
    assert kind in result.detail


def test_nonfatal_error_item_is_not_tool_use(ask):
    result, _ = ask({"items": ["error"], "reply": reply()})
    assert result.outcome is Outcome.OK


@pytest.mark.parametrize(
    "text",
    [
        "Here is your script",
        "[]",
        '{"unresolved": []}',
        '{"script": "  ", "unresolved": []}',
        '{"script": 5, "unresolved": []}',
        '{"script": "x = 1", "unresolved": "none"}',
    ],
)
def test_bad_response(ask, text):
    result, _ = ask({"reply": text})
    assert result.outcome is Outcome.BAD_RESPONSE
    assert result.script is None
    assert result.usage["output_tokens"] == 1200  # failures still cost tokens


@pytest.mark.parametrize(
    "message",
    [
        "the model produced invalid content",
        "This request was flagged by our content policy",
        "Your input exceeds the context window of this model",
    ],
)
def test_failures_caused_by_the_model_count(ask, message):
    result, _ = ask({"failure": message})
    assert result.outcome is Outcome.MODEL_CALL_FAILED
    assert result.detail == message


@pytest.mark.parametrize(
    "step",
    [
        {"failure": "Selected model is at capacity. Please try a different model."},
        {"failure": "exceeded retry limit, last status: 503 Service Unavailable"},
        {"failure": "unexpected status 502 Bad Gateway"},
        {"failure": "You're out of credits."},
        {"failure": "a message nobody has seen before"},
        {"stderr": "thread panicked"},
    ],
)
def test_other_failures_pause_and_show_the_message(ask, step):
    with pytest.raises(codex.RunPaused, match=re.escape(next(iter(step.values())))):
        ask(step)


def test_usage_limit_pauses(ask):
    with pytest.raises(codex.RunPaused, match="usage limit"):
        ask({"failure": "You've hit your usage limit. Try again at 5:00 PM."})


@pytest.mark.parametrize(
    "step",
    [
        {"failure": "unexpected status 401 Unauthorized: Missing bearer authentication"},
        {"stderr": "Not logged in. Run codex login."},
    ],
)
def test_login_error_pauses(ask, step):
    with pytest.raises(codex.RunPaused, match="setup-codex"):
        ask(step)


def test_lost_connection_pauses(ask):
    with pytest.raises(codex.RunPaused, match="connection"):
        ask({"failure": "stream disconnected before completion: error sending request for url"})


def test_call_timeout(ask, monkeypatch):
    monkeypatch.setattr(codex, "CALL_TIMEOUT_S", 1)
    result, _ = ask({"hang": True})
    assert result.outcome is Outcome.MODEL_CALL_FAILED
    assert "1 s" in result.detail


def test_timeout_while_reconnecting_pauses(ask, monkeypatch):
    monkeypatch.setattr(codex, "CALL_TIMEOUT_S", 1)
    with pytest.raises(codex.RunPaused, match="Reconnecting"):
        ask({"warning": "Reconnecting... 2/5", "hang": True})


def test_settings_change_with_the_cli_version(fake_codex):
    before = codex.settings(fake_codex.bin)
    fake_codex.plays({"reply": reply()}, version="codex-cli 9.9.9")
    after = codex.settings(fake_codex.bin)
    assert before["cli_version"] == "codex-cli 0.0.0-fake"
    assert {k for k in before if before[k] != after[k]} == {"cli_version"}


def test_missing_cli_pauses():
    with pytest.raises(codex.RunPaused, match="not installed"):
        codex.settings("/nonexistent/codex")
