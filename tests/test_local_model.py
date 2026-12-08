"""Offline tests for running on a local Ollama model. No Ollama server is needed:
the model object is only built, and the Ollama client is replaced with fakes."""

from types import SimpleNamespace

import ollama
import pytest
from langchain.agents import create_agent

from workbench import answer
from workbench.answer import CLOUD_MODEL, LOCAL_MODEL, make_model, model_problem
from workbench.copilot import SYSTEM_PROMPT, Session, build_tools
from workbench.tools import ResultsTools


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("WORKBENCH_THINK", "WORKBENCH_NUM_CTX", "ANTHROPIC_API_KEY",
                 "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def fake_ollama(monkeypatch, models=None, running=True):
    class Client:
        def list(self):
            if not running:
                raise ConnectionError("Failed to connect to Ollama.")
            return SimpleNamespace(models=[SimpleNamespace(model=m) for m in models or []])
    monkeypatch.setattr(ollama, "Client", Client)


# ------------------------------------------------------------- model settings

def test_local_model_gets_a_big_window_no_thinking_and_a_length_cap():
    model = make_model(LOCAL_MODEL)
    assert type(model).__name__ == "ChatOllama"
    assert model.model == "qwen3.5:9b"
    assert model.num_ctx == answer.OLLAMA_NUM_CTX
    assert model.reasoning is False          # never None: thinking text would land in the answer
    assert model.num_predict == answer.MAX_ANSWER_TOKENS


def test_thinking_and_window_can_be_changed_from_the_environment(monkeypatch):
    monkeypatch.setenv("WORKBENCH_THINK", "1")
    monkeypatch.setenv("WORKBENCH_NUM_CTX", "8192")
    model = make_model(LOCAL_MODEL)
    assert model.reasoning is True
    assert model.num_predict == answer.THINKING_TOKENS
    assert model.num_ctx == 8192


def test_local_model_accepts_the_copilot_tools(loaded):
    """The six tool schemas convert for Ollama and the agent graph builds."""
    library = SimpleNamespace(search=lambda *a, **k: [])
    tools = build_tools(Session(), ResultsTools(loaded), library)
    assert len(tools) == 6
    agent = create_agent(make_model(LOCAL_MODEL), tools, system_prompt=SYSTEM_PROMPT)
    assert agent is not None


# ------------------------------------------------------------ readiness check

def test_anthropic_without_a_key_points_to_the_local_model():
    problem = model_problem("anthropic:claude-sonnet-5-5")
    assert "ANTHROPIC_API_KEY" in problem and LOCAL_MODEL in problem


def test_anthropic_with_a_key_is_ready(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert model_problem("anthropic:claude-sonnet-5-5") is None


def test_ollama_closed_is_reported(monkeypatch):
    fake_ollama(monkeypatch, running=False)
    assert "isn't running" in model_problem(LOCAL_MODEL)


def test_model_not_pulled_gives_the_pull_command(monkeypatch):
    fake_ollama(monkeypatch, models=["llama3.1:8b"])
    assert model_problem(LOCAL_MODEL).endswith("ollama pull qwen3.5:9b")


def test_pulled_model_is_ready_and_a_bare_name_means_latest(monkeypatch):
    fake_ollama(monkeypatch, models=["qwen3.5:9b", "qwen3.5:latest"])
    assert model_problem(LOCAL_MODEL) is None
    assert model_problem("ollama:qwen3.5") is None


# ------------------------------------------------------------------- Gemini

def test_gemini_gets_room_to_think_and_few_retries(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    model = make_model(CLOUD_MODEL)
    assert type(model).__name__ == "ChatGoogleGenerativeAI"
    assert model.max_output_tokens == answer.THINKING_TOKENS  # thinking counts against the cap
    assert model.max_retries == 2


def test_gemini_without_a_key_says_where_to_get_one(monkeypatch):
    assert "aistudio.google.com" in model_problem(CLOUD_MODEL)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert model_problem(CLOUD_MODEL) is None
