import logging

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelConnectionError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent import agent
from app.main import app, get_vault
from tests.conftest import FIXTURE_VAULT
from tests.helpers import ollama_model

client = TestClient(app)

MODEL_ERROR = {"detail": "The AI model failed or is unavailable."}
VAULT_ERROR = {"detail": "The vault is not configured."}


# The endpoint receives the vault through a dependency, so tests swap it for the fixture vault with
# app.dependency_overrides. The override is always cleared so it does not leak into other tests.
@pytest.fixture
def use_fixture_vault(vault):
    app.dependency_overrides[get_vault] = lambda: vault
    yield
    app.dependency_overrides.clear()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_the_answer_and_its_sources(use_fixture_vault):
    with agent.override(model=ollama_model()):
        response = client.get("/ask", params={"question": "How long does Ollama keep a model?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Models stay loaded for 5 minutes; change it with OLLAMA_KEEP_ALIVE.",
        "sources": ["Projects/Ollama setup.md"],
    }


# With a vault available, a request without "question" is rejected by FastAPI before reaching the agent.
def test_ask_requires_question(use_fixture_vault):
    assert client.get("/ask").status_code == 422


# A model that is not available (Ollama off, HTTP error...) is a server-side problem: 502 with a
# generic message, without leaking the internal detail to the client.
def test_ask_returns_502_when_the_model_is_unavailable(use_fixture_vault):
    def broken_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelConnectionError("test-model", "secret internal detail")

    with agent.override(model=FunctionModel(broken_model)):
        response = client.get("/ask", params={"question": "anything"})

    assert response.status_code == 502
    assert response.json() == MODEL_ERROR
    assert "secret" not in response.text


# If the model keeps producing an invalid output until the retries run out, the answer cannot be
# trusted: also 502.
def test_ask_returns_502_when_the_model_never_gives_a_valid_answer(use_fixture_vault):
    def rambling_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": 42})])

    with agent.override(model=FunctionModel(rambling_model)):
        response = client.get("/ask", params={"question": "anything"})

    assert response.status_code == 502
    assert response.json() == MODEL_ERROR


# Without a vault there is nothing to search: 500, and the message does not reveal any path.
def test_ask_returns_500_when_the_vault_is_not_configured(monkeypatch):
    monkeypatch.delenv("VAULT_PATH", raising=False)

    response = client.get("/ask", params={"question": "anything"})

    assert response.status_code == 500
    assert response.json() == VAULT_ERROR


def test_ask_returns_500_when_the_vault_folder_does_not_exist(monkeypatch, tmp_path):
    missing = tmp_path / "secret-folder-name"
    monkeypatch.setenv("VAULT_PATH", str(missing))

    response = client.get("/ask", params={"question": "anything"})

    assert response.status_code == 500
    assert response.json() == VAULT_ERROR
    assert "secret-folder-name" not in response.text


# TestClient only runs the lifespan if it is used as a context manager (with ...).
def test_startup_logs_the_model_and_the_vault(monkeypatch, caplog):
    monkeypatch.setenv("VAULT_PATH", str(FIXTURE_VAULT))
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    with TestClient(app):
        pass

    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith("AI model: ") for message in messages)
    assert any(message.endswith("(3 notes)") for message in messages)


def test_startup_warns_but_does_not_fail_without_a_vault(monkeypatch, caplog):
    monkeypatch.delenv("VAULT_PATH", raising=False)
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    with TestClient(app) as started:
        assert started.get("/health").status_code == 200

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("VAULT_PATH" in message for message in warnings)
