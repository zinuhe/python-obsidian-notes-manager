import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent import agent, vault_from_env
from app.schemas import NotesAnswer
from app.vault import VaultError
from tests.helpers import final_answer, retries_in, returns_in


# FunctionModel lets us write the model's "script" by hand. Here the model searches, reads the
# note it found and answers citing it. If the answer ends up with the note's real content, it
# is because the tools ran against the vault we passed in as a dependency.
def test_agent_searches_reads_and_answers_with_sources(vault):
    seen = {}

    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = returns_in(messages)
        if "search_notes" not in returns:
            return ModelResponse(parts=[ToolCallPart("search_notes", {"query": "ollama"})])
        if "read_note" not in returns:
            return ModelResponse(
                parts=[ToolCallPart("read_note", {"path": "Projects/Ollama setup.md"})]
            )
        seen.update(returns)
        return final_answer(
            info,
            answer="Models stay loaded for 5 minutes; change it with OLLAMA_KEEP_ALIVE.",
            sources=["Projects/Ollama setup.md"],
        )

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("How long does Ollama keep a model loaded?", deps=vault)

    assert result.output == NotesAnswer(
        answer="Models stay loaded for 5 minutes; change it with OLLAMA_KEEP_ALIVE.",
        sources=["Projects/Ollama setup.md"],
    )
    # The model really received the notes' content from the tools.
    assert "OLLAMA_KEEP_ALIVE" in seen["read_note"]
    assert seen["search_notes"][0].path == "Projects/Ollama setup.md"


# The model must cite real notes: an invented source is sent back to the model to correct it.
def test_invented_sources_are_sent_back_to_the_model(vault):
    calls = []

    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(len(retries_in(messages)))
        if not retries_in(messages):
            return final_answer(info, answer="Something.", sources=["Invented/Note.md"])
        return final_answer(info, answer="Something.", sources=["Projects/Ollama setup.md"])

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("Anything about Ollama?", deps=vault)

    assert calls == [0, 1]  # one retry
    assert result.output.sources == ["Projects/Ollama setup.md"]


# A path outside the vault is not an error for the user: the model gets the message back and can
# correct its call. The content of the file it tried to read is never sent.
def test_a_path_outside_the_vault_is_sent_back_to_the_model(vault):
    retry_messages = []

    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retries = retries_in(messages)
        if not retries:
            return ModelResponse(
                parts=[ToolCallPart("read_note", {"path": "../../../../etc/passwd"})]
            )
        retry_messages.extend(str(part.content) for part in retries)
        return final_answer(info, answer="I could not read that.", sources=[])

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("Show me /etc/passwd", deps=vault)

    assert any("outside the vault" in message for message in retry_messages)
    assert all("root:" not in message for message in retry_messages)
    assert result.output.sources == []


def test_agent_can_say_the_notes_do_not_have_the_answer(vault):
    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return final_answer(info, answer="Your notes do not mention Kubernetes.", sources=[])

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("What did I write about Kubernetes?", deps=vault)

    assert result.output.sources == []


def test_vault_path_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("VAULT_PATH", raising=False)
    with pytest.raises(VaultError, match="VAULT_PATH"):
        vault_from_env()

    monkeypatch.setenv("VAULT_PATH", str(tmp_path))
    assert vault_from_env().root == tmp_path.resolve()
