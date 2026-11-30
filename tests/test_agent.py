import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent import agent, cut_listing, vault_from_env
from app.schemas import NotesAnswer
from app.vault import MAX_LISTED_NOTES, VaultError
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
    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = returns_in(messages)
        if not retries_in(messages):
            return final_answer(info, answer="Something.", sources=["Invented/Note.md"])
        if "read_note" not in returns:
            return ModelResponse(
                parts=[ToolCallPart("read_note", {"path": "Projects/Ollama setup.md"})]
            )
        return final_answer(info, answer="Something.", sources=["Projects/Ollama setup.md"])

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("Anything about Ollama?", deps=vault)

    assert result.output.sources == ["Projects/Ollama setup.md"]


# Only notes that were read can be cited. On a real vault the model said "the notes have nothing
# about this" and still listed every search hit as a source; now that is sent back to it.
def test_sources_that_were_only_in_search_results_are_sent_back_to_the_model(vault):
    retry_messages = []

    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = returns_in(messages)
        if "search_notes" not in returns:
            return ModelResponse(parts=[ToolCallPart("search_notes", {"query": "ollama"})])
        retries = retries_in(messages)
        if not retries:
            # Cites a note that appeared in the search but was never read.
            return final_answer(info, answer="Not found.", sources=["Projects/Ollama setup.md"])
        retry_messages.extend(str(part.content) for part in retries)
        return final_answer(info, answer="Not found.", sources=[])

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("Anything about Kubernetes?", deps=vault)

    assert any("did not read" in message for message in retry_messages)
    assert result.output.sources == []


# A note that was read can be cited even if the model wrote its path in another form.
def test_a_read_note_can_be_cited_with_an_equivalent_path(vault):
    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_note" not in returns_in(messages):
            return ModelResponse(
                parts=[ToolCallPart("read_note", {"path": "./Projects//Ollama setup.md"})]
            )
        return final_answer(info, answer="Five minutes.", sources=["Projects/Ollama setup.md"])

    with agent.override(model=FunctionModel(scripted)):
        result = agent.run_sync("How long?", deps=vault)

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


# A cut listing must say so: otherwise the model would think the notes it sees are the whole vault.
def test_a_long_listing_is_cut_and_says_how_many_notes_are_missing():
    notes = [f"note-{number}.md" for number in range(MAX_LISTED_NOTES + 30)]

    shown = cut_listing(notes)

    assert shown[:MAX_LISTED_NOTES] == notes[:MAX_LISTED_NOTES]
    assert len(shown) == MAX_LISTED_NOTES + 1
    assert "30 more notes" in shown[-1]


def test_a_short_listing_is_not_changed():
    assert cut_listing(["a.md", "b.md"]) == ["a.md", "b.md"]
