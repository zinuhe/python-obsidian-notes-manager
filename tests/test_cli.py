from pydantic_ai.exceptions import ModelConnectionError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from typer.testing import CliRunner

from app.agent import agent
from app.cli import cli
from tests.conftest import FIXTURE_VAULT
from tests.helpers import ollama_model

runner = CliRunner()
VAULT = str(FIXTURE_VAULT)


def test_ask_prints_the_answer_and_its_sources():
    with agent.override(model=ollama_model()):
        result = runner.invoke(cli, ["ask", "How long does Ollama keep a model?", "--vault", VAULT])

    assert result.exit_code == 0
    assert "Models stay loaded for 5 minutes" in result.output
    assert "Sources:" in result.output
    assert "- Projects/Ollama setup.md" in result.output


# The vault can come from the VAULT_PATH environment variable instead of --vault.
def test_ask_uses_vault_path_from_the_environment(monkeypatch):
    monkeypatch.setenv("VAULT_PATH", VAULT)

    with agent.override(model=ollama_model()):
        result = runner.invoke(cli, ["ask", "How long does Ollama keep a model?"])

    assert result.exit_code == 0
    assert "Projects/Ollama setup.md" in result.output


def test_ask_without_a_vault_fails_with_a_clear_message(monkeypatch):
    monkeypatch.delenv("VAULT_PATH", raising=False)

    result = runner.invoke(cli, ["ask", "anything"])

    assert result.exit_code == 1
    assert "VAULT_PATH" in result.output


def test_ask_with_a_missing_vault_folder_fails(tmp_path):
    result = runner.invoke(cli, ["ask", "anything", "--vault", str(tmp_path / "nope")])

    assert result.exit_code == 1
    assert "does not exist" in result.output


def test_ask_explains_what_to_check_when_the_model_is_unavailable():
    def broken_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelConnectionError("test-model", "connection refused")

    with agent.override(model=FunctionModel(broken_model)):
        result = runner.invoke(cli, ["ask", "anything", "--vault", VAULT])

    assert result.exit_code == 1
    assert "Ollama" in result.output


# search and list use the vault directly: no model involved (the safety net in conftest would
# make these tests fail if they tried to call one).
def test_search_prints_paths_and_snippets():
    result = runner.invoke(cli, ["search", "keep model loaded", "--vault", VAULT])

    assert result.exit_code == 0
    assert "Projects/Ollama setup.md" in result.output
    assert "5 minutes" in result.output


def test_search_with_no_matches_says_so():
    result = runner.invoke(cli, ["search", "kubernetes", "--vault", VAULT])

    assert result.exit_code == 0
    assert "No notes found" in result.output


def test_list_prints_all_notes_or_one_folder():
    everything = runner.invoke(cli, ["list", "--vault", VAULT])
    folder = runner.invoke(cli, ["list", "Daily", "--vault", VAULT])

    assert everything.output.splitlines() == [
        "Daily/2026-11-27.md",
        "Projects/Ollama setup.md",
        "Projects/Video processing.md",
    ]
    assert folder.output.splitlines() == ["Daily/2026-11-27.md"]


# The folder argument is checked like any other path: it cannot leave the vault.
def test_list_rejects_folders_outside_the_vault():
    result = runner.invoke(cli, ["list", "..", "--vault", VAULT])

    assert result.exit_code == 1
    assert "outside the vault" in result.output


def test_running_without_arguments_shows_the_help():
    result = runner.invoke(cli, [])

    assert "ask" in result.output
    assert "search" in result.output
    assert "list" in result.output
