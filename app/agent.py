import os

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.settings import ModelSettings

from app.schemas import NotesAnswer
from app.vault import SearchHit, Vault, VaultError

# Model to use, in provider:model format. It is read from the MODEL environment variable so it can
# be changed without touching the code. By default, a local model with Ollama (free, no key):
# it requires Ollama to be running and the model to be pulled (ollama pull qwen3:14b).
#
# Why qwen3:14b: with tools plus structured output, qwen2.5:7b usually answers in plain text instead
# of calling the output tool and the run fails (see README). qwen3:14b follows the format.
MODEL = os.getenv("MODEL", "ollama:qwen3:14b")

# PydanticAI requires OLLAMA_BASE_URL to use the Ollama provider. If you did not define it,
# we use Ollama's default local address.
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434/v1")


# The vault is a dependency of the agent (deps_type): tools receive it through the run context
# instead of reading a global. This way tests can run the same agent against a fixture vault.
# defer_model_check=True avoids requiring the model's URL or key when the module is imported.
agent = Agent(
    MODEL,
    deps_type=Vault,
    output_type=NotesAnswer,
    instructions=(
        "You answer questions about the user's personal notes (an Obsidian vault). "
        "Use the tools to find and read the relevant notes; never answer from memory. "
        "The search results only show a short snippet: always read a note with read_note before "
        "saying that it does not contain the answer. "
        "Base the answer only on what the notes say. If they do not contain the answer, say so "
        "and return no sources. "
        "Answer in the language of the question. "
        "In sources, list the paths of the notes you used, exactly as the tools returned them. "
        "Do not mention the sources inside the answer text: they are shown separately."
    ),
    defer_model_check=True,
    # Qwen3 "thinks" before answering, which here took 1 to 3 minutes per question. Turning it off
    # (Ollama maps reasoning_effort "none" to think=false) gave 13-22 s with good answers. Models
    # that do not think ignore this setting.
    model_settings=ModelSettings(extra_body={"reasoning_effort": "none"}),
    # Retries if the model returns an invalid output or calls a tool incorrectly.
    # The default value (1) falls short with small local models.
    retries=4,
)


# These tools are read-only and only see the vault folder (see app/vault.py). A VaultError becomes
# ModelRetry: the message goes back to the model so it can correct its call, instead of failing.
@agent.tool
def search_notes(ctx: RunContext[Vault], query: str) -> list[SearchHit]:
    """Search the notes by words. Every word must appear in the note's path or content.

    Returns up to 10 notes with the line where the words appear. Use short queries with the key
    words, not whole questions.
    """
    return ctx.deps.search_notes(query)


@agent.tool
def read_note(ctx: RunContext[Vault], path: str) -> str:
    """Read the full text of one note. The path is relative to the vault, as search_notes or
    list_notes returned it (for example "Projects/Ollama setup.md")."""
    try:
        return ctx.deps.read_note(path)
    except VaultError as error:
        raise ModelRetry(f"{error}. Use search_notes or list_notes to find the right path.")


@agent.tool
def list_notes(ctx: RunContext[Vault], folder: str = "") -> list[str]:
    """List the paths of the notes in a folder of the vault and its subfolders.
    Leave the folder empty to list the whole vault."""
    try:
        return ctx.deps.list_notes(folder)
    except VaultError as error:
        raise ModelRetry(str(error))


# The model must cite real notes: if a source does not exist in the vault (an invented path or a
# typo), the model is asked to correct it. This is the guard against made-up sources.
@agent.output_validator
def check_sources(ctx: RunContext[Vault], output: NotesAnswer) -> NotesAnswer:
    missing = [source for source in output.sources if not ctx.deps.exists(source)]
    if missing:
        raise ModelRetry(
            f"These sources are not notes in the vault: {missing}. "
            "List only paths that the tools returned."
        )
    return output


# The vault folder comes from the VAULT_PATH environment variable, so the real vault is never
# written in the code.
def vault_from_env() -> Vault:
    path = os.getenv("VAULT_PATH")
    if not path:
        raise VaultError("Set VAULT_PATH to the folder of your Obsidian vault.")
    return Vault(path)


async def ask(question: str, vault: Vault | None = None) -> NotesAnswer:
    result = await agent.run(question, deps=vault or vault_from_env())
    return result.output
