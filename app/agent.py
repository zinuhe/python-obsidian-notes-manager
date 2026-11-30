import os

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai.settings import ModelSettings

from app.schemas import NotesAnswer
from app.vault import MAX_LISTED_NOTES, SearchHit, Vault, VaultError

# Model to use, in provider:model format. It is read from the MODEL environment variable so it can
# be changed without touching the code. By default, a local model with Ollama (free, no key):
# it requires Ollama to be running and the model to be pulled (ollama pull qwen3:14b).
#
# Why qwen3:14b: with tools plus structured output, qwen2.5:7b usually answers in plain text instead
# of calling the output tool and the run fails (see README).
# Why the "-16k" variant: Ollama's default context window (4096 tokens) is too small for real notes
# and, when it fills up, the instructions are the first thing dropped. It can only be changed per
# model (the OpenAI-compatible API ignores num_ctx), so the project has a Modelfile that creates
# qwen3:14b-16k: `ollama create qwen3:14b-16k -f Modelfile`.
MODEL = os.getenv("MODEL", "ollama:qwen3:14b-16k")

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


# A long listing would flood the model's context window, so it is cut. The model is told how many
# notes were left out (otherwise it would believe the cut list is the whole vault).
def cut_listing(notes: list[str]) -> list[str]:
    if len(notes) <= MAX_LISTED_NOTES:
        return notes
    left_out = len(notes) - MAX_LISTED_NOTES
    return [
        *notes[:MAX_LISTED_NOTES],
        f"... and {left_out} more notes not shown. List a subfolder or use search_notes.",
    ]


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
        return cut_listing(ctx.deps.list_notes(folder))
    except VaultError as error:
        raise ModelRetry(str(error))


# The notes the model really read in this run: the successful read_note calls. A search result only
# shows a snippet, so a note that appeared only in a search was not read.
def notes_read(ctx: RunContext[Vault]) -> set[str]:
    requested = {}
    for message in ctx.messages:
        for part in message.parts:
            if isinstance(part, ToolCallPart) and part.tool_name == "read_note":
                requested[part.tool_call_id] = part.args_as_dict().get("path", "")
    read = set()
    for message in ctx.messages:
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "read_note"
                and part.outcome != "retried"
                and part.tool_call_id in requested
            ):
                read.add(ctx.deps.normalize(requested[part.tool_call_id]))
    return read


# The model must cite only real notes that it read. Two guards against made-up or sloppy sources,
# each sending the model back to correct itself:
#  - a source that is not a note in the vault (an invented path or a typo);
#  - a source the model did not read (for example every search hit, when the answer says the
#    notes have nothing about the question).
@agent.output_validator
def check_sources(ctx: RunContext[Vault], output: NotesAnswer) -> NotesAnswer:
    missing = [source for source in output.sources if not ctx.deps.exists(source)]
    if missing:
        raise ModelRetry(
            f"These sources are not notes in the vault: {missing}. "
            "List only paths that the tools returned."
        )
    read = notes_read(ctx)
    unread = [source for source in output.sources if ctx.deps.normalize(source) not in read]
    if unread:
        raise ModelRetry(
            f"You cited notes you did not read: {unread}. List only the notes you read with "
            "read_note and used for the answer (an empty list if none helped)."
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
