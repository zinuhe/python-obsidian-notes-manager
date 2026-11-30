import asyncio
import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic_ai.exceptions import AgentRunError, UserError

from app.agent import ask
from app.vault import Vault, VaultError

# PydanticAI prints a banner about its observability product on the first run. It clutters the
# output of a CLI, so it is turned off (unless the user has set the variable themselves).
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

# Typer builds the CLI from type hints: each function parameter becomes an argument or an option,
# and --help is generated from the docstrings and the help texts.
cli = typer.Typer(
    help="Ask questions about an Obsidian vault with a local model.",
    no_args_is_help=True,
    add_completion=False,
)

# The vault comes from --vault or, if it is not given, from the VAULT_PATH environment variable.
VaultOption = Annotated[
    Path | None,
    typer.Option("--vault", "-v", envvar="VAULT_PATH", help="Folder of the Obsidian vault."),
]


def fail(message: str) -> typer.Exit:
    typer.secho(message, fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def open_vault(path: Path | None) -> Vault:
    if path is None:
        raise fail("No vault: pass --vault or set VAULT_PATH to the folder of your vault.")
    try:
        return Vault(path)
    except VaultError as error:
        raise fail(str(error))


@cli.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Your question, in quotes.")],
    vault: VaultOption = None,
):
    """Answer a question using the notes, and show the notes it used."""
    vault_ = open_vault(vault)
    try:
        result = asyncio.run(ask(question, vault_))
    except (AgentRunError, UserError) as error:
        typer.secho(
            "The AI model failed or is unavailable. Is Ollama running ('ollama serve') "
            "and the model pulled?",
            fg=typer.colors.RED,
            err=True,
        )
        typer.secho(str(error), dim=True, err=True)
        raise typer.Exit(code=1)

    typer.echo(result.answer)
    if result.sources:
        typer.secho("\nSources:", bold=True)
        for source in result.sources:
            typer.echo(f"  - {source}")
    else:
        typer.secho("\n(no sources)", dim=True)


@cli.command("search")
def search_command(
    query: Annotated[str, typer.Argument(help="Words to look for.")],
    vault: VaultOption = None,
):
    """Search the notes by words, without using the model."""
    hits = open_vault(vault).search_notes(query)
    if not hits:
        typer.secho("No notes found.", dim=True)
    for hit in hits:
        typer.secho(hit.path, bold=True)
        typer.echo(f"  {hit.snippet}")


@cli.command("list")
def list_command(
    folder: Annotated[str, typer.Argument(help="Folder inside the vault.")] = "",
    vault: VaultOption = None,
):
    """List the notes of the vault (or of one folder), without using the model."""
    try:
        notes = open_vault(vault).list_notes(folder)
    except VaultError as error:
        raise fail(str(error))
    for note in notes:
        typer.echo(note)


if __name__ == "__main__":
    cli()
