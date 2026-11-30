# python-obsidian-notes-manager

A local agent that searches an Obsidian vault and answers questions about it, citing the notes it used. Everything runs on your machine with Ollama: the vault never leaves it.

> Status: the agent and its tools work (PydanticAI + Ollama) and are tested against a small fixture vault. There is no API or CLI yet: see the plan below.

## How it works

You ask a question; the agent decides which tools to call, reads the notes it needs and returns a typed answer:

```
NotesAnswer
  answer:  str          # the answer, in the language of the question
  sources: list[str]    # paths of the notes it used (so the answer can be verified)
```

Tools (all read-only, in `app/agent.py`; the logic is in `app/vault.py`):

- `search_notes(query)`: finds notes containing any of the words, ranked by how many words match (title matches first). Words are reduced to a rough stem, so "classifying" finds "classify". Returns the path and the best matching line of each note.
- `read_note(path)`: the full text of one note (truncated at 8000 characters).
- `list_notes(folder)`: paths of the notes in a folder.

Two guards make the answers trustworthy:

- **Safety:** the vault is read-only and every path is checked: anything outside the vault folder (`../..`, absolute paths, symlinks pointing out), non-Markdown files and the `.obsidian`, `.git` and `.trash` folders are rejected. A rejected path is sent back to the model as a message, never as file content.
- **Real sources:** an output validator checks that every path in `sources` is a note that exists in the vault; if not, the model is asked to correct it.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

ollama pull qwen3:14b        # ~9 GB, the default model
```

Ollama must be running (`ollama serve`, or the menu bar app).

## Trying it

There is no CLI yet. From the project root, against the fixture vault:

```
VAULT_PATH=tests/fixtures/vault .venv/bin/python -c "
import asyncio
from app.agent import ask
print(asyncio.run(ask('How long does Ollama keep a model loaded by default?')))
"
```

Environment variables:

- `VAULT_PATH`: the folder of the vault (required).
- `MODEL`: `provider:model`, default `ollama:qwen3:14b`.
- `OLLAMA_BASE_URL`: default `http://localhost:11434/v1`.

## Tests

```
.venv/bin/python -m pytest -v
```

No model and no real vault are used: `tests/test_vault.py` tests the tools and the safety checks on the fixture vault (`tests/fixtures/vault/`) and on temporary folders; `tests/test_agent.py` runs the agent with PydanticAI's `FunctionModel` (a scripted fake model) to check that the tools reach the model, that invented sources and paths outside the vault are sent back for correction, and that `VAULT_PATH` is required.

## Models: what I found

Manual tests on the fixture vault with 5 questions (a fact in a note, a topic, a date, something that is not in the notes, and a question in Spanish). Few runs, not a benchmark:

| Setup | Result |
|---|---|
| `qwen2.5:7b` | 1 of 5. Usually writes its final answer as plain text instead of calling the output tool, and the run fails after the retries. |
| `qwen2.5:7b` with `NativeOutput` (JSON schema) | Fast but wrong: forced to produce JSON from the first token, the model never calls the tools and says the notes have no answer. Discarded. |
| `qwen3:14b` with thinking on | Better answers, but 65 to 214 seconds per question. |
| `qwen3:14b` with thinking off (`reasoning_effort: none`) | **5 of 5 in two full runs**, 15 to 27 seconds per question, answers the Spanish question in Spanish. This is the default. |

Other things learned:

- The search snippet matters: the first version returned the tag line of the frontmatter (`- ollama`) and the model answered "not found" without reading the note. Snippets now come from the body, and the instructions tell the model to read a note before saying it lacks the answer.
- Requiring every query word to match was too strict (a whole phrase with one different word found nothing); matching any word and ranking works better.
- Ollama's default context window is small: raise it (for example `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`) so long notes are not cut off. Not needed for the fixture vault.

Other candidates for 24 GB of RAM, not tried yet (approximate, check ollama.com/library): `gpt-oss:20b`, `qwen3:30b-a3b`, `mistral-small3.2:24b`, `gemma3:12b`.

## Plan

1. ~~Agent with PydanticAI + Ollama, basic tools, `VAULT_PATH`, tests on the fixture vault.~~ Done.
2. A small API endpoint (FastAPI) or a CLI to ask questions.
3. Try it on the real vault with 10 to 15 real questions: check speed, quality and that long notes fit in the context window.
4. Add `notes_by_tag(tag)` and `backlinks(note)` (the tags are in the frontmatter, links are `[[wikilinks]]`).
5. Optional: embeddings (`nomic-embed-text` or `bge-m3` through Ollama) if keyword search falls short.
6. Optional: the same agent with the OpenAI Agents SDK and LangChain, to compare (like in python-api).

Related project: [python-api](https://github.com/zinuhe/python-api) (same idea with a calculator agent in three frameworks).
