# python-obsidian-notes-manager

A local agent that searches an Obsidian vault and answers questions about it, citing the notes it used. Everything runs on your machine with Ollama: the vault never leaves it.

> Status: the agent works (PydanticAI + Ollama) and can be used from a CLI and from an HTTP API. It is tested against a small fixture vault; it has been tried on a real vault of ~1050 notes (see "Real vault" below).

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
- **Real sources:** an output validator checks that every path in `sources` is a note that exists in the vault **and that the model actually read it** (a search hit only shows a snippet); if not, the model is asked to correct it. Without the second rule, on the real vault the model said "nothing about quantum computing" and still listed 10 search hits as sources.
- **Not everything is a note:** Excalidraw drawings (`*.excalidraw.md`, mostly compressed JSON) are ignored, and a listing longer than 200 notes is cut telling the model how many were left out (otherwise it would think the cut list is the whole vault).

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

ollama pull qwen3:14b                          # ~9 GB
ollama create qwen3:14b-16k -f Modelfile       # the default model: qwen3:14b with a 16k context window
```

Ollama must be running (`ollama serve`, or the menu bar app).

Why the second command: Ollama's default context window is 4096 tokens, too small for real notes. When it fills up, Ollama drops the oldest tokens, **including the instructions**, without any error. The window can only be changed per model (the OpenAI-compatible API ignores `num_ctx`), so the `Modelfile` creates an alias of `qwen3:14b` with `num_ctx 16384`. It does not copy the weights (`ollama rm qwen3:14b-16k` removes it) and it uses about 2 GB more memory. You can check it with `ollama ps` (the CONTEXT column).

## Using it

Both need Ollama running and `VAULT_PATH` (or `--vault` in the CLI) pointing to the vault. To try them without your real vault, use the fixture one: `tests/fixtures/vault`. The first question after Ollama loads the model is slower (about 100 seconds, the model has to be loaded into memory, ~11 GB); the following ones take 15 to 40 seconds. Ollama unloads the model after 5 minutes without use.

### CLI (Typer)

[Typer](https://typer.tiangolo.com) builds the CLI from type hints (it is made by the author of FastAPI, on top of Click) and generates `--help`.

```
export VAULT_PATH=tests/fixtures/vault

.venv/bin/python -m app.cli ask "How long does Ollama keep a model loaded by default?"
.venv/bin/python -m app.cli search "keep model loaded"     # no model, just the search
.venv/bin/python -m app.cli list Projects                  # no model, just the notes
.venv/bin/python -m app.cli --help
```

`ask` prints the answer and the notes it used. `search` and `list` use the vault directly and are handy to check what the agent can see.

### API (FastAPI)

```
VAULT_PATH=tests/fixtures/vault .venv/bin/uvicorn app.main:app --reload

curl -s "http://127.0.0.1:8000/ask?question=What%20did%20I%20write%20about%20videos%3F" | jq
```

- `GET /ask?question=...`: returns `{"answer": "...", "sources": ["Projects/Ollama setup.md"]}`. Interactive docs at `/docs`.
- `GET /health`: the API is alive (it does not call the model or read the vault).
- Response codes: `200` answer (it may say the notes do not contain it); `500` the vault is not configured (`VAULT_PATH` missing or the folder does not exist; the message never shows paths); `502` the model is unavailable or never produced a valid answer (generic message, the detail goes to the log).
- On startup it logs the model and the vault (`Vault: ... (3 notes)`), and warns (it does not fail) if the vault is not configured.

Environment variables:

- `VAULT_PATH`: the folder of the vault (required).
- `MODEL`: `provider:model`, default `ollama:qwen3:14b-16k`.
- `OLLAMA_BASE_URL`: default `http://localhost:11434/v1`.

## Tests

```
.venv/bin/python -m pytest -v
```

No real model and no real vault are used (`models.ALLOW_MODEL_REQUESTS = False` in `tests/conftest.py` makes any test fail if it tries to call one):

- `tests/test_vault.py`: the tools and the safety checks, on the fixture vault (`tests/fixtures/vault/`) and on temporary folders.
- `tests/test_agent.py`: the agent with PydanticAI's `FunctionModel` (a scripted fake model): the tools reach the model, invented sources and paths outside the vault are sent back for correction, and `VAULT_PATH` is required.
- `tests/test_api.py`: the endpoint and its error codes (the vault is replaced with `app.dependency_overrides`), and the startup messages.
- `tests/test_cli.py`: the CLI commands, with Typer's `CliRunner`.
- `tests/helpers.py`: the fake model and helpers shared by the tests.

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
- The context window matters (see Setup): with the default 4096 tokens the agent wandered on the real vault (it read 11 notes for one question and answered about an unrelated note); with 16k it read the right note in 3 calls.

Other candidates for 24 GB of RAM, not tried yet (approximate, check ollama.com/library): `gpt-oss:20b`, `qwen3:30b-a3b`, `mistral-small3.2:24b`, `gemma3:12b`.

## Real vault

Tried on a real vault of ~1050 notes (not included here), through the agent, with `qwen3:14b-16k` and thinking off. Five questions: a note I knew, a project note, a link in a list, a topic that is not in the vault, and a broad topic (Kubernetes). Few runs, not a benchmark:

- **5 of 5 good** after the fixes above: the right note was found and read, the answer was in the language of the question, and the sources were the notes it read (empty for the topic that is not in the vault).
- **Speed:** 14 to 42 seconds per question; the first one after loading the model took about 100 seconds. `list` and `search` over 1050 notes take about 1 second each (they read the files on every call; there is no index).
- Before the fixes: 4096-token context, a 200-note listing cut without saying so, and unread sources cited. Those are what the notes above describe.

## Plan

1. ~~Agent with PydanticAI + Ollama, basic tools, `VAULT_PATH`, tests on the fixture vault.~~ Done.
2. ~~A FastAPI endpoint and a CLI (Typer) to ask questions.~~ Done.
3. ~~Try it on the real vault.~~ First round done (5 questions). A bigger round with 10 to 15 questions would give better numbers.
4. Add `notes_by_tag(tag)` and `backlinks(note)` (the tags are in the frontmatter, links are `[[wikilinks]]`).
5. Optional: embeddings (`nomic-embed-text` or `bge-m3` through Ollama) if keyword search falls short.
6. Optional: the same agent with the OpenAI Agents SDK and LangChain, to compare (like in python-api).

Related project: [python-api](https://github.com/zinuhe/python-api) (same idea with a calculator agent in three frameworks).
