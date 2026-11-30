# python-obsidian-notes-manager

A local agent that searches an Obsidian vault and answers questions about it, citing the notes it used. Everything runs on your machine with Ollama: the vault never leaves it.

> Status: just started. This is the project skeleton and a tiny fixture vault; the agent is not implemented yet.

## Idea

Ask things like "What did I write about Ollama?" or "Summarize my video processing notes". The agent decides which tools to call, reads the notes it needs and returns a typed answer:

```
NotesAnswer
  answer:  str          # the answer, in the language of the question
  sources: list[str]    # paths of the notes it used (so the answer can be verified)
```

## Planned tools (read-only)

- `search_notes(text)`: search note contents and titles.
- `read_note(path)`: read one note.
- `list_notes(folder)`: explore the structure.
- `notes_by_tag(tag)`: notes with a tag in their frontmatter.
- `backlinks(note)`: notes that link to a note with `[[wikilinks]]`.

Safety: tools are read-only and restricted to the vault folder (paths like `../../` are rejected).

## Plan

1. Agent with PydanticAI + Ollama, 3 basic tools, `VAULT_PATH` environment variable.
2. Tests against the fixture vault in `tests/fixtures/vault/` (never the real vault).
3. A small API endpoint (FastAPI) or CLI to ask questions.
4. Compare models on a set of real questions and decide if a bigger model is needed.
5. Optional: embeddings (`nomic-embed-text` or `bge-m3` through Ollama) if keyword search falls short.
6. Optional: the same agent with the OpenAI Agents SDK and LangChain, to compare.

## Models

Start with `qwen2.5:7b` (works with tools plus structured output). If it falls short:

```
ollama pull qwen3:14b        # ~9 GB, better reasoning, slower
```

Other candidates for 24 GB of RAM (approximate, check ollama.com/library): `gpt-oss:20b`, `qwen3:30b-a3b`, `mistral-small3.2:24b`, `gemma3:12b`.

Ollama's default context window is small: raise `num_ctx` (16k or 32k) so long notes are not cut off.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Related project: [python-api](https://github.com/zinuhe/python-api) (same idea with a calculator agent in three frameworks).
