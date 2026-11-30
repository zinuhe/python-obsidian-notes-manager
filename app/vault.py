from pathlib import Path

from pydantic import BaseModel

# Folders Obsidian and Git create inside a vault: they are not notes and are never listed.
IGNORED_FOLDERS = {".obsidian", ".git", ".trash"}

# Obsidian's Excalidraw plugin stores drawings as "name.excalidraw.md": the file is mostly
# compressed JSON of the drawing, so it is not readable text and only adds noise to the search.
EXCALIDRAW_SUFFIX = ".excalidraw.md"

# Limits so one tool call cannot flood the model's context window.
# (A listing longer than MAX_LISTED_NOTES is cut by the agent, which says how many were left out.)
MAX_LISTED_NOTES = 200
MAX_NOTE_CHARS = 8000
MAX_SEARCH_RESULTS = 10
SNIPPET_CHARS = 160
# Words shorter than this ("a", "of", "is") are ignored by the search.
MIN_WORD_CHARS = 3


# Rough stemming: drops a common English ending so related forms share a stem ("classifying" and
# "classify" both become "classify"). Not linguistically correct, just good enough to match notes.
def stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


# Removes the YAML frontmatter (the block between two "---" lines at the start of a note).
def strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4 :].lstrip("\n")
    return text


class VaultError(Exception):
    """The request is not valid for this vault (path outside it, missing note...)."""


class SearchHit(BaseModel):
    path: str
    snippet: str


# Read-only access to an Obsidian vault (a folder of Markdown notes).
# Every path the model gives us goes through _resolve(), which is the only place that turns a
# relative path into a real file: nothing outside the vault folder can be read from here.
class Vault:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise VaultError(f"The vault folder does not exist: {self.root}")

    # Turns a path relative to the vault into an absolute one, or raises VaultError.
    # resolve() follows symlinks and ".." first, so "../x" and a symlink pointing outside the vault
    # both end up outside self.root and are rejected by is_relative_to.
    def _resolve(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise VaultError(f"Path outside the vault: {relative}")
        return path

    def _is_visible(self, path: Path) -> bool:
        parts = path.relative_to(self.root).parts
        return not any(part in IGNORED_FOLDERS for part in parts)

    # Paths of all the notes (.md files) under a folder, relative to the vault, sorted.
    def _notes_under(self, folder: str = "") -> list[Path]:
        base = self._resolve(folder)
        if not base.is_dir():
            raise VaultError(f"Folder not found: {folder or '/'}")
        return sorted(
            path
            for path in base.rglob("*.md")
            # Skip symlinks to files outside the vault, and hidden Obsidian/Git folders.
            if path.resolve().is_relative_to(self.root)
            and self._is_visible(path)
            and not path.name.endswith(EXCALIDRAW_SUFFIX)
        )

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def list_notes(self, folder: str = "") -> list[str]:
        return [self._relative(path) for path in self._notes_under(folder)]

    def read_note(self, path: str) -> str:
        file = self._resolve(path)
        if (
            file.suffix != ".md"
            or file.name.endswith(EXCALIDRAW_SUFFIX)
            or not file.is_file()
            or not self._is_visible(file)
        ):
            raise VaultError(f"Note not found: {path}")
        text = file.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_NOTE_CHARS:
            return text[:MAX_NOTE_CHARS] + f"\n\n[Note truncated: {len(text)} characters in total]"
        return text

    # The canonical form of a note path ("./Projects//x.md" and "Projects/x.md" are the same note),
    # so paths coming from the model can be compared. Raises VaultError if it is outside the vault.
    def normalize(self, path: str) -> str:
        return self._relative(self._resolve(path))

    def exists(self, path: str) -> bool:
        try:
            self.read_note(path)
        except VaultError:
            return False
        return True

    # Case-insensitive search. A note matches if it contains at least one of the query's words in
    # its path or content; the more words it matches, the higher it ranks (then title matches, then
    # the number of occurrences). Words are reduced to a rough stem first, so "classifying" finds
    # "classify" and "videos" finds "video". Requiring every word was too strict: a model that
    # searches with a whole phrase would find nothing when only one word differs.
    def search_notes(self, query: str) -> list[SearchHit]:
        words = [stem(word) for word in query.lower().split() if len(word) >= MIN_WORD_CHARS]
        if not words:
            return []
        ranked = []
        for path in self._notes_under():
            text = path.read_text(encoding="utf-8", errors="replace")
            haystack = f"{self._relative(path)}\n{text}".lower()
            matched = [word for word in words if word in haystack]
            if not matched:
                continue
            title_matches = sum(word in path.stem.lower() for word in matched)
            content_matches = sum(haystack.count(word) for word in matched)
            ranked.append((len(matched), title_matches, content_matches, path, text, matched))

        ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], str(item[3])))
        return [
            SearchHit(path=self._relative(path), snippet=self._snippet(text, matched))
            for *_, path, text, matched in ranked[:MAX_SEARCH_RESULTS]
        ]

    # The line of the note body that matches the most words (the first one if there is a tie), or
    # the start of the body if only the title matched. The frontmatter is skipped: its lines are
    # tags and dates, and a snippet like "- ollama" tells the model nothing (it then answered
    # "not found" without reading the note).
    @staticmethod
    def _snippet(text: str, words: list[str]) -> str:
        body = strip_frontmatter(text)
        best, best_score = "", 0
        for line in body.splitlines():
            score = sum(word in line.lower() for word in words)
            if score > best_score:
                best, best_score = line, score
        return (best or body).strip()[:SNIPPET_CHARS]
