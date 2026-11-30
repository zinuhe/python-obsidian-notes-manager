import pytest

from app.vault import MAX_LISTED_NOTES, MAX_NOTE_CHARS, Vault, VaultError


def test_list_notes_returns_all_notes_sorted(vault):
    assert vault.list_notes() == [
        "Daily/2026-11-27.md",
        "Projects/Ollama setup.md",
        "Projects/Video processing.md",
    ]


def test_list_notes_in_a_folder(vault):
    assert vault.list_notes("Projects") == [
        "Projects/Ollama setup.md",
        "Projects/Video processing.md",
    ]


def test_list_notes_of_a_missing_folder_fails(vault):
    with pytest.raises(VaultError):
        vault.list_notes("Nope")


def test_read_note_returns_its_text(vault):
    assert "OLLAMA_KEEP_ALIVE" in vault.read_note("Projects/Ollama setup.md")


def test_read_note_of_a_missing_note_fails(vault):
    with pytest.raises(VaultError):
        vault.read_note("Projects/Nope.md")


# --- Safety: nothing outside the vault can be read ---


@pytest.mark.parametrize(
    "path",
    [
        "../README.md",
        "../../../../etc/passwd",
        "Projects/../../README.md",
        "/etc/passwd",
    ],
)
def test_paths_outside_the_vault_are_rejected(vault, path):
    with pytest.raises(VaultError, match="outside the vault"):
        vault.read_note(path)


def test_folders_outside_the_vault_are_rejected(vault):
    with pytest.raises(VaultError, match="outside the vault"):
        vault.list_notes("..")


def test_a_symlink_pointing_outside_the_vault_is_rejected(tmp_path):
    secret = tmp_path / "secret.md"
    secret.write_text("top secret")
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    (vault_dir / "innocent.md").symlink_to(secret)
    vault = Vault(vault_dir)

    with pytest.raises(VaultError):
        vault.read_note("innocent.md")
    assert vault.list_notes() == []
    assert vault.search_notes("secret") == []


def test_only_markdown_notes_can_be_read(tmp_path):
    (tmp_path / "passwords.txt").write_text("hunter2")
    vault = Vault(tmp_path)

    with pytest.raises(VaultError):
        vault.read_note("passwords.txt")


def test_obsidian_and_git_folders_are_hidden(tmp_path):
    (tmp_path / "note.md").write_text("visible")
    for folder in (".obsidian", ".git", ".trash"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "hidden.md").write_text("visible")
    vault = Vault(tmp_path)

    assert vault.list_notes() == ["note.md"]
    assert [hit.path for hit in vault.search_notes("visible")] == ["note.md"]
    with pytest.raises(VaultError):
        vault.read_note(".obsidian/hidden.md")


def test_a_missing_vault_folder_fails(tmp_path):
    with pytest.raises(VaultError):
        Vault(tmp_path / "does-not-exist")


def test_long_notes_are_truncated(tmp_path):
    (tmp_path / "long.md").write_text("x" * (MAX_NOTE_CHARS + 500))

    text = Vault(tmp_path).read_note("long.md")

    assert len(text) < MAX_NOTE_CHARS + 200
    assert "truncated" in text


# --- Search ---


def test_search_ranks_title_matches_first(vault):
    hits = vault.search_notes("ollama")

    assert hits[0].path == "Projects/Ollama setup.md"
    # The other note that mentions Ollama in its content comes after.
    assert "Projects/Video processing.md" in [hit.path for hit in hits]


def test_search_ranks_notes_matching_more_words_first(vault):
    # "video" and "ollama" appear together only in the video note, so it comes first.
    hits = vault.search_notes("video ollama")

    assert hits[0].path == "Projects/Video processing.md"
    assert "Projects/Ollama setup.md" in [hit.path for hit in hits]


# The notes say "classify videos": a query with other forms of the same words must still find them.
@pytest.mark.parametrize(
    "query",
    ["classifying videos", "classify video", "what did I write about classifying videos"],
)
def test_search_matches_related_word_forms(vault, query):
    assert vault.search_notes(query)[0].path == "Projects/Video processing.md"


def test_search_is_case_insensitive_and_returns_a_snippet(vault):
    hit = vault.search_notes("KEEP_ALIVE")[0]

    assert hit.path == "Projects/Ollama setup.md"
    assert "OLLAMA_KEEP_ALIVE" in hit.snippet


def test_search_with_no_matches_or_an_empty_query_returns_nothing(vault):
    assert vault.search_notes("kubernetes") == []
    assert vault.search_notes("   ") == []
    # Very short words are ignored, so a query made only of them finds nothing.
    assert vault.search_notes("a of is") == []


# The snippet is what the model sees before deciding to read a note, so it must come from the body
# (not from the tags in the frontmatter) and from the line that matches the most words.
def test_snippet_skips_the_frontmatter_and_picks_the_best_line(vault):
    hit = vault.search_notes("ollama keep model loaded default")[0]

    assert hit.path == "Projects/Ollama setup.md"
    assert hit.snippet != "- ollama"
    assert "5 minutes" in hit.snippet


# Excalidraw drawings ("name.excalidraw.md") are mostly compressed JSON, not readable notes.
def test_excalidraw_drawings_are_not_notes(tmp_path):
    (tmp_path / "note.md").write_text("workbench plan")
    (tmp_path / "workbench.excalidraw.md").write_text("workbench plan " + "x" * 1000)
    vault = Vault(tmp_path)

    assert vault.list_notes() == ["note.md"]
    assert [hit.path for hit in vault.search_notes("workbench")] == ["note.md"]
    with pytest.raises(VaultError):
        vault.read_note("workbench.excalidraw.md")


# The vault itself lists every note; only what is shown to the model is cut (see cut_listing).
def test_list_notes_returns_every_note_even_in_a_big_vault(tmp_path):
    for number in range(MAX_LISTED_NOTES + 5):
        (tmp_path / f"note-{number:03d}.md").write_text("x")

    assert len(Vault(tmp_path).list_notes()) == MAX_LISTED_NOTES + 5
