from pydantic import BaseModel


# Typed output of the agent: the answer plus the notes it used, so the answer can be verified.
class NotesAnswer(BaseModel):
    # In the language of the question. If the notes do not contain the answer, it says so.
    answer: str
    # Paths of the notes the answer is based on, relative to the vault (for example
    # "Projects/Ollama setup.md"). Empty if no note was relevant.
    sources: list[str]
