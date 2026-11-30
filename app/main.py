import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from pydantic_ai.exceptions import AgentRunError, UserError

from app.agent import MODEL, ask as ask_agent, vault_from_env
from app.schemas import NotesAnswer
from app.vault import Vault, VaultError

logger = logging.getLogger(__name__)

# Fixed messages: they never include model text, paths or other internal details. The detail is
# written to the log, not sent to the client.
MODEL_ERROR_DETAIL = "The AI model failed or is unavailable."
VAULT_ERROR_DETAIL = "The vault is not configured."

# Uvicorn's logger: its messages come out with the same format (INFO:     ...) and level as the
# startup ones. With logging.getLogger(__name__) the info messages would not show.
startup_logger = logging.getLogger("uvicorn.error")


# Runs on startup (before the yield): shows which model and vault the API is using. Problems are
# only warnings, the app starts anyway so /health keeps working.
@asynccontextmanager
async def lifespan(app: FastAPI):
    startup_logger.info("AI model: %s", MODEL)
    try:
        vault = vault_from_env()
    except VaultError as error:
        startup_logger.warning("%s /ask will return 500 until it is fixed.", error)
    else:
        startup_logger.info("Vault: %s (%d notes)", vault.root, len(vault.list_notes()))
    yield


app = FastAPI(title="Obsidian notes manager", lifespan=lifespan)


# Dependency that provides the vault: the handler does not know where it comes from, and tests
# replace it with app.dependency_overrides[get_vault] to use a fixture vault.
def get_vault() -> Vault:
    try:
        return vault_from_env()
    except VaultError:
        logger.exception("The vault is not available")
        raise HTTPException(status_code=500, detail=VAULT_ERROR_DETAIL)


# Health check: tells whether the API is alive. It does not call the model or read the vault.
@app.get("/health")
async def health():
    return {"status": "ok"}


# Question about the notes, for example: /ask?question=what did I write about Ollama
# The agent searches and reads the notes it needs and returns a NotesAnswer (answer and sources).
#
# Response codes:
#   200: answer (it may say that the notes do not contain it).
#   500: the vault is not configured (VAULT_PATH missing or the folder does not exist).
#   502: the model is not available or never produced a valid answer (Ollama off, HTTP error,
#        output that stayed invalid after the retries).
@app.get(
    "/ask",
    responses={
        500: {"description": "The vault is not configured"},
        502: {"description": "The AI model failed or is unavailable"},
    },
)
async def ask(question: str, vault: Vault = Depends(get_vault)) -> NotesAnswer:
    try:
        return await ask_agent(question, vault)
    except (AgentRunError, UserError):
        logger.exception("The agent failed while answering %r", question)
        raise HTTPException(status_code=502, detail=MODEL_ERROR_DETAIL)


# Only runs when this file is launched directly (python -m app.main), not when it is imported.
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
