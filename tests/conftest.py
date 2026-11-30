from pathlib import Path

import pytest
from pydantic_ai import models

from app.vault import Vault

FIXTURE_VAULT = Path(__file__).parent / "fixtures" / "vault"

# Safety net for every test: if any of them tried to call a real model, it fails instead of
# spending time or tokens.
models.ALLOW_MODEL_REQUESTS = False


# A tiny vault with 3 notes: tests never touch a real vault.
@pytest.fixture
def vault() -> Vault:
    return Vault(FIXTURE_VAULT)
