from pathlib import Path

import pytest

from app.vault import Vault

FIXTURE_VAULT = Path(__file__).parent / "fixtures" / "vault"


# A tiny vault with 3 notes: tests never touch a real vault.
@pytest.fixture
def vault() -> Vault:
    return Vault(FIXTURE_VAULT)
