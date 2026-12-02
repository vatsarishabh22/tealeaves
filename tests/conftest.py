from __future__ import annotations

from pathlib import Path

import pytest

from tealeaves import Preregistration


@pytest.fixture(scope="session")
def rules() -> Preregistration:
    return Preregistration.load("phase0g")


@pytest.fixture(scope="session")
def results() -> Path:
    """The frozen Phase 0 result files the equivalence tests replay (repo data, not package data)."""
    return Path(__file__).parent.parent / "studies" / "phase0" / "results"


@pytest.fixture(params=["bert-base-uncased", "roberta-base", "gpt2", "pythia-160m"])
def model(request: pytest.FixtureRequest) -> str:
    """The four Phase 0 models, as their result files name them."""
    return request.param
