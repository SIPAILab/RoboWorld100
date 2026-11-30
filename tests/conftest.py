"""Short-lived model fixtures, removed before whole-tree release verification."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def model_tmpdir():
    with TemporaryDirectory() as directory:
        yield Path(directory)
