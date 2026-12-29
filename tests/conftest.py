import os

import pytest

from mkt.data import fixture

os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mkt-mpl")


@pytest.fixture(scope="session")
def frame():
    return fixture(path=None)
