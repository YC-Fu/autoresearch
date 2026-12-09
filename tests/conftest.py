from pathlib import Path

import pytest

from tasks.pkdd15_taxi.prepare_data import prepare


@pytest.fixture(scope="session")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("porto")
    data, sample, private = [root / name for name in ("prepared", "sample", "private_test")]
    prepare(Path("unused"), data, sample, private, synthetic=True)
    return data, sample, private
