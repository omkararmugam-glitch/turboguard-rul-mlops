import pytest
from fixtures import write_fake_raw


@pytest.fixture
def raw_dir(tmp_path):
    return write_fake_raw(tmp_path / "raw")
