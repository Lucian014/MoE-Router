"""The readiness file of `moe-router index`."""
from shared.lifecycle import set_ready


def test_set_ready(tmp_path):
    f = tmp_path / "ready"
    set_ready(str(f), True)
    assert f.exists()
    set_ready(str(f), True)              # idempotent
    set_ready(str(f), False)
    assert not f.exists()
    set_ready(str(f), False)             # no error when already gone
