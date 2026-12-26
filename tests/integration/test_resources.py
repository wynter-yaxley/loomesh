import pytest

from tools.benchmark import measure, validate


def test_resource_measurements(tmp_path):
    stats = measure(tmp_path)
    assert not list(tmp_path.iterdir())
    assert stats["points"] == 16384 and stats["repeats"] == 4
    assert stats["wall_s"] > 0 and stats["cpu_s"] >= 0
    assert stats["peak_disk_bytes"] > 0 and stats["peak_rss_bytes"] > 0
    assert stats["max_error_mm"] <= 1e-9
    with pytest.raises(RuntimeError, match="growth"):
        validate({**stats, "handle_delta": 20})
    with pytest.raises(ValueError, match="invalid"):
        validate({**stats, "max_error_mm": float("nan")})
