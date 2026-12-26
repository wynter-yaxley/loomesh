"""M5.5-A. Score every method on identical held-out support."""

import json

from tools import ablation


def test_ablation_registration():
    for amplitude in (0, 2):
        group = ablation.registration(amplitude)
        json.dumps(group, allow_nan=False)
        methods = group["methods"]
        assert set(methods) == {"coarse", "ecc", "rbf"}
        assert group["n"] == 256 and group["controls"] == 120
        for row in methods.values():
            assert row["valid_fraction"] >= 0.99 and row["handedness"] == 1
            assert 0 <= row["median_px"] <= row["p95_px"] <= row["max_px"]
        assert methods["ecc"]["p95_px"] < methods["coarse"]["p95_px"]
        if amplitude:
            assert group["mode"] == "homog_plus_rbf"
            assert methods["rbf"]["p95_px"] < methods["ecc"]["p95_px"]
        else:
            assert methods["ecc"]["p95_px"] <= 1
        assert methods["rbf"]["p95_px"] <= 1


def test_ablation_cloth():
    rows = ablation.cloth()
    json.dumps(rows, allow_nan=False)
    assert set(rows) == {"none", "gaussian", "quadratic", "tps", "masked_tps"}
    final = rows["masked_tps"]
    assert final["rmse_mm"] <= 0.05 and final["max_mm"] < 0.08
    assert final["peak_relative"] <= 0.1 and final["volume_relative"] <= 0.2
    assert final["offset_mm"] <= 0.15
    assert final["volume_relative"] < rows["tps"]["volume_relative"]
    assert final["rmse_mm"] < rows["gaussian"]["rmse_mm"] < rows["none"]["rmse_mm"]


def test_ablation_display():
    rows = ablation.display()
    json.dumps(rows, allow_nan=False)
    assert set(rows) == {"raw", "global", "local", "both"}
    assert rows["global"]["protected_changed"] > 0
    for label in ("local", "both"):
        assert rows[label]["protected_changed"] == 0
        assert rows[label]["angle_deg"] < 0.45 * rows["raw"]["angle_deg"]
    assert rows["local"]["rmse_u8"] == rows["raw"]["rmse_u8"]
    assert rows["both"]["rmse_u8"] < 0.35 * rows["raw"]["rmse_u8"]
