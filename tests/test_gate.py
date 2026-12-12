from eval.gate import check

TH = {"max_drop": 0.05, "smoke": {"recall@5": {"min": 0.95}, "gate_false_decline_rate": {"max": 0.10}}}


def test_passes_inside_thresholds():
    assert check("smoke", {"recall@5": 0.97, "gate_false_decline_rate": 0.03}, TH) == []


def test_absolute_min_and_max():
    f = check("smoke", {"recall@5": 0.90, "gate_false_decline_rate": 0.2}, TH)
    assert len(f) == 2 and "below the minimum" in f[0] and "above the maximum" in f[1]


def test_drop_versus_previous_run():
    prev = {"summary": {"recall@5": 1.0, "gate_false_decline_rate": 0.0}}
    f = check("smoke", {"recall@5": 0.96, "gate_false_decline_rate": 0.08}, {**TH, "max_drop": 0.03}, prev)
    assert any("dropped 1.0 -> 0.96" in x for x in f) and any("rose" in x for x in f)


def test_missing_metric_fails():
    assert check("smoke", {"recall@5": 1.0}, TH) == ["gate_false_decline_rate: missing from results"]
