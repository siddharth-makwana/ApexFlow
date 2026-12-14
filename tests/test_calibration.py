from eval.calibration import agreement, cohen_kappa, parse_verdict


def test_kappa_perfect_none_and_chance():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9  # 50% agreement at base rate 50% = chance


def test_agreement_and_confusion_matrix():
    r = agreement([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert r["agreement"] == 0.6 and r["confusion_judge_vs_human"] == {"tp": 2, "tn": 1, "fp": 1, "fn": 1}


def test_parse_verdict_tolerates_wrapping_text():
    v = parse_verdict('Sure! {"correct": 1, "faithful": 0, "reason": "adds a number"} done')
    assert v == {"correct": 1, "faithful": 0, "reason": "adds a number"}
    assert parse_verdict("no json here") == {"correct": 0, "faithful": 0, "reason": ""}
