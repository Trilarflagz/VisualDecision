import pytest

from visualdecision.analysis import aggregate, version_points


def test_r3_disagreement_and_correctness_transfers():
    shared = dict(dataset="gqa", native_case_group="question", case_id="case",
                  base_variant_id="original", gold_choice_id="gold")
    rows = {key: dict(shared, variant_id=key) for key in ("original", "crop")}
    weights = {"original": {"axis": "base"}, "crop": {"axis": "visual"}}
    answers = {"original": ["gold", "gold", "other"], "crop": ["other", "gold", "gold"]}
    observations = {
        key: [dict(choice=a, answer_valid=True, probability_valid=False, status="finished",
                   response=True) for a in choices]
        for key, choices in answers.items()
    }

    points = version_points(rows, weights, observations)
    pair = points["crop"]
    assert points["original"]["W"] == pytest.approx(2 / 3)
    assert pair["W"] == pytest.approx(2 / 3)
    assert pair["B"] == pytest.approx(2 / 3)
    assert pair["C"] == pytest.approx(4 / 9)
    assert pair["S"] == pytest.approx(-2 / 9)
    assert pair["valid_answer_pairs"] == 9
    for transfer, count in {"CC": 4, "CE": 2, "EC": 2,
                            "EE_same_wrong": 1, "EE_different_wrong": 0}.items():
        assert pair[transfer] * pair["valid_answer_pairs"] == pytest.approx(count)


@pytest.mark.parametrize(("selected", "expected"), [
    ("gqa", 1 / 6), ("textvqa", 1 / 6), ("docvqa", 1 / 6),
    ("ai2d", 1 / 6), ("geometry3k", 1 / 6), ("chartqa", 1 / 12), ("plotqa", 1 / 12),
])
def test_source_contribution_to_six_domain_macro(selected, expected):
    sources = ("gqa", "textvqa", "docvqa", "ai2d", "geometry3k", "chartqa", "plotqa")
    entries = [(dict(source=s, origin_proxy="image", native_question="question", source_weight=1),
                {"W": int(s == selected)}) for s in sources]
    macro, _, _ = aggregate(entries, "W")
    assert macro == pytest.approx(expected)
