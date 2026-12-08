from hashlib import sha256

from PIL import Image

from visualdecision.build import _raster, crop_box
from visualdecision.choices import bind_choices


def test_native_ids_and_gold_follow_options_through_permutations():
    base = {"choices": [{"choice_id": "0", "text": "green"}, {"choice_id": "1", "text": "red"},
                        {"choice_id": "2", "text": "blue"}], "reference_answers": ["1"]}
    recipe = {"native_case_group": "colour", "options": ["up", "down"], "gold_text": "up"}
    original, gold = bind_choices(base, recipe)
    ids = [c["choice_id"] for c in original]
    assert len(set(ids)) == 3
    assert [c["text"] for c in original] == ["green", "red", "blue"]
    assert gold == [ids[1]]
    assert ids[1] == "cc-" + sha256(b'["colour","native","1"]').hexdigest()

    for name, positions in [("reverse", [2, 1, 0]), ("cycle_shift_1", [1, 2, 0])]:
        choices, accepted = bind_choices(base, dict(recipe, parameters={"permutation": name}))
        assert [c["label"] for c in choices] == ["A", "B", "C"]
        assert [c["text"] for c in choices] == [original[i]["text"] for i in positions]
        assert [c["canonical_choice_id"] for c in choices] == [ids[i] for i in positions]
        assert [c["choice_id"] for c in choices] == [ids[i] for i in positions]
        assert accepted == gold


def test_authored_choices_bind_by_text_and_preserve_gold_in_display_order():
    base = {"choices": [], "reference_answers": ["red"]}
    recipe = {"native_case_group": "colour", "options": ["blue", "red", "green"], "gold_text": "red"}
    choices, gold = bind_choices(base, recipe)
    by_text = {c["text"]: c["choice_id"] for c in choices}
    assert set(by_text) == {"blue", "red", "green"}
    assert len(set(by_text.values())) == 3
    assert gold == [by_text["red"]]
    assert by_text["red"] == "cc-" + sha256(b'["colour","constructed","red"]').hexdigest()
    permuted = dict(recipe, options=["red", "green", "blue"])
    assert bind_choices(base, permuted) == (choices, gold)

    order = [by_text[text] for text in ("green", "blue", "red")]
    displayed, accepted = bind_choices(base, dict(permuted, display_order=order))
    assert [(c["label"], c["text"]) for c in displayed] == [("A", "green"), ("B", "blue"), ("C", "red")]
    assert [c["canonical_choice_id"] for c in displayed] == order
    assert accepted == gold


def test_gamma_lut_preserves_alpha():
    image = Image.new("RGBA", (1, 1), (0, 128, 255, 73))
    result = _raster(image, {"operation": "gamma", "parameters": {"gamma": 2}}, {}, b"")
    assert result.getpixel((0, 0)) == (0, 64, 255, 73)


def test_crop_expands_evidence_and_clips_at_image_edge():
    regions = [{"kind": "full_image_context", "box": [0, 0, 20, 20]},
               {"box": [1.5, 4, 5, 8]}, {"polygon": [[4, 7], [9.5, 11], [6, 10]]}]
    assert crop_box(regions, (20, 20), 0.25) == (0, 2, 12, 13)
