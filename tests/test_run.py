import json

import pytest

from visualdecision.extract import extract
from visualdecision.models import build_request
from visualdecision.profiles import PROFILES
from visualdecision.run import observation, row_key


def version(name, texts):
    choices = [{"choice_id": f"id-{text}", "label": label, "text": text}
               for label, text in zip("ABC", texts)]
    return dict(case_id="example", variant_id=name, dataset="gqa", question="Which colour?",
                choices=choices, gold_choice_id="id-green")


def test_request_uses_displayed_option_order():
    row = version("reverse", ["red", "green", "blue"])
    native = build_request("jev_omni", row, "image.png")
    assert native["options"] == ["A: red", "B: green", "C: blue"]
    greedy = build_request("lfm_greedy", row, "image.png")
    prompt = greedy["messages"][1]["content"][1]["text"]
    assert prompt.splitlines() == ["Question: Which colour?", "Options:", "A. red",
                                   "B. green", "C. blue", "Answer:"]


def test_observation_maps_returned_choice_and_normalizes_native_probabilities():
    row = version("reverse", ["red", "green", "blue"])
    result = dict(returned_model=PROFILES["d1"]["model_id"], choice="B",
                  probabilities={"C": 0.1, "A": 0.7, "B": 0.2005})
    obs = observation("d1", row, 0, result, 0.0)
    assert obs["answer_valid"] and obs["choice"] == "id-green"
    assert obs["probability_valid"]
    assert obs["q"] == pytest.approx({"id-red": 0.7 / 1.0005, "id-green": 0.2005 / 1.0005,
                                      "id-blue": 0.1 / 1.0005})


def test_extraction_binds_the_same_label_to_each_versions_display(monkeypatch, tmp_path):
    original = version("base", ["blue", "green", "red"])
    reverse = version("reverse", ["red", "green", "blue"])
    versions, run, out = (tmp_path / name for name in ("versions.jsonl", "run.jsonl", "out.jsonl"))
    versions.write_text("".join(json.dumps(row) + "\n" for row in (original, reverse)))
    answer = "I select A."
    records = [dict(condition="lfm_greedy", row_key=row_key(row), repeat_index=0, final_text=answer,
                    finish_reason="stop", observation={"extraction_status": "pending"})
               for row in (original, reverse)]
    run.write_text("".join(json.dumps(record) + "\n" for record in records))

    def extractor_response(condition, payload):
        prompt = payload["input"][0]["content"][0]["text"]
        tasks = json.loads(prompt.splitlines()[-1])["tasks"]
        decisions = []
        for task in tasks:
            assert set(task) == {"task_id", "question", "options", "response_text", "finish_reason"}
            assert all(set(option) == {"label", "text"} for option in task["options"])
            decisions.append(dict(task_id=task["task_id"], status="extracted", label="A",
                                  evidence_spans=[dict(start=0, end=len(answer), text=answer)]))
        return dict(status="completed", model="gpt-6-luna", output_text=json.dumps(decisions))

    monkeypatch.setattr("visualdecision.extract.post_json", extractor_response)
    extract(versions, run, out)
    results = {r["row_key"]: r["observation"] for r in map(json.loads, out.read_text().splitlines())}
    assert results[row_key(original)]["choice"] == "id-blue"
    assert results[row_key(reverse)]["choice"] == "id-red"
    assert all(obs["answer_valid"] and obs["extraction_status"] == "extracted" for obs in results.values())
