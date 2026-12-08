"""Read one unpacked source at a time, including directories nested under a download wrapper.

GQA joins val_balanced_questions.json, val_sceneGraphs.json and images/*.jpg.
TextVQA joins TextVQA_0.5.1_val.json, TextVQA_Rosetta_OCR_v0.2_val.json and train_images/.
DocVQA uses the Task 1 validation v1.0 QA, its documents/ images and page-stem JSONs
under the official OCR directory. Unpack the QA, images and OCR under a common root.
ChartQA joins val/val_{human,augmented}.json with val/png/ and val/annotations/.
PlotQA uses the validation qa_pairs_V1.json, annotations.json and png/ directory.
AI2D uses questions/, annotations/ and images/ from the original word-label presentation.
Geometry3K uses val/<problem ID>/{data.json,img_diagram.png}.
"""

import json
from pathlib import Path

SOURCES = ("gqa", "textvqa", "docvqa", "chartqa", "plotqa", "ai2d", "geometry3k")


def _json(path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def _one(root, pattern):
    # Multiple releases/splits under the same root must not silently change a join.
    path, = (p for p in root.glob(pattern) if "__MACOSX" not in p.parts)
    return path


def _item(source, source_id, question, image, answers, options=(), **extra):
    return {"source": source, "source_id": str(source_id), "question": question,
            "image_path": str(image), "reference_answers": answers,
            "choices": [{"choice_id": str(i), "label": chr(65 + i), "text": text}
                        for i, text in enumerate(options)], **extra}


def _bounds(points):
    xs, ys = zip(*points)
    return {"box": [min(xs), min(ys), max(xs), max(ys)]}


def _xywh(box):
    x, y = box["x"], box["y"]
    return {"box": [x, y, x + box["w"], y + box["h"]]}


def _gqa(root, wanted):
    questions = _json(_one(root, "**/val_balanced_questions.json"))
    graphs = _json(_one(root, "**/val_sceneGraphs.json"))
    images = _one(root, "**/images")
    for qid, q in questions.items():
        if wanted is not None and qid not in wanted:
            continue
        image_id = str(q["imageId"])
        yield _item("gqa", qid, q["question"], images / (image_id + ".jpg"), [q["answer"]],
                    evidence=[_xywh(obj) for obj in graphs[image_id]["objects"].values()])


def _textvqa(root, wanted):
    questions = _json(_one(root, "**/TextVQA_0.5.1_val.json"))["data"]
    ocr = _json(_one(root, "**/TextVQA_Rosetta_OCR_v0.2_val.json"))["data"]
    by_image = {entry["image_id"]: entry for entry in ocr}
    images = _one(root, "**/train_images")  # The official train/val archive shares this folder.
    for q in questions:
        qid, image_id = str(q["question_id"]), q["image_id"]
        if wanted is not None and qid not in wanted:
            continue
        annotation = by_image.get(image_id)
        width, height = q["image_width"], q["image_height"]
        evidence = []
        for word in annotation["ocr_info"] if annotation is not None else ():
            b = word["bounding_box"]
            x, y = b["top_left_x"], b["top_left_y"]
            box = [width * x, height * y, width * (x + b["width"]), height * (y + b["height"])]
            evidence.append({"box": box})
        yield _item("textvqa", qid, q["question"], images / (image_id + ".jpg"), q["answers"],
                    evidence=evidence)


def _docvqa(root, wanted):
    qa = _json(_one(root, "**/*val*v1.0*.json"))
    names = {Path(q["image"]) for q in qa["data"]
             if wanted is None or str(q["questionId"]) in wanted}
    stems = {name.stem for name in names}
    pages, ocr = {}, {}
    for path in root.rglob("*"):
        if path.stem not in stems:
            continue
        if Path(path.parent.name, path.name) in names:
            index = pages
        elif path.suffix == ".json" and any("ocr" in p.lower() for p in path.relative_to(root).parts[:-1]):
            index = ocr
        else:
            continue
        if path.stem in index:
            raise ValueError(f"Ambiguous DocVQA page {path.name}")
        index[path.stem] = path
    for q in qa["data"]:
        qid = str(q["questionId"])
        if wanted is not None and qid not in wanted:
            continue
        name = Path(q["image"])
        image = pages[name.stem]
        annotation = _json(ocr[name.stem])
        evidence = []
        page_key, = annotation.keys() & {"recognitionResults", "readResults"}
        for page in annotation[page_key]:
            for line in page["lines"]:
                for word in line.get("words") or [line]:
                    coords = word["boundingBox"]
                    evidence.append(_bounds(zip(coords[::2], coords[1::2])))
        yield _item("docvqa", qid, q["question"], image, q["answers"], evidence=evidence)


def _chart_boxes(value, ref):
    if isinstance(value, dict):
        if value.keys() == {"x", "y", "w", "h"}:
            # The whole-image figure context is never a crop target.
            if ref != "/general_figure_info/figure_info/bbox":
                yield _xywh(value)
        else:
            for key, child in value.items():
                yield from _chart_boxes(child, f"{ref}/{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _chart_boxes(child, f"{ref}/{i}")


def _chartqa(root, wanted):
    for path in sorted(root.glob("**/val/val_*.json")):
        for i, q in enumerate(_json(path)):
            qid = f"{path.stem}:{i}"
            if wanted is not None and qid not in wanted:
                continue
            image = path.parent / "png" / q["imgname"]
            annotation = path.parent / "annotations" / (image.stem + ".json")
            boxes = list(_chart_boxes(_json(annotation), "")) if annotation.exists() else []
            yield _item("chartqa", qid, q["query"], image, [q["label"]], evidence=boxes)


def _plotqa(root, wanted):
    questions = _json(_one(root, "**/qa_pairs_V1.json"))["qa_pairs"]
    if wanted is not None:
        pairs = {tuple(json.loads(k.removeprefix("plotqa_native:"))) for k in wanted}
        questions = [q for q in questions if (q["image_index"], q["question_id"]) in pairs]
    image_ids = {q["image_index"] for q in questions}
    by_image = {a["image_index"]: a for a in _json(_one(root, "**/annotations.json"))
                if a["image_index"] in image_ids}
    images = _one(root, "**/png")
    for q in questions:
        image_id = q["image_index"]
        pair = json.dumps([image_id, q["question_id"]], ensure_ascii=False, separators=(",", ":"))
        qid = "plotqa_native:" + pair
        yield _item("plotqa", qid, q["question_string"], images / f"{image_id}.png", [q["answer"]],
                    source_metadata={"chart_annotation": by_image[image_id]})


def _ai2d(root, wanted):
    questions = _one(root, "**/questions")
    for path in sorted(questions.glob("*.json")):
        doc = _json(path)
        image = questions.parent / "images" / doc["imageName"]
        for question, q in doc["questions"].items():
            qid = q["questionId"]
            if (wanted is not None and qid not in wanted) or q["abcLabel"] is not False:
                continue
            annotation = _json(questions.parent / "annotations" / (image.name + ".json"))
            evidence = []
            for kind in ("text", "arrows", "arrowHeads", "blobs", "containers", "meaningfulSpaces",
                         "imageConsts", "relationships"):
                for native in annotation.get(kind, {}).values():
                    if "rectangle" in native:
                        p, r = native["rectangle"]
                        evidence.append({"box": [*p, *r]})
                    if "polygon" in native:
                        evidence.append(_bounds(native["polygon"]))
            yield _item("ai2d", qid, question, image, [str(q["correctAnswer"])],
                        q["answerTexts"], evidence=evidence)


def _geometry3k(root, wanted):
    for path in sorted(root.glob("**/val/*/data.json")):
        qid = path.parent.name
        if wanted is not None and qid not in wanted:
            continue
        q = _json(path)
        answer = ord(q["answer"]) - ord("A")
        yield _item("geometry3k", qid, q["problem_text"].strip(), path.parent / "img_diagram.png",
                    [str(answer)], q["choices"])


def source_items(source, root, source_ids=None):
    """Yield joined validation items (AI2D word-label diagrams) from one unpacked download."""
    readers = {"gqa": _gqa, "textvqa": _textvqa, "docvqa": _docvqa, "chartqa": _chartqa,
               "plotqa": _plotqa, "ai2d": _ai2d, "geometry3k": _geometry3k}
    wanted = None if source_ids is None else set(source_ids)
    yield from readers[source](Path(root).resolve(), wanted)
