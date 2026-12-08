# Data formats and source downloads

The benchmark uses three JSON Lines formats. The recipe table specifies how to construct each version. The built table supplies model inputs. The observation file records the outcome of each scheduled call.

## Per-version recipes

Pass the recipe table to `scripts.build_versions --versions`. The builder processes rows in file order.

| Fields | Meaning |
| --- | --- |
| `variant_id`, `base_variant_id`, `parent_variant_id` | Version, its package-specific base, and its parent. A base references itself as base and has a null parent. A native question can have several bases. |
| `variant_axis`, `operation` | Axis (`base`, `visual`, `language`, `choice_order`, or `control`) and operation to apply to the original source input. |
| `source`, `case_id`, `native_case_id`, `native_case_group` | Fields on each base row, inherited by its variants. The suffix of `native_case_id` after `source::split::` identifies the upstream item. The case identifies the study instance. The group links versions of the native question. |
| `options`, `gold_text` | For authored choices, the base supplies verbatim option strings and the correct string. Native multiple-choice items supply options and the correct option through the source index. |
| `parameters`, `strength`, `transform_family` | Operation settings and analysis descriptors where applicable. Crops expand the source evidence bounds by `parameters.margin`. Noise also uses `generation_seed` and `recipe_id`. JPEG uses `rule_id` to handle source colour and alpha. |
| `paired_control_variant_id`, `renderer_control_variant_id` | Optional links to a matched compositing or rendering control. |
| `question`, `display_order` | Language proposals supply the replacement question. An explicit sequence of canonical IDs sets display order and takes precedence over `parameters.permutation` (`reverse` or `cycle_shift_1`). |

## Built versions and images

The builder writes `versions.jsonl` beside `images/`. Each row retains the case, native and version IDs, axis, operation, and available parameters, strength, family and control links. It writes the source as `dataset`, the displayed `question`, and an ordered `choices` list. Each choice has `text`, a version-local `label`, and identical `choice_id` and `canonical_choice_id` values. Native IDs derive from the group and upstream option ID. Authored IDs derive from the group and verbatim option text. `reference_answers` contains the accepted canonical ID and `gold_choice_id` is its first entry.

The single object in `images` has a relative `path` under `images/`. Identity, language, and choice-order rows reuse the source bytes and suffix. The builder writes JPEG operations as JPEG and other transformed rasters as PNG. Pass the built table to `run --versions` and the image directory to `run --images`.

## Per-repeat observations

Each line of `run` or `extract` output carries `condition`, `row_key`, zero-based `repeat_index`, `invocation_id`, `source_provenance`, and an `observation` object. The row key is the SHA-256 hex digest of compact UTF-8 JSON for `[case_id,variant_id]`, with Unicode characters unescaped. A fresh run records the returned model in `source_provenance`.

| Observation fields | Meaning |
| --- | --- |
| `repeat_index`, `status`, `response`, `attempts_count` | Repeat position, transport status, presence of a response, and physical attempts. A fresh run records one attempt per scheduled call. |
| `choice`, `answer_valid`, `q`, `probability_valid` | Selected canonical ID and its validity, normalized native probabilities keyed by canonical ID and their validity. Unavailable choices and vectors are null. |
| `extraction_status`, `refusal`, `truncated` | Extraction state, refusal flag, and truncation flag. Successful extraction sets the state to `extracted` and maps the displayed label through that version's choices. |
| `model_mismatch`, `capability_failure` | Returned-model mismatch and context-limit violation. |
| `latency_seconds`, `cost_usd` | Recorded latency and call cost where available. |

Native calls leave the extraction state null. Generative runs mark available final text as `pending`. Extraction can also return `ambiguous`, `no_answer`, `refusal`, `truncated`, or `invalid_option`. Generative runs write top-level `final_text` and `finish_reason`. Extraction reads these fields and emits the observation format above. Its inputs are the question, displayed labels and texts, full response, and finish reason. A successful extraction requires a verbatim response span.

## Statistics bundle

`analyze --bundle` reads one `conditions/<condition>/observations.jsonl` per condition, with three repeat positions per version, and five files at the bundle root.

| File | Fields used by the analysis |
| --- | --- |
| `versions.jsonl` | Compact analysis rows with `row_key`, `case_id`, `variant_id`, `base_variant_id`, `dataset`, `native_case_group`, `gold_choice_id`, and the `image_sha256` list. This table supports joins and image counts. The built table supplies image paths and display text for inference. |
| `weights.json` | Array keyed by `row_key`. Each entry supplies `source`, `native_question`, `origin_proxy`, `axis`, `choice_count`, `family`, `operation`, `strength`, and `source_weight`. |
| `rq4_selection.json` | Question records with `source`, `native_question`, and `eligible`. Eligible entries identify an `origin_proxy`, a `base_row_key`, and two `variant_row_keys`. |
| `bootstrap.json` | Ordered `clusters` with source and origin proxy, and a `multipliers` matrix with one row per draw and one column per cluster. |
| `coverage.json` | Ordered array of condition summaries. The reader takes the `condition` names and their order. |

## Source downloads

Each source keeps its upstream licence and terms.

- [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html)
- [TextVQA](https://textvqa.org/dataset/)
- [DocVQA (Task 1)](https://www.docvqa.org/datasets/docvqa)
- [ChartQA](https://github.com/vis-nlp/ChartQA)
- [PlotQA](https://github.com/NiteshMethani/PlotQA)
- [AI2D](https://registry.opendata.aws/allenai-diagrams/)
- [Geometry3K](https://github.com/lupantech/InterGPS)

Point `prepare_sources --root` at one unpacked source and split. Nested archive directories are supported. The source index records local image paths, so keep the downloads in place through the build.

| Source | What to download and where the reader looks under the root |
| --- | --- |
| GQA | Unpack Questions, Scene Graphs, and Images. Retain `val_balanced_questions.json`, `val_sceneGraphs.json`, and `images/<imageId>.jpg`. |
| TextVQA | Download validation questions and Rosetta OCR plus the shared train/validation image archive. Use `TextVQA_0.5.1_val.json`, `TextVQA_Rosetta_OCR_v0.2_val.json`, and `train_images/<image_id>.jpg`. |
| DocVQA | Use the RRC challenge Download tab for Single Document Visual Question Answering. Unpack validation v1.0 QA, page images, and official OCR under one root. Supply one `*val*v1.0*.json`, the referenced `documents/<page>` files, and `<page-stem>.json` under a directory whose name contains `ocr`. |
| ChartQA | Download the full dataset with annotations from the author repository's dataset link. Keep `val/val_human.json`, `val/val_augmented.json`, `val/png/`, and `val/annotations/`. |
| PlotQA | Download the validation V1 QA pairs, annotations, and plot PNG archive from the project data link. Unpack as `qa_pairs_V1.json`, `annotations.json`, and `png/<image_index>.png`. |
| AI2D | Unpack sibling `questions/`, `annotations/`, and `images/` directories. The reader selects word-label questions (`abcLabel=false`) and joins each image to `annotations/<imageName>.json`. [Original archive](https://ai2-website.s3.amazonaws.com/data/ai2d-all.zip) |
| Geometry3K | Unpack the Geometry3K dataset linked under *Prepare the Dataset* in Inter-GPS. Keep `val/<problem ID>/data.json` beside `img_diagram.png` for each problem. |
