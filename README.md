# VisualDecision: Stability of Visual Decision Models

How often does a model change its choice on repeated calls, and how does that compare with disagreement after an answer-preserving change to the image? VisualDecision covers 386 questions and 6,504 versions from seven sources across six domains (natural scenes, scene text, documents, charts, scientific diagrams, and geometry). Visual changes affect framing, photometry, image quality, and chart style. Other versions vary wording or choice order, or provide rendering and compositing controls. The dataset is exploratory because construction used deterministic checks, model review of visual evidence, and independent model review of authored choices, all without human verification. Each of 13 conditions (eight native decision APIs or heads and five paired greedy generative controls) receives three requests per version (R3). An extractor blind to the image and gold answer maps free responses to displayed choices. We measure within-version disagreement (W), base–variant disagreement (C), and the shift after subtracting mean within-version disagreement (S).

## Install

From the repository root, create and activate a Python environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Local inference uses CUDA, torch, transformers, and the model snapshots specified in `visualdecision/profiles.py`. Set `MODEL_SNAPSHOT` to the appropriate local directory or use the pinned Hugging Face cache entry. The Qwen and Gemma controls use vllm. AutoTrust uses its author's decision server. Hosted conditions use `TYPESAFE_API_KEY` or `OPENAI_API_KEY`. Blind extraction uses `OPENAI_API_KEY`.

## Data

The scripts read official source downloads and a per-version recipe table. Analysis also reads study metadata files. [Data formats](docs/data.md)
<!-- TODO: data URL -->

## Run the pipeline

1. **Prepare sources.** Unpack each source under `downloads/<source>/` and save the recipe table as `recipes.jsonl`. Each invocation joins native questions, images, and annotations into one source index.

   ```sh
   for source in gqa textvqa docvqa chartqa plotqa ai2d geometry3k; do
     python -m scripts.prepare_sources --source "$source" --root "downloads/$source" \
       --versions recipes.jsonl --out "artifacts/sources/$source.jsonl"
   done
   ```

2. **Build versions.** Read the recipes, source indexes, and native images. Write closed-choice rows to `artifacts/built/versions.jsonl` and the corresponding files to `artifacts/built/images/`.

   ```sh
   python -m scripts.build_versions --versions recipes.jsonl --sources artifacts/sources --out artifacts/built
   ```

3. **Collect R3 observations.** In a new `artifacts/study/` directory, copy the five top-level metadata files listed in [the bundle schema](docs/data.md#statistics-bundle). Create an empty `conditions/<condition>/` subdirectory there for each condition. Run each profile on the built versions and images. For a native condition such as `d1`, write observations directly.

   ```sh
   python -m scripts.run --versions artifacts/built/versions.jsonl --images artifacts/built/images \
     --condition d1 --out artifacts/study/conditions/d1/observations.jsonl
   ```

   For each generative control, save the run separately, then extract its final choices. Here is the LFM control.

   ```sh
   python -m scripts.run --versions artifacts/built/versions.jsonl --images artifacts/built/images \
     --condition lfm_greedy --out artifacts/lfm_greedy.jsonl
   python -m scripts.extract --versions artifacts/built/versions.jsonl --run artifacts/lfm_greedy.jsonl \
     --out artifacts/study/conditions/lfm_greedy/observations.jsonl
   ```

4. **Analyze.** Read the study metadata and all 13 condition observation files. Write aggregate CSVs and the paired-voting JSON. [Metric definitions](docs/metrics.md)

   ```sh
   python -m scripts.analyze --bundle artifacts/study --out artifacts/tables
   ```

## Repository layout

```text
README.md                         Benchmark and usage
LICENSE                           MIT licence
requirements.txt                  Core dependencies
.gitignore                        Local exclusions
docs/
  data.md                         Schemas, downloads, and licences
  metrics.md                      Estimators and comparisons
visualdecision/
  __init__.py                     Package entry
  analysis.py                     Aggregation and uncertainty
  sources.py                      Upstream dataset readers
  build.py                        Image transforms and version assembly
  plotqa.py                       PlotQA chart renderer
  choices.py                      Canonical choices and display order
  profiles.py                     Condition settings and revisions
  models.py                       Model requests and response decoding
  run.py                          Repeat scheduling and observations
  extract.py                      Blind answer extraction
scripts/
  __init__.py                     CLI package entry
  prepare_sources.py              Join source records
  build_versions.py               Rebuild version rows and images
  run.py                          Execute one condition
  extract.py                      Resolve generative choices
  analyze.py                      Recompute paper tables
  serve_autotrust_decision.py     Launch the AutoTrust head
tests/
  test_analysis.py                Disagreement, transfers, and weighting
  test_build.py                   Choice identity and image transforms
  test_run.py                     Display order and response mapping
```

## Citation

*VisualDecision: Stability of Visual Decision Models*
<!-- TODO: arXiv link -->
<!-- TODO: BibTeX -->

## Licence

The code uses the [MIT licence](LICENSE). Source datasets retain their [upstream terms](docs/data.md#source-downloads).
