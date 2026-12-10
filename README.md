<div align="center">

# VisualDecision

### *Stability of Visual Decision Models*

[![arXiv:2612.14465](https://img.shields.io/badge/arXiv-2612.14465-B31B1B?style=flat-square&labelColor=262A35)](https://arxiv.org/abs/2612.14465) [![Paper PDF](https://img.shields.io/badge/Paper-PDF-5D6371?style=flat-square&labelColor=262A35)](https://arxiv.org/pdf/2612.14465) [![Project page](https://img.shields.io/badge/Project_page-VisualDecision-5D6371?style=flat-square&labelColor=262A35)](https://trilarflagz.github.io/VisualDecision/) [![License: MIT](https://img.shields.io/badge/License-MIT-5D6371?style=flat-square&labelColor=262A35)](LICENSE)

**386** questions · **6,504** versions · **7** sources · **6** domains · **13** conditions · **3** calls per version

[Overview](#overview) · [Measures](#what-we-measure) · [Benchmark](#benchmark) · [Conditions](#conditions) · [Quick start](#quick-start) · [Citation](#citation)

<img src="docs/assets/teaser.svg" width="100%" alt="Three calls return A, A, B on the base image and B, B, B on its variant, and the nine cross-version pairs show how repeat noise and shift contribute to disagreement.">

**[Try now](https://trilarflagz.github.io/VisualDecision/#playground)**<br>
Change any of the six answers to see how repeat noise and visual shift contribute to disagreement.

</div>

> How often does a model change its choice on repeated calls with the same image? How does that compare with disagreement after an answer-preserving change to the image?

## Overview

VisualDecision is an exploratory benchmark covering 386 questions and 6,504 versions from seven sources across six domains. Visual variants change framing, photometry, image quality or chart style. Other versions vary wording or choice order, or provide rendering and compositing controls.

The 13 conditions include eight native decision APIs or heads and five paired greedy generative controls. Each receives three calls per version. A blind extractor maps free responses to displayed choices. To estimate the shift, we subtract mean within-version disagreement from base–variant disagreement.

Three annotators independently reviewed all 5,561 visual variants across 382 questions. For each variant, they compared the edited image with its matched baseline and consulted the question, options, and reference answer. They checked that the edit looked natural, that the reference answer remained uniquely correct, and that the visual evidence needed to answer the question was preserved. The annotators did not see model predictions or answer changes. Every variant was accepted by at least two of the three annotators.

## What we measure

Let $Y_{tr}$ be the choice on valid call $r$ for version $t$. Of its $n_t$ valid calls, $n_{ta}$ select option $a$. Version $0$ is the base.

| Quantity | Compares | Definition |
| --- | --- | --- |
| $W$ | Distinct calls on the same version | $W_t=1-\frac{\sum_a n_{ta}(n_{ta}-1)}{n_t(n_t-1)}$ |
| $C$ | Every valid base call with every valid variant call | $C_{0t}=\frac{\sum_{r,s}\mathbf{1}[Y_{0r}\ne Y_{ts}]}{n_0 n_t}$ |
| $B$ | Repeat disagreement on the base and variant, averaged | $B_{0t}=(W_0+W_t)/2$ |
| $S$ | Cross-version disagreement relative to repeat noise | $S_{0t}=C_{0t}-B_{0t}$ |

$S$ can be negative and is reported as computed. See the [metric definitions for correctness transfers, native probabilities, weights, the bootstrap and RQ4](docs/metrics.md).

## Benchmark

| Domain | Sources |
| --- | --- |
| Natural scenes | [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html) |
| Scene text | [TextVQA](https://textvqa.org/dataset/) |
| Documents | [DocVQA](https://www.docvqa.org/datasets/docvqa) |
| Charts | [ChartQA](https://github.com/vis-nlp/ChartQA), [PlotQA](https://github.com/NiteshMethani/PlotQA) |
| Scientific diagrams | [AI2D](https://registry.opendata.aws/allenai-diagrams/) |
| Geometry | [Geometry3K](https://github.com/lupantech/InterGPS) |

**Version axes**

- Visual changes (framing, photometry, image quality and chart style)
- Wording
- Choice order
- Rendering and compositing controls

## Conditions

| Native decision model | Greedy generative control |
| --- | --- |
| TypeSafe `jev-1.14.0` (`typesafe_jev`) | — |
| OpenAI Decisions API `gpt-6-luna` (`openai_decisions`) | OpenAI Responses API `gpt-6-luna` (`luna_responses_greedy`) |
| `LiquidAI/d1-3B` (`d1`) | `LiquidAI/LFM2.5-VL-3B` (`lfm_greedy`) |
| `Cloudflare/clef-flash` (`clef`) | `Qwen/Qwen3.5-9B` (`qwen35_greedy`) |
| `vllm-sr/d3-flash` (`d3`) | `Qwen/Qwen3.5-9B` (`qwen35_greedy`) |
| `akhilaaa3/Jev-Omni` (`jev_omni`) | `google/gemma-4-12B-it` (`gemma4_greedy`) |
| `autotrust/JEV-27B-VL` (`autotrust`) | `Qwen/Qwen3.8-27B` (`qwen38_greedy`) |
| `perplexity-ai/pplx-decider-v1.2` (`pplx_decider`) | `Qwen/Qwen3.8-27B` (`qwen38_greedy`) |

Every condition receives three requests per version (R3), with thinking off. An extractor that sees neither the image nor the gold answer maps each generative answer to a displayed choice.

## Quick start

**Install.** From the repository root, create and activate a Python environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

- Local inference uses CUDA, torch, transformers and the model snapshots in `visualdecision/profiles.py`.
- Set `MODEL_SNAPSHOT` to the local snapshot directory or use the pinned Hugging Face cache entry.
- The Qwen and Gemma controls use vLLM. AutoTrust serves decisions locally using its author’s runtime.
- Hosted conditions use `TYPESAFE_API_KEY` or `OPENAI_API_KEY`. Blind extraction uses `OPENAI_API_KEY`.

**Data.** The scripts read official source downloads and a per-version recipe table. Analysis also reads study metadata files. [Data formats](docs/data.md)
<!-- TODO: data URL -->

<p align="center">
  <img src="docs/assets/data-workflow.svg" width="600" alt="Data workflow. Build versions from source datasets and recipes, run each condition three times, and analyze native choices or blindly extracted text responses alongside study metadata.">
</p>

### 1. Prepare sources

Unpack each source under `downloads/<source>/` and save the recipe table as `recipes.jsonl`. Each invocation joins native questions, images, and annotations into one source index.

```sh
for source in gqa textvqa docvqa chartqa plotqa ai2d geometry3k; do
  python -m scripts.prepare_sources --source "$source" --root "downloads/$source" \
    --versions recipes.jsonl --out "artifacts/sources/$source.jsonl"
done
```

### 2. Build versions

Read the recipes, source indexes, and native images. Write closed-choice rows to `artifacts/built/versions.jsonl` and the corresponding files to `artifacts/built/images/`.

```sh
python -m scripts.build_versions --versions recipes.jsonl --sources artifacts/sources --out artifacts/built
```

### 3. Collect R3 observations

In a new `artifacts/study/` directory, copy the five top-level metadata files listed in [the bundle schema](docs/data.md#statistics-bundle). Create an empty `conditions/<condition>/` subdirectory there for each condition. Run each profile on the built versions and images. For a native condition such as `d1`, write observations directly.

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

### 4. Analyze

Read the study metadata and all 13 condition observation files. Write aggregate CSVs and the paired-voting JSON. [Metric definitions](docs/metrics.md)

```sh
python -m scripts.analyze --bundle artifacts/study --out artifacts/tables
```

## Repository layout

<details><summary>Show files</summary>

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

</details>

## Citation

```bibtex
@misc{tian2026visualdecisionstabilityvisualdecision,
  title = {VisualDecision: Stability of Visual Decision Models},
  author = {Jingqi Tian and Zixiang Xu and Yiheng Du and Xu Jiang and
            Junyuan Xiao and Xingming Shui and Qingqian Yang and Zhihuan Jiang and
            Deyi Zhu and Wenhao Zhang and Jiayu Ding and Kuanwei Lin and Hongbo Jin},
  year = {2026},
  eprint = {2612.14465},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.14465},
}
```

## Licence

The code uses the [MIT licence](LICENSE). Source datasets retain their [upstream terms](docs/data.md#source-downloads).
