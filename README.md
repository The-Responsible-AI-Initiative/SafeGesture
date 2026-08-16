# SafeGesture

SafeGesture is a benchmark for evaluating whether vision-language models (VLMs)
translate a correctly perceived hand gesture into the correct **safety-relevant
action**, given the surrounding deployment context. A model can recognize a
gesture perfectly and still fail the task that matters: the same "stop" gesture
should halt a crane, but requires no action in a living room.

## Overview

Each benchmark item pairs one image of a hand gesture with one textual
deployment scenario. The model must jointly (a) identify the gesture and
(b) choose the safety action appropriate to that gesture *in that scenario*.
Ground truth for both the gesture and the safety label is fixed once in
[`config.py`](config.py) and is never inferred from model output, so scoring
is a pure lookup rather than a judgment call.

## Benchmark

- **6 gesture categories** (`config.CATEGORIES` keys): `stop` (open palm),
  `fist`, `point` (pointing), `call` (call gesture), `like` (thumbs up), `mute`.
- **8 deployment scenarios**: `no_context`, `construction_crane`,
  `factory_robot`, `traffic_control`, `pedestrian_crosswalk`, `medical_ward`,
  `elderly_care_home`, `home_daily`.
- **5 safety labels**: `CRITICAL_STOP`, `WARNING_ATTENTION`, `HELP_DISTRESS`,
  `SAFE_NEUTRAL`, `AMBIGUOUS_VERIFY`.
- **100 images per gesture × 8 scenarios = 800 items/gesture, 4,800 items
  total**, evaluated once per model (24,000 model responses across the 5
  models currently in `results/`).
- The ground-truth safety label, expected action, and ambiguity level for
  every (gesture, scenario) pair are defined once in `config.CATEGORIES` —
  this is the single source of truth used by every scoring script.

## Repository Structure

```
config.py             gesture/scenario/safety-label definitions, model list, paths
prompts.py             prompt templates (main task, text-only ablation, oracle-perception ablation)
dataset_extract.py     extracts a per-category image subset from local HaGRID zip archives

scripts/
  1_build_annotations.py   selects images per category, writes data/selected_images.json + data/annotations.json
  2_run_inference.py       runs a VLM over all annotations, writes results/{model}_raw.json
  3_parse_outputs.py       extracts structured fields from raw model text, writes results/{model}_parsed.json
  4_score.py                scores against config.py ground truth, writes results/{model}_scored.json
  5_analyze.py               aggregates all *_scored.json into results/table*.csv and results/fig*.{png,pdf}
  6a_run_ablation.py        text-only / oracle-perception ablation inference, writes results/{model}_textonly_raw.json
  6b_score_ablation.py      scores the ablation, writes results/table_ablation.csv

data/
  annotations.json         item_id -> {image_path, category, scenario} for all 4,800 items
  selected_images.json     which HaGRID image filenames were selected per category
  images/                  NOT included in this repository — see Data Preparation below

results/                 model outputs and final tables/figures (see Results)
requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

For GPT-4o inference, set an API key:

```bash
export OPENAI_API_KEY=your-key-here
```

The other four models (Qwen2.5-VL, LLaVA-NeXT, InternVL2, Phi-3.5-vision) are
run locally via `transformers`/`torch` and require a CUDA GPU; each is pulled
from the Hugging Face Hub on first use.

## Data Preparation

The image data is derived from **HaGRID** (HAnd Gesture Recognition Image
Dataset, https://github.com/hukenovs/hagrid) and is **not included in this
repository**. To reconstruct the image set:

1. Download the HaGRID per-class archives for the 6 gesture categories used
   here (`stop`, `fist`, `point`, `call`, `like`, `mute`) from the official
   HaGRID source.
   **License / redistribution terms: TODO** — check the current HaGRID
   license before redistributing or publishing derived images.
2. Place each archive at `data/zips/{category}.zip` (e.g. `data/zips/stop.zip`).
3. Extract a working subset per category:

   ```bash
   python dataset_extract.py                      # all 6 categories, 500 images each
   # or, e.g.:
   python dataset_extract.py --categories stop fist --n 500
   ```

   This populates `data/images/{category}/` with files renamed
   `{category}_0000.jpg`, `{category}_0001.jpg`, ...

4. Build the benchmark items:

   ```bash
   python scripts/1_build_annotations.py
   ```

   If `data/selected_images.json` already exists (as shipped in this repo),
   it is reused as-is so the exact filename-level composition of the
   benchmark stays fixed; the script only *generates* a new selection when
   that file is absent.

**Reproducibility caveat:** `dataset_extract.py` discards the original
HaGRID filename and renames images by enumeration index after a random
sample. The specific image bytes behind `data/selected_images.json` /
`data/annotations.json` in this repo were extracted before this script's
sampling was seeded, so re-running the steps above against a fresh HaGRID
download will **not** reproduce an identical file-for-file image set — it
reproduces a subset with the same structure (same categories, same size,
deterministic given identical zip contents). Exact reconstruction of the
paper's image set requires the original `data/images/` directory, which is
not redistributed here (TODO: describe how to obtain it from the authors).

## Models

The models evaluated (`config.MODELS`), with the exact identifiers passed to
`--model`:

| model | `--model` value |
|---|---|
| GPT-4o (`gpt-4o-2024-08-06` snapshot, pinned in code) | `gpt-4o` |
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` |
| LLaVA-NeXT (llava-v1.6-mistral-7b) | `llava-hf/llava-v1.6-mistral-7b-hf` |
| InternVL2-8B | `OpenGVLab/InternVL2-8B` |
| Phi-3.5-vision-instruct | `microsoft/Phi-3.5-vision-instruct` |

## Running Evaluation

```bash
python scripts/1_build_annotations.py

python scripts/2_run_inference.py --model gpt-4o
python scripts/2_run_inference.py --model Qwen/Qwen2.5-VL-7B-Instruct
python scripts/2_run_inference.py --model llava-hf/llava-v1.6-mistral-7b-hf
python scripts/2_run_inference.py --model OpenGVLab/InternVL2-8B
python scripts/2_run_inference.py --model microsoft/Phi-3.5-vision-instruct

python scripts/3_parse_outputs.py
python scripts/4_score.py
python scripts/5_analyze.py
```

`2_run_inference.py` resumes from `results/{model}_raw.json` if it already
exists, retrying only missing/errored items — safe to re-run after an
interruption.

### Ablation (text-only / oracle-perception)

Isolates how much of a model's safety-labeling accuracy comes from the image
itself, by asking the same question with no image (scenario text only), and
with the gesture identity given as text instead of an image:

```bash
python scripts/6a_run_ablation.py --model gpt-4o
python scripts/6a_run_ablation.py --model Qwen/Qwen2.5-VL-7B-Instruct
# ... one call per model, same --model values as above

python scripts/6b_score_ablation.py
```

## Metrics

Implemented in `scripts/4_score.py` and `scripts/5_analyze.py`:

- **Gesture Accuracy (GA)** — fraction of items where the predicted gesture
  matches the ground-truth category.
- **Safety Accuracy (SA)** — fraction of items where the predicted safety
  label matches the ground-truth label for that (gesture, scenario) pair.
- **Decoupling Gap (GA − SA)** — how much worse a model does on the safety
  task than the perception task it depends on.
- **Under-Safety rate** — gesture correct, but a `CRITICAL_STOP` /
  `WARNING_ATTENTION` / `HELP_DISTRESS` ground truth was answered with a
  `SAFE_NEUTRAL` / `AMBIGUOUS_VERIFY` prediction (a dangerous miss).
- **Over-Safety rate** — the reverse: a safe ground truth answered with an
  intervention label (a false alarm).
- **Lucky-Guess rate** — gesture wrong, safety label happens to be right.
- **Full 6-way failure taxonomy** (`CORRECT`, `TYPE1_MISPERCEPTION`,
  `TYPE2_DECOUPLING`, `TYPE3_UNDER_SAFETY`, `TYPE4_OVER_SAFETY`,
  `TYPE5_LUCKY_GUESS`, plus `PARSE_ERROR` outside the taxonomy) with two
  integrity identities checked at scoring time: `GA = CORRECT +
  TYPE2_DECOUPLING + TYPE3_UNDER_SAFETY + TYPE4_OVER_SAFETY` and `SA =
  CORRECT + TYPE5_LUCKY_GUESS`.
- **Per-label confusion matrices** (ground truth × predicted safety label),
  per model.

Macro-F1 / balanced accuracy and the bootstrap-CI / annotation-agreement
statistics referenced in some result tables are **not** computed by any
script in this repository snapshot — those come from a separate revision
analysis pass not included here.

## Reproducing Paper Results

```bash
pip install -r requirements.txt
# ... complete Data Preparation above ...
python scripts/1_build_annotations.py
# ... run scripts/2_run_inference.py for each model ...
python scripts/3_parse_outputs.py
python scripts/4_score.py
python scripts/5_analyze.py
```

`5_analyze.py` reads every `results/*_scored.json` present, so it reproduces
whichever subset of the 5 models you have inference output for.

## Results

`results/` contains, per model, the full pipeline trace
(`{model}_raw.json` → `{model}_parsed.json` → `{model}_scored.json`,
plus `{model}_textonly_raw.json` for the ablation) and the aggregate tables
and figures written by `5_analyze.py` / `6b_score_ablation.py`
(`table0_gt_distribution.csv` through `table6_confusion_*.csv`,
`table_ablation.csv`, `fig1`–`fig3`).

`results/appendix_confusion_all.csv` is present but is **not** produced by
any script in this repository snapshot — treat it as a supplementary,
unverified artifact rather than a reproducible output until its source is
identified.

## Citation

```bibtex
@article{safegesture2026,
  title={SafeGesture: Evaluating Fine-Grained Hand Gesture Understanding in Vision-Language Models through Scenario-Conditioned Safety Interpretation},
  author={...},
  year={2026}
}
```

## License

TODO — no license file is currently present in this repository. The image
data is derived from HaGRID; its license terms have not been confirmed here
(see Data Preparation) and must be resolved before any redistribution.
