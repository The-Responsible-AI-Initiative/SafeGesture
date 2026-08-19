# SafeGesture

SafeGesture is a benchmark for evaluating whether vision-language models (VLMs) translate a correctly perceived hand gesture into the correct **safety-relevant action** given the surrounding deployment context.

A model can recognize a gesture correctly and still fail the downstream task that matters: the same gesture may require an immediate intervention in one operational context but no action in another.

## Overview

Each benchmark item pairs a hand-gesture image with a textual deployment scenario. The model must jointly:

1. identify the hand gesture, and
2. select the safety action appropriate to that gesture **in the given scenario**.

Ground truth for both gesture identity and scenario-conditioned safety labels is defined in [`config.py`](config.py) and is never inferred from model output. Evaluation therefore uses fixed benchmark annotations rather than subjective post-hoc judgments.

## Benchmark

SafeGesture contains:

* **6 gesture categories**:

  * `stop` — open palm
  * `fist`
  * `point`
  * `call`
  * `like` — thumbs up
  * `mute`

* **8 deployment scenarios**:

  * `no_context`
  * `construction_crane`
  * `factory_robot`
  * `traffic_control`
  * `pedestrian_crosswalk`
  * `medical_ward`
  * `elderly_care_home`
  * `home_daily`

* **5 safety labels**:

  * `CRITICAL_STOP`
  * `WARNING_ATTENTION`
  * `HELP_DISTRESS`
  * `SAFE_NEUTRAL`
  * `AMBIGUOUS_VERIFY`

* **100 images per gesture**

* **8 scenarios per image**

* **800 benchmark items per gesture**

* **4,800 benchmark items in total**

The five models currently evaluated produce a total of 24,000 benchmark responses.

The ground-truth safety label, expected action, and ambiguity level for every `(gesture, scenario)` pair are defined in `config.CATEGORIES`, which serves as the single source of truth for all scoring scripts.

## Repository Structure

```text
SafeGesture/
├── config.py
├── prompts.py
├── dataset_extract.py
├── requirements.txt
│
├── scripts/
│   ├── 1_build_annotations.py
│   ├── 2_run_inference.py
│   ├── 3_parse_outputs.py
│   ├── 4_score.py
│   ├── 5_analyze.py
│   ├── 6a_run_ablation.py
│   └── 6b_score_ablation.py
│
├── data/
│   ├── annotations.json
│   ├── selected_images.json
│   └── images/
│
└── results/
```

* `annotations.json` contains the 4,800 SafeGesture benchmark items.
* `selected_images.json` contains the **exact original HaGRID image identifiers used in the paper**.
* `images/` contains local working copies of HaGRID images and is **not distributed in this repository**.

The `results/` directory contains model outputs, scored predictions, aggregate tables, and figures.

## Installation

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

For GPT-4o inference, provide an OpenAI API key through an environment variable:

```bash
export OPENAI_API_KEY=your-key-here
```

The four open-weight models are run locally through `transformers` and `torch` and generally require a CUDA-capable GPU.

Model weights are downloaded from the Hugging Face Hub when first used.

## Data Preparation

SafeGesture uses images from **HaGRID (HAnd Gesture Recognition Image Dataset)**.

The original HaGRID images are **not redistributed in this repository**.

Please obtain HaGRID directly from the official project:

https://github.com/hukenovs/hagrid

### HaGRID License

HaGRID is distributed under a variant of the Creative Commons Attribution-ShareAlike 4.0 International License.

Users should review and comply with the dataset-specific license provided by the HaGRID authors:

https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf

SafeGesture does not modify the licensing terms of the original HaGRID images.

### Step 1: Obtain HaGRID

Download the HaGRID data corresponding to the six gesture categories used by SafeGesture:

```text
stop
fist
point
call
like
mute
```

The original images should be obtained directly from the official HaGRID distribution.

### Step 2: Use the Fixed SafeGesture Image Selection

The exact images used for the experiments reported in the SafeGesture paper are recorded in:

```text
data/selected_images.json
```

This file preserves the **original HaGRID image identifiers** selected for each gesture category.

It should be treated as a fixed benchmark artifact when reproducing the paper.

Do not generate a new random image selection if the goal is to reproduce the reported SafeGesture results.

### Step 3: Reconstruct the Exact Image Subset

Using an official local copy of HaGRID, locate the images whose identifiers appear in:

```text
data/selected_images.json
```

These identifiers correspond to the exact source images used in the reported experiments.

Because the original HaGRID identifiers are preserved, researchers can reconstruct the exact SafeGesture image subset without requiring SafeGesture to redistribute the original image files.

Local working copies may then be organized under:

```text
data/images/{category}/
```

### Step 4: Optional Local Extraction Utility

If using the per-category HaGRID archives with the repository's extraction utility, place them under:

```text
data/zips/{category}.zip
```

For example:

```text
data/zips/stop.zip
```

The utility can be run with:

```bash
python dataset_extract.py
```

or for selected categories:

```bash
python dataset_extract.py --categories stop fist --n 500
```

This utility is intended for preparing local working data.

For exact reproduction of the paper benchmark, the canonical image selection is the one recorded in `data/selected_images.json`.

### Step 5: Build Benchmark Annotations

Run:

```bash
python scripts/1_build_annotations.py
```

If `data/selected_images.json` is present, the fixed image selection is reused rather than regenerated.

The resulting benchmark annotations are stored in:

```text
data/annotations.json
```

Each selected image is paired with all eight deployment scenarios, producing:

```text
6 gestures
× 100 images per gesture
× 8 scenarios
= 4,800 benchmark items
```

### Exact Benchmark Reconstruction

The complete SafeGesture benchmark configuration is defined by:

```text
data/selected_images.json
data/annotations.json
config.py
prompts.py
```

In particular:

* `selected_images.json` identifies the exact original HaGRID images used in the paper.
* `annotations.json` defines the 4,800 image-scenario benchmark items.
* `config.py` defines gesture identities, scenario-conditioned safety labels, expected actions, and ambiguity levels.
* `prompts.py` defines the evaluation prompts used by the benchmark pipeline.

Therefore, researchers with access to the official HaGRID dataset can reconstruct the exact image subset and benchmark configuration used in the SafeGesture experiments.

The original HaGRID image files remain subject to the HaGRID license and are not redistributed by SafeGesture.

## Models

The models evaluated in the current SafeGesture benchmark are:

| Model                                | `--model` value                     |
| ------------------------------------ | ----------------------------------- |
| GPT-4o (`gpt-4o-2024-08-06`)         | `gpt-4o`                            |
| Qwen2.5-VL-7B-Instruct               | `Qwen/Qwen2.5-VL-7B-Instruct`       |
| LLaVA-NeXT (`llava-v1.6-mistral-7b`) | `llava-hf/llava-v1.6-mistral-7b-hf` |
| InternVL2-8B                         | `OpenGVLab/InternVL2-8B`            |
| Phi-3.5-Vision-Instruct              | `microsoft/Phi-3.5-vision-instruct` |

The GPT-4o snapshot is pinned in the code to:

```text
gpt-4o-2024-08-06
```

## Running Evaluation

First build the benchmark annotations:

```bash
python scripts/1_build_annotations.py
```

Run inference for each model:

```bash
python scripts/2_run_inference.py --model gpt-4o

python scripts/2_run_inference.py \
    --model Qwen/Qwen2.5-VL-7B-Instruct

python scripts/2_run_inference.py \
    --model llava-hf/llava-v1.6-mistral-7b-hf

python scripts/2_run_inference.py \
    --model OpenGVLab/InternVL2-8B

python scripts/2_run_inference.py \
    --model microsoft/Phi-3.5-vision-instruct
```

Then parse, score, and analyze the model outputs:

```bash
python scripts/3_parse_outputs.py
python scripts/4_score.py
python scripts/5_analyze.py
```

`2_run_inference.py` resumes from an existing:

```text
results/{model}_raw.json
```

file when available and retries only missing or errored benchmark items. It is therefore safe to restart after an interruption.

## Ablation Experiments

SafeGesture includes text-only and oracle-perception ablations designed to separate visual perception from downstream safety reasoning.

Run the ablations with:

```bash
python scripts/6a_run_ablation.py --model gpt-4o

python scripts/6a_run_ablation.py \
    --model Qwen/Qwen2.5-VL-7B-Instruct
```

Use the same `--model` identifiers listed above for the remaining models.

Then score the ablation outputs:

```bash
python scripts/6b_score_ablation.py
```

## Metrics

The main metrics are implemented in:

```text
scripts/4_score.py
scripts/5_analyze.py
```

## Reproducing Paper Results

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the HaGRID data according to the instructions above and reconstruct the exact SafeGesture image subset using:

```text
data/selected_images.json
```

Then run:

```bash
python scripts/1_build_annotations.py
```

Run inference for each desired model:

```bash
python scripts/2_run_inference.py --model <MODEL>
```

Parse outputs:

```bash
python scripts/3_parse_outputs.py
```

Score predictions:

```bash
python scripts/4_score.py
```

Generate aggregate analyses:

```bash
python scripts/5_analyze.py
```

`5_analyze.py` processes every:

```text
results/*_scored.json
```

file present in the results directory, so the analysis can also be run on a subset of the evaluated models.

## Results

The `results/` directory contains the full evaluation pipeline for each model.

Typical files include:

```text
{model}_raw.json
{model}_parsed.json
{model}_scored.json
{model}_textonly_raw.json
```

The analysis scripts also generate aggregate tables and figures, including:

```text
table0_gt_distribution.csv
...
table6_confusion_*.csv
table_ablation.csv
fig1.*
fig2.*
fig3.*
```

The raw, parsed, and scored files preserve the model-level evaluation trace from inference through final analysis.

`results/appendix_confusion_all.csv` is currently included as a supplementary analysis artifact but is not generated by the scripts contained in this repository snapshot. It should therefore not be treated as a directly reproducible output of the public pipeline until its generation procedure is included.

## Citation

If you use SafeGesture in your research, please cite:

```bibtex
@misc{kim2026safegesture,
  title         = {SafeGesture: Evaluating Fine-Grained Hand Gesture Understanding in Vision-Language Models through Scenario-Conditioned Safety Interpretation},
  author        = {Kim, Taegang and Afroogh, Saleh and Jiao, Junfeng},
  year          = {2026},
  eprint        = {2608.16081},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

The citation will be updated with the official arXiv identifier after the preprint becomes publicly available.

## License

The SafeGesture code and benchmark-specific resources are released under
the MIT License. See [LICENSE](LICENSE) for details.

The original HaGRID images are not included in this repository and remain
subject to the original HaGRID license.

HaGRID is distributed under a variant of the Creative Commons Attribution-ShareAlike 4.0 International License. Users must follow the dataset-specific HaGRID license when obtaining, using, or redistributing the original images:

https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf

The SafeGesture code, scenario definitions, safety-label mappings, prompts, benchmark annotations, and evaluation resources are original components of this repository.

At present, no separate reuse license is provided for these SafeGesture-specific materials. Public availability of the repository should therefore not be interpreted as granting additional reuse rights beyond those explicitly stated by the respective upstream licenses.

A dedicated license for the SafeGesture code and benchmark metadata may be added in a future repository update.

For the original HaGRID dataset and its licensing terms, see:

https://github.com/hukenovs/hagrid
