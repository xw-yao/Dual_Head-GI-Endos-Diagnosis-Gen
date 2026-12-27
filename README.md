# Dual-Head Endoscopy Report Generation under Structural Constraints

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Venue](https://img.shields.io/badge/IEEE%20HealthCom-2026-00629b)

Code for the paper **"Dual-Head Endoscopy Report Generation under Structural Constraints"** (IEEE HealthCom 2026).

Given the free-text findings of an endoscopy exam, one language model produces two outputs: a written **diagnosis and advice**, and a set of **structured clinical attributes** such as anatomical segment, lesion type and procedure. The training data cover upper GI endoscopy (EGD) and colonoscopy.

> **Research use only.** This is not a medical device. Outputs must be reviewed by a qualified clinician.

<p align="center">
  <img src="assets/training.png" width="560" alt="Dual-head training architecture">
</p>

**Contents:** [Method](#method) · [Results](#results) · [Installation](#installation) · [Data](#data) · [Usage](#usage) · [Repository structure](#repository-structure) · [Limitations](#limitations) · [Citation](#citation)

## Method

A shared [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) backbone feeds three components:

| Component | Input | Output | Used at |
|---|---|---|---|
| **Head-A** (text) | Token hidden states | Diagnosis and advice, by greedy decoding | Training and inference |
| **Head-B** (structured) | Mean-pooled hidden states | Schema-aligned clinical attributes | Training and inference |
| **EOS head** (consistency) | Hidden state of the EOS token | Which attribute types are present | Training only |

The EOS head encourages the text and structured outputs to agree. The training objective is

```math
\mathcal{L} = \alpha \mathcal{L}_{\text{text}} + \beta \mathcal{L}_{\text{struct}} + \gamma \mathcal{L}_{\text{EOS}}, \qquad \alpha=1.0, \quad \beta=0.5, \quad \gamma=0.3
```

The structured and EOS losses are computed on three attribute types: `segment`, `lesion_type` and `actions`.

<details>
<summary><b>Training diagram</b></summary>
<p align="center">
  <img src="assets/training.png" width="560" alt="Training diagram: text, structured and consistency losses are combined; the EOS classifier is used only in training">
</p>
</details>

## Results

Results reported in the paper, on a held-out test set of 946 reports:

| Model | TextScore | StructScore | ConsistScore | EndoScore |
|---|:---:|:---:|:---:|:---:|
| Baseline (text-only fine-tuning) | 0.7578 | 0.2892 | 0.1102 | 0.5525 |
| Dual-head, EOS loss off | **0.7604** | 0.4246 | 0.1134 | 0.5942 |
| **Full dual-head** | 0.7582 | **0.4658** | **0.1444** | **0.6097** |

The baseline's structured head is untrained, so its StructScore and ConsistScore are reference points only.

<details>
<summary><b>How the scores are defined</b></summary>

- **TextScore:** weighted average of BERTScore-F1 (0.5), character-level ROUGE-L (0.3) and ChrF (0.2)
- **StructScore:** 0.7 × macro-F1 + 0.3 × micro-F1 of Head-B
- **ConsistScore:** mean per-report F1 between the attributes extracted from the generated text and those predicted by Head-B
- **EndoScore:** 0.6 × TextScore + 0.3 × StructScore + 0.1 × ConsistScore

StructScore and ConsistScore cover `segment`, `lesion_type` and `actions`.
</details>

**Clinician evaluation.** One board-certified gastroenterologist, blinded to the source, compared generated and reference reports for 200 cases:

| Section | Generated preferred | Comparable | Reference preferred | Neither acceptable |
|---|:---:|:---:|:---:|:---:|
| Diagnosis | 18.5% | 67.0% | 13.5% | 1.0% |
| Recommendations | 16.5% | 77.0% | 4.5% | 1.5% |


## Installation

Requires **Python 3.10** and PyTorch 2.x. A CUDA GPU is recommended; the paper's experiments used a single NVIDIA RTX 6000 Ada.

```bash
git clone https://github.com/xw-yao/endoscopy-report-generator.git
cd endoscopy-report-generator

conda create -n endo python=3.10 -y
conda activate endo
```

Install the PyTorch build that matches your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
pip install -r requirements.txt
```

- Qwen3 needs `transformers` 4.51.0 or later.
- `deepspeed` is imported at start-up, so it must be installed even for single-GPU runs. Linux is recommended.
- The base model and the BERTScore encoder are downloaded from Hugging Face on first use.
- Keep `bert-score` and `sacrebleu` installed. Without them, the corresponding metrics are recorded as 0.

## Data

The clinical dataset contains 9,449 reports (4,910 EGD, 4,539 colonoscopy). It **cannot be released**, and trained weights are not included in this repository. To use the code, prepare your own de-identified CSV with these columns:

| Column | Content |
|---|---|
| `镜下所见` | Endoscopic findings (input) |
| `诊断/建议` | Reference text, formatted as `诊断：… 建议：…` |
| `exam_type_id` | `EGD` or `Colonoscopy` |
| `headB_labels` | Structured labels as a JSON string |

An invented example of `headB_labels`:

```json
{
  "segments": ["横结肠"],
  "lesions": [{"type": ["息肉"], "size_bucket": "<5mm"}],
  "actions": ["冷切"],
  "colonoscopy_quality": {"bbps_right": 3, "bbps_transverse": 3, "bbps_left": 3, "bbps_total": 9}
}
```

The accepted values are listed in [`src/field_dict.py`](src/field_dict.py). [`utils/headB_lables_extractor.py`](utils/headB_lables_extractor.py) is a rule-based example of deriving labels from findings. Before running it, set the input and output paths in the script; afterwards, rename its `headB_labels_v2_2` output column to `headB_labels`.

Split the data 80/10/10, stratified by exam type:

```bash
python utils/data_split.py --csv_path dataset/endo.csv --out_dir dataset --seed 42
```

This writes `endo.train.csv`, `endo.eval.csv` and `endo.test.csv`. In the commands below, pass the base name `dataset/endo.csv`; the split files are found automatically.

## Usage

Run all commands from the repository root.

### Train

Full dual-head model, with the paper's hyperparameters:

```bash
python run_endo.py --mode train \
  --base_model Qwen/Qwen3-1.7B-Base \
  --csv_path dataset/endo.csv \
  --exam_type both --unified_spec --use_instruct \
  --epochs 2 --batch_size 2 --accum_steps 8 \
  --lr 1e-5 --weight_decay 0.0 \
  --scheduler cosine --warmup_steps 50 --grad_clip 1.0 --bf16 \
  --max_input 512 --max_target 256 \
  --w_text 1.0 --w_struct 0.5 --w_eos 0.3 \
  --save --save_best --save_dir ckpts/dual_head \
  --wandb_mode disabled
```

The checkpoint with the best validation EndoScore is saved as `ckpts/dual_head/best.pt`. For the other two models in the paper, use a different `--save_dir` and change one setting:

| Model | Change |
|---|---|
| Dual-head, EOS loss off | `--w_eos 0` |
| Baseline (text only) | add `--baseline` |

### Evaluate

```bash
python run_endo.py --mode test \
  --base_model Qwen/Qwen3-1.7B-Base \
  --csv_path dataset/endo.csv \
  --exam_type both --unified_spec --use_instruct \
  --max_input 512 --max_target 256 \
  --resume ckpts/dual_head/best.pt \
  --test_output test_predictions.csv
```

Scores are printed to the log. The output CSV contains the input, generated text, reference text and structured labels for every case, so **treat it as patient data**.

### LoRA (optional)

To train a LoRA adapter instead of all the backbone's weights, add these options to the training command and use a separate `--save_dir`:

```bash
  --lora --r 8 --lora_alpha 16 --lora_dropout 0.05 \
  --save_dir ckpts/dual_head_lora
```

LoRA is applied to the shared backbone, whose original weights stay frozen. Head-B and the EOS head are small, newly initialized layers, so they are trained normally. Each checkpoint folder contains the LoRA adapter and a separate `heads.pt` file with the weights of these two heads. To evaluate, add `--lora` to the evaluation command and pass the checkpoint folder:

```bash
  --lora --resume ckpts/dual_head_lora/best_lora
```

The paper's results use full fine-tuning; no LoRA results are reported. Continuing training from a LoRA checkpoint is not currently supported.

### Common options

| Option | Purpose |
|---|---|
| `--overfit_small N` | Use only the first N training examples, for a quick check |
| `--num_eval_batches N` | Limit evaluation to N batches (`0` = all) |
| `--score_thresh` | Decision threshold for structured predictions (default 0.5) |
| `--wandb_mode` | `online`, `offline` or `disabled` |

Run `python run_endo.py --help` for the full list.

## Repository structure

```text
├── run_endo.py          # Training, evaluation and prediction export
├── src/
│   ├── model.py         # Shared backbone, Head-B and EOS head
│   ├── losses.py        # Text, structured and EOS losses
│   ├── metrics.py       # TextScore, StructScore, ConsistScore, EndoScore
│   ├── datamod.py       # Dataset, prompts and label packing
│   ├── field_dict.py    # Clinical vocabulary and aliases
│   └── schema.py        # Structured output layout
├── utils/               # Data splitting, label extraction and helpers
├── bash_scripts/        # Example data-split script
├── config/              # Example DeepSpeed configuration
└── assets/              # Figures
```

## Limitations

- The data come from a single institution.
- Structured labels were derived automatically. A check of 100 reports gave a mean agreement of 0.959 with the source findings.
- Results are from single runs without confidence intervals, against one fine-tuning baseline.
- The clinician evaluation used a single reviewer.

## Citation

The paper was presented at [IEEE HealthCom 2026](https://healthcom2026.ieee-healthcom.org/) (New York, October 19–21, 2026) and is not yet available on IEEE Xplore. The link, DOI and page numbers will be added once it is published. Until then, please cite:

```bibtex
@inproceedings{yao2026dualhead,
  title     = {Dual-Head Endoscopy Report Generation under Structural Constraints},
  author    = {Yao, Xiaowei and Chen, Qilei and Cao, Yu and Liu, Benyuan and Liu, Feng and Li, Jun and Feng, Jiao},
  booktitle = {2026 IEEE International Conference on E-health Networking, Application \& Services (HealthCom)},
  address   = {New York, NY, USA},
  month     = oct,
  year      = {2026},
  note      = {To appear in IEEE Xplore}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE).
