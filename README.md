# Can He Master It All?

**One model, every scan.** An AI-powered virtual radiology department that answers multiple-choice questions about eight medical imaging modalities: CT, MRI, X-ray, retinal photographs, skin images, microscopy, OCT and ultrasound. It isn't told which type of image it's looking at. The whole system runs on a single **Qwen3-VL-4B** vision-language model, with intelligent modality routing in front of it.

Built for **Takneek '26, PS Zenith**, IIT Kanpur.

> *"In Greek mythology, Argus Panoptes was a giant with a hundred eyes… Every hospital could use one."* (from the problem statement)

---

## Context & attribution

- **Team project.** This is a fork of [`archi3103/Can-he-master-it-all`](https://github.com/archi3103/Can-he-master-it-all), the team's working repository. All commits were made from Archi's account.
- **Problem statement:** `Can He Master It All.pdf` is the official Takneek '26 PS Zenith brief from the organisers.
- **Models and datasets:** these are third-party, notably Qwen3-VL (Alibaba Qwen team), OmniMedVQA, MosMedData, the Medical Segmentation Decathlon (brain tumour MRI) and BUSI. See [`datasets.md`](datasets.md) for the full list and how each is used.

---

## The challenge

A hospital can't keep a specialist on call for every imaging modality. The task was to build one system that:

- takes **any** medical image (2D image, DICOM series or NIfTI volume) plus a question with 2–4 options;
- answers with a single letter, **A / B / C / D**;
- is scored on **accuracy minus a latency penalty** (`Score = Accuracy − k × avg inference time`), so it has to be both right and fast;
- fits a **10 GB submission limit** and runs on a single 48 GB GPU, with all models pre-loaded and no training at evaluation time.

---

## How it works

```text
image / DICOM / NIfTI + question + choices
        │
 Stage -1  Volumetric ingest ─ NIfTI & DICOM loading, HU rescale, content-scored slice selection
 Stage 0   Normalisation ───── alpha stripping, 16-bit → 8-bit RGB
 Stage 1   Modality router ─── heuristic (OpenCV/NumPy): radiology / macroscopic / microscopy / ultrasound,
                               then a subtype (CT, MRI, X-ray, fundus, dermoscopy, OCT, …)
 Stage 2   Preprocessing ───── per-modality: windowing + CLAHE, colour norm, stain norm, ROI crop, letterboxing
 Stage 3   Intent router ───── diagnostic / spatial / severity / modality-ID / differential
 Stage 4   Prompt builder ──── system prompt chosen by modality × intent
 Stage 5   Qwen3-VL-4B ─────── native fp16, optional "medvqa" LoRA adapter
 Stage 6   Constrained decode ─ logits masked to {A, B, C, D}: a single forward pass, no generation loop
        │
 predictions.csv  (query_id, answer, inference_time)
```

**Key design decisions:**
- **One shared backbone, not an ensemble.** Routing selects the *prompt and preprocessing*, not a different model, which keeps latency low.
- **Logit-masked decoding.** The answer is read from a single forward pass, which is the biggest latency win.
- **Qwen3-VL-4B over 8B.** The 8B weights alone exceed the 10 GB submission limit. The project moved off AWQ-quantised Qwen2-VL because of a fragile dependency chain.
- **Real volumetric support.** DICOM/NIfTI volumes are reduced to their most informative slices, scored by variance and edge density, instead of being guessed blindly.
- **Fail-safe everywhere.** An unreadable image or a model error falls back to a default answer, so a row is never skipped and the run never crashes.

The full design rationale is in [`medical_vqa_architecture.md`](medical_vqa_architecture.md), and a deeper technical review with an experimentation roadmap is in [`MedVQA_Pipeline_Technical_Audit.md`](MedVQA_Pipeline_Technical_Audit.md).

---

## Fine-tuning & evaluation tooling

- **LoRA / QLoRA fine-tuning:** [`src/train_lora.py`](src/train_lora.py) plus [`kaggle_finetune_lora.ipynb`](kaggle_finetune_lora.ipynb), sized for a free Kaggle GPU. [`src/prepare_external_dataset.py`](src/prepare_external_dataset.py) converts external volumetric/2D datasets into the same question format.
- **Benchmarking:** [`src/evaluate_omnimed.py`](src/evaluate_omnimed.py) and [`src/prefix_score.py`](src/prefix_score.py) score the pipeline on a held-out, open-access OmniMedVQA slice using OmniMedVQA's own Prefix-Score metric, so the numbers are comparable to its published leaderboard.
- **Dataset plan:** [`datasets.md`](datasets.md) maps each of the 8 modalities to separate evaluation and fine-tuning sets, with no image overlap.

---

## Repository structure

```text
.
├── eval.py                          # competition entry point: python eval.py input_dir <path>
├── run_predictions.py               # generic harness / CSV writer
├── kaggle_finetune_lora.ipynb       # LoRA fine-tuning run on Kaggle
├── requirements.txt
├── src/
│   ├── config.py                    # model ID, paths, quantisation, routing constants
│   ├── model_loader.py              # global Qwen3-VL load + optional LoRA + warm-up
│   ├── volume_loader.py             # Stage -1: NIfTI / DICOM ingest, slice selection
│   ├── preprocessing.py             # Stages 0 & 2: normalisation + per-modality preprocessing
│   ├── router_modality.py           # Stage 1: hierarchical modality router
│   ├── router_intent.py             # Stage 3: question-intent classifier
│   ├── prompt_builder.py            # Stage 4: modality × intent prompts
│   ├── decode.py                    # Stage 6: A/B/C/D logit-masked decoding
│   ├── predict.py                   # predict(image, query, choices) → letter
│   ├── prefix_score.py              # OmniMedVQA Prefix-Score scoring
│   ├── evaluate_omnimed.py          # held-out OmniMedVQA evaluation
│   ├── prepare_external_dataset.py  # external dataset → MCQ conversion
│   └── train_lora.py                # LoRA / QLoRA fine-tuning
├── medical_vqa_architecture.md      # full architecture & design document
├── MedVQA_Pipeline_Technical_Audit.md
├── datasets.md                      # evaluation / fine-tuning dataset plan
└── Can He Master It All.pdf         # problem statement (organisers)
```

---

## Getting started

```bash
pip install -r requirements.txt

# Competition-style run: writes predictions.csv
python eval.py input_dir /path/to/queries      # expects dev_metadata.csv + images/

# Fine-tune a LoRA adapter (example)
python src/train_lora.py --data-root /path/to/OmniMedVQA --dataset-names ACRIMA
```

The first run downloads `Qwen3-VL-4B-Instruct` from Hugging Face. A LoRA adapter is used only if one exists at the path set in `src/config.py`; otherwise the base model runs unchanged.

---

## Limitations & next steps

- The modality router is heuristic. A small learned router was designed but not implemented.
- The routed subtype isn't yet passed into the prompt; prompts use the coarse modality group only.
- Only one general-purpose LoRA adapter is used. Hot-swapping modality-specific adapters is supported by the code but not exercised.
- No accuracy figures are reported in this repository yet.

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA/QLoRA) · Qwen3-VL · OpenCV · scikit-image · nibabel · pydicom · sentence-transformers
