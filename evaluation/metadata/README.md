# Public Evaluation Datasets & Metadata Guide

This directory documents the publicly available speech datasets used by `evaluation/scripts/dataset_loader.py` to evaluate our voice-attribute inference models offline.

> **Privacy & Git Rules:**
> - `evaluation/public_dataset/` and `evaluation/reports/` are **gitignored** so downloaded audio clips and evaluation reports are never committed.
> - Do **not** place personal voice recordings in `evaluation/` or commit audio binaries.
> - Scripts never download large datasets automatically; download and extract datasets locally using the instructions below.

---

## 1. Primary Evaluation Dataset: Mozilla Common Voice (Language Identification)

- **Official Page & Downloads:** https://commonvoice.mozilla.org/en/datasets (and Mozilla Data Collective / https://github.com/common-voice/cv-dataset)
- **Dataset Versions:** Scripted Speech (SCS) releases up to **v28.0** (296 languages; older v4–v20+ corpora share the same TSV layout with minor column additions such as `accents`, `sentence_id`, and `sentence_domain`).
- **License:** **CC0 1.0 Universal (Public Domain)** — free for commercial and non-commercial evaluation without attribution restrictions (pipeline tooling is MPL-2.0).
- **Available Labels:**
  - `locale`: BCP-47 language tag (`en`, `es`, `hi`, `zh-CN`, `pt-BR`, etc.), mapped by `map_common_voice_locale()` to canonical VoxLingua107 ISO-639 codes (`en`, `es`, `hi`, `zh`, `pt`, `iw` -> `he`, `jw` -> `jv`).
  - `client_id`: Hashed speaker identifier used by official splits (`train.tsv`, `dev.tsv`, `test.tsv`) and `create_speaker_independent_split()` to ensure **zero speaker overlap**.
  - `gender` & `age`: Optional volunteer self-reported labels (available on subsets of `validated.tsv` / `test.tsv` under CC0, useful when evaluating gender without VoxCeleb's commercial restrictions).
- **Expected Extraction Location:**
  `evaluation/public_dataset/common_voice/`
  ```text
  evaluation/public_dataset/common_voice/
  └── <locale_or_cv_corpus>/
      ├── clips/
      │   └── common_voice_<locale>_<id>.mp3
      ├── test.tsv       # Default evaluation split (speaker-disjoint)
      ├── dev.tsv
      └── validated.tsv
  ```
- **Preparation Commands:**
  ```bash
  mkdir -p evaluation/public_dataset/common_voice
  # Extract one or more downloaded Common Voice language archives:
  tar -xzf cv-corpus-20.0-2024-12-06-en.tar.gz -C evaluation/public_dataset/common_voice
  ```
- **Custom Path Configuration:**
  Override the default path via environment variable:
  ```bash
  export EVAL_COMMON_VOICE_DIR=/path/to/extracted/common_voice
  ```

---

## 2. Secondary Evaluation Dataset: VoxCeleb (Gender Classification — Restricted)

- **Official Page:** https://www.robots.ox.ac.uk/~vgg/data/voxceleb/
- **Dataset Versions:**
  - **VoxCeleb1** (`vox1_dev_wav` / `vox1_test_wav`, 16 kHz `.wav`, 1,251 speakers, `vox1_meta.csv`)
  - **VoxCeleb2** (`vox2_dev_aac` / `vox2_test_aac`, `.m4a` AAC, 6,112 speakers, `vox2_meta.csv`)

### Licensing, Access & Suitability Limitations (Read Before Using)

1. **Non-Commercial Research License Only:** VoxCeleb is distributed by Oxford VGG strictly for **non-commercial academic research**. Original audio/video clips remain under YouTube creators' copyright and cannot be redistributed or used commercially.
2. **Manual Registration Required:** Downloads require submitting Oxford VGG's registration form with an academic/institutional email; automated downloads are unsupported.
3. **Training-Set Leakage Warning (`JaesungHuh/voice-gender-classifier`):** Our pretrained ECAPA gender classifier was **pretrained on VoxCeleb and fine-tuned on VoxCeleb2 `dev`**. Evaluating on VoxCeleb2 `dev` would measure training-set memorization rather than generalization. Therefore, `load_voxceleb()` defaults strictly to `allowed_sets=("test",)` (speaker-disjoint test split).
4. **Label & Demographic Limitations:**
   - Contains **no spoken-language labels** (`Nationality` is not spoken language).
   - `Gender` metadata provides only binary `m` / `f` labels derived from celebrity identities and reflects YouTube celebrity interview demographics (English-skewed, adult speakers).
   - For commercial-safe or unencumbered local sanity checks, prefer CC0 **Common Voice** subsets containing voluntary `gender` labels instead of VoxCeleb.

- **Expected Extraction Location (for authorized non-commercial research use):**
  `evaluation/public_dataset/voxceleb/`
  ```text
  evaluation/public_dataset/voxceleb/
  ├── vox1_meta.csv          # or vox2_meta.csv
  └── wav/                   # or aac/ (or test/wav/, test/aac/)
      └── <speaker_id>/
          └── <youtube_video_id>/
              └── <segment>.wav
  ```
- **Expected Metadata Columns:**
  - `vox1_meta.csv`: `VoxCeleb1 ID`, `VGGFace1 ID`, `Gender` (`m`/`f`), `Nationality`, `Set` (`dev`/`test`)
  - `vox2_meta.csv`: `VoxCeleb2 ID`, `VGGFace2 ID`, `Gender` (`m`/`f`), `Set` (`dev`/`test`)
- **Custom Path Configuration:**
  ```bash
  export EVAL_VOXCELEB_DIR=/path/to/extracted/voxceleb
  ```

---

## 3. Running the Evaluation Harness

Once one or both datasets have been extracted locally (datasets are never downloaded automatically):

```bash
# Run the full suite across all locally available datasets (recommended):
.venv/bin/python evaluation/scripts/run_evaluation.py

# Or evaluate a single dataset and task explicitly:
.venv/bin/python evaluation/scripts/run_evaluation.py \
  --dataset common_voice \
  --task language \
  --split test

# Optional: limit sample count for a quick smoke run:
.venv/bin/python evaluation/scripts/run_evaluation.py --max-samples 100
```

**Generated Reports (stored under `evaluation/reports/`, gitignored):**
- `evaluation/reports/common_voice_language_<split>.json`
- `evaluation/reports/common_voice_gender_<split>.json` (when gender labels are present)
- `evaluation/reports/voxceleb_gender_<split>.json` (when VoxCeleb test split is present)
- `evaluation/reports/evaluation_summary_<split>.json` (side-by-side comparison without combining datasets)

Each report includes dataset & model provenance, sample/speaker counts, class distribution, accuracy, precision/recall/macro F1, per-class metrics, confusion matrix, unknown rate, coverage, selective accuracy, calibration metrics (ECE, Brier score, reliability bins, confidence distribution, accuracy by confidence band), latency percentiles (`mean`, `p50`, `p95`, `max`), and invalid/skipped sample counts.

