# Dual-Head Deep Learning and Knowledge Distillation for Oral Lesion Classification and Triage

Official code repository for the revised oral lesion classification and clinical triage study submitted to *Informatics in Medicine Unlocked* (Elsevier).

All revised training, distillation, calibration, ablation, explainability, and statistical evaluation scripts live in [`revision_2026/`](revision_2026/).

## Key Highlights (Pre-Augmentation Source-Isolated Split)

- **Dataset Protocol:** 470 unique source images identified via exact SHA-256 and dihedral perceptual hashing, split 60/20/20 strictly before clinical augmentation (282 Training / 94 Validation / 94 Testing sources; 4,115 DS2 images + 323 DS1 images; zero cross-split source or hash overlap).
- **Clinical Taxonomy:** Binary screening head (**Non-Malignant** vs. **Malignant**) paired with a 6-class diagnosis head (**CaS**, **CoS**, **Gum**, **Oral Cancer** [merged MC+OC], **OLP**, **OT**).
- **Tier 1 Teacher Ensemble (5-Fold CV & Held-Out Test):**
  - `Large Dual Ensemble` (`5x EVA-02-Large + 5x DINOv2-Large + Residual AttentionHubV2`, 305.3M avg/model, 3,053.06M total): **92.16% Binary (AUC 0.9700)** and **85.21% 6-Class (Macro-F1 0.8501)** in 5-fold CV (N=3,292).
  - `EVA-02-Large + HubV2` (5-fold, 305.32M/model, 1,526.62M total): **82.71% Binary N=856 (AUC 0.8753)**, **83.23% Binary N=823 (AUC 0.8779)**, and **79.10% 6-Class** (**80.20%** on unaugmented original test photos, N=101), outperforming all 11 pretrained baselines.
- **Confidence-Gated Clinical Triage (CV-Frozen Thresholds on Held-Out Test):**
  - At 75% target coverage: **93.46% Binary (97.88% Specificity, 10 FPs)** and **90.79% 6-Class (F1 0.9082)**.
  - At 70% target coverage: **93.83% Binary (98.70% Specificity, 6 FPs, 92.8% FP reduction)** and **94.23% 6-Class (F1 0.9431)**.
- **Tier 2 Edge Distilled Student (`ConvNeXt-Atto + Residual AttentionHubV2`, 3.62M params, 13.9 MB, 0.55 GMACs, 2,311 img/s):**
  - Distilled from 10-model `Base Dual` OOF soft targets (870.75M total, 240x compression) in `run_v10_tiny_kd_students.py`: **74.24% 6-Class**, **79.22% DS2 Binary**, **78.74% Combined N=856 (AUC 0.8462)**, surpassing 10 of 11 larger baselines at 7.8x fewer parameters than Swin-T.
  - Separate 5/5-seed distillation from the 20-model Large 4-Family teacher (`pawsey_part1_large_5fold_and_kd.py`): **79.39 +/- 1.90% DS2 Binary (AUC 0.8501)** and **72.34 +/- 1.76% 6-Class** (best seed 2024: 82.50% / 75.21%).
- **Complete 3-Way Multi-Task Control (`run_multitask_3way_controls.py`):**
  - 10-model Foundation (`870.75M` total): `Dual-Head` improves Binary accuracy by **+3.52 pp** over `Binary-Only` (**82.62% vs. 79.10%**, 95% CI `[+1.46%, +5.71%]`, exact McNemar `p = 0.0017`) while matching `Subtype-Only` with zero degradation (**78.61% vs. 78.61%**, `p = 1.0`, and **+1.98 pp** on unaugmented originals: `80.20% vs. 78.22%`).

## Repository Layout (`revision_2026/`)

```text
revision_2026/
  code/               # 48 verified Python scripts (core architecture, baselines, 5-fold CV, KD, XAI, 3-way controls, Pawsey GH200 scripts)
  dataset_metadata/   # Pre-augmentation split manifest.csv, source_sha256.json, verification.json
  tables/             # 8 N/A-free CSV tables, All_Final_Tables_Oral_Paper.xlsx, and 7 raw JSON proof logs
  figures/            # 13 publication-ready 300-DPI figures
```

## Key Scripts

| Script | Purpose |
|---|---|
| `revision_2026/code/build_clinical_grade_augmented_dataset.py` | Pre-augmentation source-isolated 60/20/20 split and clinical augmentation |
| `revision_2026/code/run_all_baselines_6class_pretrained.py` | Unified pretrained 6-class benchmark across all 11 comparison baselines |
| `revision_2026/code/run_v7_kfold_base_hub.py` | 10-model Base Dual 5-fold CV (`EVA-02-Base + DINOv2-Base + HubV2`) |
| `revision_2026/code/pawsey_part1_large_5fold_and_kd.py` | 4 Large 5-fold families (`EVA-02-L`, `DINOv2-L`, `ConvNeXt-L`, `SigLIP-SO400M`), triage, and 5-seed KD |
| `revision_2026/code/pawsey_part2_5seed_6class_ablations.py` | Uniform 5/5-seed pretrained 6-class attention (7) and backbone (5) controls |
| `revision_2026/code/run_v10_tiny_kd_students.py` | 3.62M `ConvNeXt-Atto + HubV2` knowledge distillation from Base Dual OOF teacher |
| `revision_2026/code/run_v11_binary_specialist_and_calibration.py` | Binary-only specialist control, probability calibration, and triage curves |
| `revision_2026/code/run_multitask_3way_controls.py` | Complete 3-way multi-task control (Binary-Only, Subtype-Only, Dual-Head) |
| `revision_2026/code/run_xai_6class_winners.py` | Quantitative Grad-CAM++ insertion/deletion faithfulness and corruption robustness |
| `revision_2026/code/benchmark_efficiency.py` | Isolated RTX 4060 Ti FP32 parameter, GMACs, latency, throughput, and VRAM benchmark |
