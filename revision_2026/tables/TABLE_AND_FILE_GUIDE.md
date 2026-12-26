# 03_Tables_and_Excel: File Justification Guide (2026-12-24 Final)

All obsolete scratch files removed. Every ensemble parameter count lists BOTH per-model and total deployed ensemble parameters, multi-task stats use the single canonical softmax value (+3.52 pp, 82.62% vs. 79.10%, p=0.0017), and the complete 3-way Multi-Task Control (Binary-Only, Subtype-Only, Dual-Head) is included in Table 8.

## 1. Master Excel Workbook (1 file)
- `All_Final_Tables_Oral_Paper.xlsx`: Clean 8-sheet workbook combining Tables 1–8.

## 2. Publication CSV Tables (8 files)
1. `Table1_Master_6Class_Comparison.csv`: 100%-coverage Held-Out Test comparison (11 pretrained baselines vs. proposed tiers; separate `Bin_N856` & `Bin_N823` columns; exact per-model + total deployed params).
2. `Table2_Confidence_Gated_Triage.csv`: Selective triage (`100%`, `80%`, `75%`, `70%` target coverage; false positives cut 92.8% from 83 to 6).
3. `Table3_Uniform_5Seed_6Class_Ablations.csv`: All 12 Pawsey GH200 pretrained 6-class attention (7) and backbone (5) controls at uniform `5/5` seeds each.
4. `Table4_Cross_Backbone_5Fold_CV.csv`: Uniform `5/5`-fold CV & Test across 6 vision backbones + Large Dual & Base Dual ensembles (with exact total deployed params).
5. `Table5_Paired_Statistical_Tests.csv`: Exact paired McNemar & 10,000-resample bootstrap 95% CIs on `N=823`, including Dual-Head vs. Binary-Only (`+3.52 pp`, `p=0.0017`) and Dual-Head vs. Subtype-Only (`Δ=0.00 pp`, `p=1.0`).
6. `Table6_GPU_Efficiency_Benchmark.csv`: Isolated RTX 4060 Ti FP32 latency, GMACs, throughput, and VRAM (11 baselines + `3.62M` KD Student + `87.1M` `EVA-02+HubV2`).
7. `Table7_XAI_Faithfulness_and_Corruption.csv`: Quantitative Grad-CAM++ Insertion/Deletion AUC vs. Random + controlled L3 Blur/Noise/JPEG/Illumination robustness.
8. `Table8_Multitask_3Way_Controls.csv`: Complete 3-way Multi-Task Control (Binary-Only, Subtype-Only, Dual-Head) for BOTH the 10-model Foundation architecture (`870.75M` total) AND 5/5-seed `Proposed-v2 B0` (`4.79M`).

## 3. Raw Backing JSON Logs (6 files)
1. `all_baselines_6class_summary.json` (backs Table 1)
2. `multiscale_analysis.json` (backs Tables 1, 2, 4)
3. `ablations_5seed_summary.json` (backs Table 3)
4. `xai_6class_summary.json` (backs Tables 6, 7)
5. `b0_3way_5seed_summary.json` (backs Table 8: 5/5-seed B0 3-way control)
6. `foundation_subtype_only_10model_summary.json` (backs Tables 5, 8: 10-model Subtype-Only control)
7. `kd_5seed_summary.json` (5/5-seed Large-teacher KD student log from `pawsey_part1_large_5fold_and_kd.py`)
