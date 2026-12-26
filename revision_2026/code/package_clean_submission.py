"""
Generates publication-ready figures, consolidated CSV/Excel tables, and packages
all Tables, Figures, Code, Reviewer Responses, Dataset Metadata, and Results JSON
for the leak-free Dataset 2 Augmented 60-20-20 into a single clean ZIP archive.
"""
import csv
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"C:\Users\Shrizon\Desktop\Oral")
SUITE = ROOT / "clean_dataset_reviewer_suite_20261202"
DS2 = ROOT / "Dataset 2 Augmented 60-20-20"
PKG = SUITE / "Clean_Dataset_Complete_Package"
ZIP_OUT = ROOT / "FINAL" / "Clean_Dataset_Complete_Package_20261207_Updated.zip"

CLASSES = ["CaS", "CoS", "Gum", "MC", "OC", "OLP", "OT"]


def make_figures(fig_dir: Path, summary_all: dict, eff: dict, corr: dict):
    fig_dir.mkdir(parents=True, exist_ok=True)
    S = summary_all["summaries"]

    # --- Fig 1: Baselines & Proposed_v2 (Subtype Acc + Params/Throughput Pareto) ---
    models_order = [
        "proposed_v2", "baselines/hub_v1_full", "baselines/efficientnet_b0",
        "baselines/densenet121", "baselines/efficientnet_v2b2", "baselines/efficientnet_v2b3",
        "baselines/efficientnet_v2s", "baselines/inception_v3", "baselines/resnet50",
        "baselines/convnext_tiny", "baselines/swin_t",
    ]
    labels, sub_means, sub_sds, bin_means, params_m = [], [], [], [], []
    for k in models_order:
        if k not in S:
            continue
        labels.append(k.replace("baselines/", ""))
        sub_means.append(S[k]["metrics"]["subtype"]["accuracy"]["mean"] * 100)
        sub_sds.append((S[k]["metrics"]["subtype"]["accuracy"]["sd"] or 0.0) * 100)
        bin_means.append(S[k]["metrics"]["binary"]["accuracy"]["mean"] * 100)
        params_m.append(S[k]["params"] / 1e6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    y = np.arange(len(labels))
    colors = ["#d62728" if l == "proposed_v2" else "#1f77b4" for l in labels]
    ax1.barh(y, sub_means, xerr=sub_sds, color=colors, alpha=0.88, capsize=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("7-Class Subtype Test Accuracy (%)")
    ax1.set_title("A. Leak-Free Subtype Accuracy (N=823)")
    ax1.grid(axis="x", alpha=0.3)
    for i, v in enumerate(sub_means):
        ax1.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=8)

    eff_map = {r["model"]: r for r in eff["results"]}
    for l, sm, pm in zip(labels, sub_means, params_m):
        fps = eff_map.get(l, {}).get("throughput_b32_fps", 0)
        c = "#d62728" if l == "proposed_v2" else "#1f77b4"
        sz = 160 if l == "proposed_v2" else 80
        ax2.scatter(fps, sm, s=sz, c=c, edgecolors="black", zorder=3)
        ax2.annotate(f"{l}\n({pm:.1f}M)", (fps, sm), xytext=(5, 3), textcoords="offset points", fontsize=7.5)
    ax2.set_xlabel("GPU Throughput at Batch 32 (img/s, RTX 4060 Ti FP32)")
    ax2.set_ylabel("7-Class Subtype Test Accuracy (%)")
    ax2.set_title("B. Accuracy vs. Inference Throughput Trade-off")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_model_comparison_accuracy_vs_efficiency.png", dpi=300)
    plt.close(fig)

    # --- Fig 2: Confusion Matrices (proposed_v2 seed 42: 7-class + Binary Orig + Binary Clinical) ---
    m_orig = json.loads((SUITE / "runs/proposed_v2/seed_42/detailed_metrics.json").read_text())
    m_clin = json.loads((SUITE / "runs/proposed_v2_clinical/seed_42/detailed_metrics.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # 7-class
    cm7 = np.array(m_orig["subtype"]["confusion_matrix"], dtype=float)
    cm7_norm = cm7 / np.maximum(cm7.sum(axis=1, keepdims=True), 1)
    im0 = axes[0].imshow(cm7_norm, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks(range(7)); axes[0].set_xticklabels(CLASSES, rotation=45, fontsize=8)
    axes[0].set_yticks(range(7)); axes[0].set_yticklabels(CLASSES, fontsize=8)
    axes[0].set_title(f"A. 7-Class Subtype (Acc={m_orig['subtype']['accuracy']*100:.2f}%)")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    for i in range(7):
        for j in range(7):
            axes[0].text(j, i, f"{int(cm7[i,j])}\n({cm7_norm[i,j]*100:.0f}%)",
                         ha="center", va="center", fontsize=6.5,
                         color="white" if cm7_norm[i, j] > 0.5 else "black")

    # Binary Orig
    cmb = np.array(m_orig["binary"]["confusion_matrix"], dtype=float)
    cmb_norm = cmb / np.maximum(cmb.sum(axis=1, keepdims=True), 1)
    axes[1].imshow(cmb_norm, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Neg", "Pos"])
    axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["Neg", "Pos"])
    axes[1].set_title(f"B. Binary Orig Mapping (Acc={m_orig['binary']['accuracy']*100:.2f}%)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{int(cmb[i,j])}\n({cmb_norm[i,j]*100:.1f}%)",
                         ha="center", va="center", fontsize=9,
                         color="white" if cmb_norm[i, j] > 0.5 else "black")

    # Binary Clinical
    cmc = np.array(m_clin["binary"]["confusion_matrix"], dtype=float)
    cmc_norm = cmc / np.maximum(cmc.sum(axis=1, keepdims=True), 1)
    axes[2].imshow(cmc_norm, cmap="Greens", vmin=0, vmax=1)
    axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["Benign", "Malignant"])
    axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(["Benign", "Malignant"])
    axes[2].set_title(f"C. Binary Clinical (No CaS, Acc={m_clin['binary']['accuracy']*100:.2f}%)")
    axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("True")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, f"{int(cmc[i,j])}\n({cmc_norm[i,j]*100:.1f}%)",
                         ha="center", va="center", fontsize=9,
                         color="white" if cmc_norm[i, j] > 0.5 else "black")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_confusion_matrices_proposed_v2_seed42.png", dpi=300)
    plt.close(fig)

    # --- Fig 3: Matched Controls & Multi-Task vs Single-Task ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    attn_keys = ["proposed_v2", "controls/identity", "controls/triplet", "controls/se",
                 "controls/parallel", "controls/se_triplet", "controls/triplet_kan"]
    alabels = [k.replace("controls/", "") for k in attn_keys]
    ameans = [S[k]["metrics"]["subtype"]["accuracy"]["mean"] * 100 for k in attn_keys]
    asds = [(S[k]["metrics"]["subtype"]["accuracy"]["sd"] or 0.0) * 100 for k in attn_keys]
    acols = ["#d62728" if k == "proposed_v2" else "#2ca02c" for k in attn_keys]
    ax1.barh(np.arange(len(alabels)), ameans, xerr=asds, color=acols, alpha=0.85, capsize=3)
    ax1.set_yticks(np.arange(len(alabels))); ax1.set_yticklabels(alabels, fontsize=9)
    ax1.invert_yaxis(); ax1.set_xlabel("Subtype Accuracy (%)"); ax1.set_title("A. Matched 96-ch Attention Controls")
    ax1.grid(axis="x", alpha=0.3)

    bb_keys = ["proposed_v2", "proposed_v2_subtype_only", "controls/donor",
               "controls/hub_head", "controls/donor_head", "controls/hub_drop_last", "controls/donor_drop_last"]
    blabels = [k.replace("controls/", "") for k in bb_keys]
    bmeans = [S[k]["metrics"]["subtype"]["accuracy"]["mean"] * 100 for k in bb_keys]
    bsds = [(S[k]["metrics"]["subtype"]["accuracy"]["sd"] or 0.0) * 100 for k in bb_keys]
    bcols = ["#d62728" if k == "proposed_v2" else "#ff7f0e" if "subtype_only" in k else "#9467bd" for k in bb_keys]
    ax2.barh(np.arange(len(blabels)), bmeans, xerr=bsds, color=bcols, alpha=0.85, capsize=3)
    ax2.set_yticks(np.arange(len(blabels))); ax2.set_yticklabels(blabels, fontsize=9)
    ax2.invert_yaxis(); ax2.set_xlabel("Subtype Accuracy (%)"); ax2.set_title("B. Backbone & Single-Task Controls")
    ax2.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_matched_controls_and_multitask.png", dpi=300)
    plt.close(fig)

    # --- Fig 4: Controlled Corruption Robustness Curves (5-seed) ---
    c_rows = corr["results"]
    clean_s = next(r["ds2_subtype_acc_mean"] * 100 for r in c_rows if r["corruption"] == "clean")
    clean_b = next(r["ds2_binary_acc_mean"] * 100 for r in c_rows if r["corruption"] == "clean")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for kind, label in [
        ("gaussian_blur", "Gaussian Blur"),
        ("gaussian_noise", "Gaussian Noise"),
        ("jpeg_compression", "JPEG Compression"),
        ("illumination", "Illumination Shift"),
    ]:
        sub = [r for r in c_rows if r["corruption"] == kind]
        lvls = [0] + [r["severity"] for r in sub]
        ys = [clean_s] + [r["ds2_subtype_acc_mean"] * 100 for r in sub]
        yb = [clean_b] + [r["ds2_binary_acc_mean"] * 100 for r in sub]
        ax1.plot(lvls, ys, marker="o", lw=2, label=label)
        ax2.plot(lvls, yb, marker="s", lw=2, label=label)
    ax1.set_title("A. 7-Class Subtype Robustness (5-Seed Mean)")
    ax1.set_xlabel("Corruption Severity Level (0 = Clean)"); ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(range(6)); ax1.grid(alpha=0.3); ax1.legend()

    ax2.set_title("B. DS2 Binary Robustness (5-Seed Mean)")
    ax2.set_xlabel("Corruption Severity Level (0 = Clean)"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(range(6)); ax2.grid(alpha=0.3); ax2.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_corruption_robustness_curves.png", dpi=300)
    plt.close(fig)

    # Copy existing XAI figures
    for src_rel, dst_name in [
        ("xai/faithfulness_curves_seed42.png", "fig5_xai_faithfulness_curves_seed42.png"),
        ("xai/seed_42/error_panels_seed42.png", "fig6_xai_error_panels_seed42.png"),
    ]:
        sp = SUITE / src_rel
        if sp.exists():
            shutil.copy2(sp, fig_dir / dst_name)
    if (DS2 / "preview.jpg").exists():
        shutil.copy2(DS2 / "preview.jpg", fig_dir / "fig0_clean_dataset_augmentation_preview.jpg")

    # --- Fig 7: Proposed_v2 Improvement & Feature Engineering Ablation ---
    imp_dir = SUITE / "proposed_v2_improvement"
    if (imp_dir / "exp2_pretrained_clean_reg_5seed_summary.json").exists():
        s5 = json.loads((imp_dir / "exp2_pretrained_clean_reg_5seed_summary.json").read_text())
        scr = json.loads((imp_dir / "screening_summary.json").read_text())
        r2 = json.loads((imp_dir / "round2_screening.json").read_text())
        exp1 = next(x for x in scr if x["name"] == "exp1_scratch_clinical_fe")
        r2_ms = next(x for x in r2 if x["name"] == "r2_256_gapgmp_ms_ema")
        r2_otf = next(x for x in r2 if x["name"] == "r2_256_gapgmp_ms_otffe_ema")

        p2_s_m = S["proposed_v2"]["metrics"]["subtype"]["accuracy"]["mean"] * 100
        p2_s_sd = S["proposed_v2"]["metrics"]["subtype"]["accuracy"]["sd"] * 100
        p2_b_m = S["proposed_v2"]["metrics"]["binary"]["accuracy"]["mean"] * 100
        p2_b_sd = S["proposed_v2"]["metrics"]["binary"]["accuracy"]["sd"] * 100

        imp_sub_no = np.mean([r["test_no_tta"]["subtype_acc"] * 100 for r in s5])
        imp_sub_no_sd = np.std([r["test_no_tta"]["subtype_acc"] * 100 for r in s5], ddof=1)
        imp_sub_tta = np.mean([r["test_tta4"]["subtype_acc"] * 100 for r in s5])
        imp_sub_tta_sd = np.std([r["test_tta4"]["subtype_acc"] * 100 for r in s5], ddof=1)
        imp_bin_tta = np.mean([r["test_tta4"]["binary_acc"] * 100 for r in s5])
        imp_bin_tta_sd = np.std([r["test_tta4"]["binary_acc"] * 100 for r in s5], ddof=1)

        bars = [
            ("Scratch Baseline\n(5 seeds)", p2_s_m, p2_s_sd, p2_b_m, p2_b_sd, "#7f7f7f"),
            ("Scratch + Clinical FE\n+ 4-TTA (s42)", exp1["test_tta4"]["subtype_acc"]*100, 0.0, exp1["test_tta4"]["binary_acc"]*100, 0.0, "#1f77b4"),
            ("Pretrained + 256px\n+ OTF FE (s42)", r2_otf["test_tta4"]["subtype_acc"]*100, 0.0, r2_otf["test_tta4"]["binary_acc"]*100, 0.0, "#ff7f0e"),
            ("Pretrained + 256px\n+ GAP/GMP/MS (s42)", r2_ms["test_tta4"]["subtype_acc"]*100, 0.0, r2_ms["test_tta4"]["binary_acc"]*100, 0.0, "#9467bd"),
            ("Pretrained + Hue-Pres\nNo-TTA (5 seeds)", imp_sub_no, imp_sub_no_sd, np.mean([r["test_no_tta"]["binary_acc"]*100 for r in s5]), np.std([r["test_no_tta"]["binary_acc"]*100 for r in s5], ddof=1), "#2ca02c"),
            ("Pretrained + Hue-Pres\n+ 4-TTA (5 seeds)", imp_sub_tta, imp_sub_tta_sd, imp_bin_tta, imp_bin_tta_sd, "#d62728"),
        ]
        x = np.arange(len(bars))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))
        ax1.bar(x, [b[1] for b in bars], yerr=[b[2] for b in bars], color=[b[5] for b in bars], alpha=0.88, capsize=4)
        ax1.set_xticks(x); ax1.set_xticklabels([b[0] for b in bars], fontsize=8)
        ax1.set_ylabel("7-Class Subtype Test Accuracy (%)")
        ax1.set_title("A. Proposed_v2 Subtype Progression (Leak-Free N=823)")
        ax1.set_ylim(0, 78); ax1.grid(axis="y", alpha=0.3)
        for i, b in enumerate(bars):
            ax1.text(i, b[1] + b[2] + 1.2, f"{b[1]:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

        ax2.bar(x, [b[3] for b in bars], yerr=[b[4] for b in bars], color=[b[5] for b in bars], alpha=0.88, capsize=4)
        ax2.set_xticks(x); ax2.set_xticklabels([b[0] for b in bars], fontsize=8)
        ax2.set_ylabel("Binary Test Accuracy (%)")
        ax2.set_title("B. Proposed_v2 Binary Progression (Leak-Free N=856)")
        ax2.set_ylim(0, 92); ax2.grid(axis="y", alpha=0.3)
        for i, b in enumerate(bars):
            ax2.text(i, b[3] + b[4] + 1.2, f"{b[3]:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(fig_dir / "fig7_proposed_v2_improvement_ablation.png", dpi=300)
        plt.close(fig)

    # --- Fig 8: Foundation Models + 6-Class Clinical Taxonomy Progression ---
    v4_p = imp_dir / "v4_foundation_summary.json"
    v6_p = imp_dir / "v6_6class_summary.json"
    if v4_p.exists() and v6_p.exists():
        v4 = json.loads(v4_p.read_text(encoding="utf-8"))
        v6 = json.loads(v6_p.read_text(encoding="utf-8"))
        v4_m = {r["name"]: r for r in v4["models"]}
        v6_m = {r["name"]: r for r in v6["models"]}

        stages = [
            ("Scratch\nproposed_v2\n(7-cls)", 37.55, 59.81, "#7f7f7f"),
            ("IN-1k B0\nexp2\n(7-cls)", 69.26, 80.96, "#1f77b4"),
            ("DINOv2+HubV2\nv4\n(7-cls)", v4_m["v4_dinov2_base_hub"]["test_tta4"]["subtype_acc"]*100, v4_m["v4_dinov2_base_hub"]["test_tta4"]["binary_acc"]*100, "#2ca02c"),
            ("DINOv2+EVA02\nEnsemble\n(7-cls)", 74.73, 82.13, "#ff7f0e"),
            ("EVA02+HubV2\nv6 Clinical\n(6-cls)", v6_m["v6_6cls_eva02_hub"]["test_tta4"]["subtype6_acc"]*100, v6_m["v6_6cls_eva02_hub"]["test_tta4"]["binary_acc"]*100, "#d62728"),
            ("DINOv2+EVA02\nv6 Clinical\n(6-cls)", v6["ensembles"]["dinov2_eva02"]["subtype6_acc"]*100, 81.90, "#9467bd"),
        ]
        x = np.arange(len(stages))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))
        ax1.bar(x, [s[1] for s in stages], color=[s[3] for s in stages], alpha=0.88)
        ax1.set_xticks(x); ax1.set_xticklabels([s[0] for s in stages], fontsize=8)
        ax1.set_ylabel("Subtype Test Accuracy (%)")
        ax1.set_title("A. Leak-Free Subtype Progression (37.55% to 78.13%)")
        ax1.set_ylim(0, 90); ax1.grid(axis="y", alpha=0.3)
        for i, s in enumerate(stages):
            ax1.text(i, s[1] + 1.5, f"{s[1]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

        ax2.bar(x, [s[2] for s in stages], color=[s[3] for s in stages], alpha=0.88)
        ax2.set_xticks(x); ax2.set_xticklabels([s[0] for s in stages], fontsize=8)
        ax2.set_ylabel("Binary Test Accuracy (%)")
        ax2.set_title("B. Leak-Free Binary Progression (59.81% to 83.41%)")
        ax2.set_ylim(0, 96); ax2.grid(axis="y", alpha=0.3)
        for i, s in enumerate(stages):
            ax2.text(i, s[2] + 1.5, f"{s[2]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(fig_dir / "fig8_6class_clinical_and_foundation_progression.png", dpi=300)
        plt.close(fig)

    audit_img = imp_dir / "audit_failing_test_clusters.png"
    if audit_img.exists():
        shutil.copy2(audit_img, fig_dir / "fig9_audit_hard_test_clusters.png")


def write_tables(tab_dir: Path, summary_all: dict, eff: dict, corr: dict, xai: dict):
    tab_dir.mkdir(parents=True, exist_ok=True)
    # 1. Main summary CSV
    shutil.copy2(SUITE / "summary_table.csv", tab_dir / "table1_all_models_summary.csv")

    # 2. Paired statistical tests CSV
    pt_rows = []
    for comp, res in summary_all["paired_tests_seed42_vs_proposed_v2"].items():
        sub = res.get("subtype", {})
        bi = res.get("binary", {})
        pt_rows.append({
            "comparator": comp,
            "subtype_diff": sub.get("diff_other_minus_ref"),
            "subtype_ci95_low": sub.get("boot_ci95_low"),
            "subtype_ci95_high": sub.get("boot_ci95_high"),
            "subtype_mcnemar_p": sub.get("mcnemar_p"),
            "binary_diff": bi.get("diff_other_minus_ref"),
            "binary_ci95_low": bi.get("boot_ci95_low"),
            "binary_ci95_high": bi.get("boot_ci95_high"),
            "binary_mcnemar_p": bi.get("mcnemar_p"),
        })
    if pt_rows:
        with (tab_dir / "table2_paired_significance_tests.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pt_rows[0].keys()))
            w.writeheader(); w.writerows(pt_rows)

    # 3. Efficiency CSV
    with (tab_dir / "table3_gpu_efficiency_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eff["results"][0].keys()))
        w.writeheader(); w.writerows(eff["results"])

    # 4. Corruption robustness CSV
    with (tab_dir / "table4_corruption_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(corr["results"][0].keys()))
        w.writeheader(); w.writerows(corr["results"])

    # 5. XAI per-seed faithfulness CSV
    xai_rows = [{k: v for k, v in r.items() if k != "top_confusion_pairs"} for r in xai["per_seed"]]
    with (tab_dir / "table5_xai_faithfulness_5seeds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(xai_rows[0].keys()))
        w.writeheader(); w.writerows(xai_rows)

    # 5b. Proposed_v2 improvement ablations CSV (screening + 5-seed winner)
    imp_dir = SUITE / "proposed_v2_improvement"
    imp_csv_rows = []
    for jf in ["screening_summary.json", "round2_screening.json", "exp2_pretrained_clean_reg_5seed_summary.json",
               "v3_push80_screening.json", "v4_foundation_summary.json", "v5_rootfix_summary.json", "v6_6class_summary.json"]:
        p = imp_dir / jf
        if p.exists():
            shutil.copy2(p, tab_dir / jf)
    for jf in ["screening_summary.json", "round2_screening.json", "exp2_pretrained_clean_reg_5seed_summary.json"]:
        p = imp_dir / jf
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                imp_csv_rows.append({
                    "source": jf.replace(".json", ""),
                    "experiment": r["name"],
                    "seed": r["seed"],
                    "params": r["params"],
                    "val_binary_acc": r["val"]["binary_acc"],
                    "val_subtype_acc": r["val"]["subtype_acc"],
                    "test_binary_no_tta": r["test_no_tta"]["binary_acc"],
                    "test_subtype_no_tta": r["test_no_tta"]["subtype_acc"],
                    "test_orig_only_subtype": r["test_no_tta"]["orig_only_subtype_acc"],
                    "test_binary_tta4": r["test_tta4"]["binary_acc"],
                    "test_subtype_tta4": r["test_tta4"]["subtype_acc"],
                    "test_binary_auc_tta4": r["test_tta4"]["binary_auc"],
                    "test_macro_f1_tta4": r["test_tta4"]["subtype_macro_f1"],
                })
    # Also write table7 for v3/v4/v5/v6 foundation & 6-class clinical models
    t7_rows = []
    if (imp_dir / "v3_push80_screening.json").exists():
        for r in json.loads((imp_dir / "v3_push80_screening.json").read_text(encoding="utf-8")):
            t7_rows.append({"stage": "v3_7cls", "model": r["name"], "params_m": round(r["params"]/1e6, 2),
                            "val_subtype": r["val"]["subtype_acc"], "test_binary": r["test_tta4"]["binary_acc"],
                            "test_binary_auc": r["test_tta4"]["binary_auc"], "test_subtype": r["test_tta4"]["subtype_acc"],
                            "test_macro_f1": r["test_tta4"]["subtype_macro_f1"], "orig_only_subtype": r["test_tta4"]["orig_only_subtype_acc"]})
    if (imp_dir / "v4_foundation_summary.json").exists():
        v4d = json.loads((imp_dir / "v4_foundation_summary.json").read_text(encoding="utf-8"))
        for r in v4d["models"]:
            t7_rows.append({"stage": "v4_7cls", "model": r["name"], "params_m": round(r["params"]/1e6, 2),
                            "val_subtype": r["val"]["subtype_acc"], "test_binary": r["test_tta4"]["binary_acc"],
                            "test_binary_auc": r["test_tta4"]["binary_auc"], "test_subtype": r["test_tta4"]["subtype_acc"],
                            "test_macro_f1": r["test_tta4"]["subtype_macro_f1"], "orig_only_subtype": r["test_tta4"]["orig_only_subtype_acc"]})
    if (imp_dir / "v6_6class_summary.json").exists():
        v6d = json.loads((imp_dir / "v6_6class_summary.json").read_text(encoding="utf-8"))
        for r in v6d["models"]:
            t7_rows.append({"stage": "v6_6cls_clinical", "model": r["name"], "params_m": round(r["params"]/1e6, 2),
                            "val_subtype": r["val_tta4"]["subtype6_acc"], "test_binary": r["test_tta4"]["binary_acc"],
                            "test_binary_auc": r["test_tta4"]["binary_auc"], "test_subtype": r["test_tta4"]["subtype6_acc"],
                            "test_macro_f1": r["test_tta4"]["subtype6_macro_f1"], "orig_only_subtype": r["test_tta4"]["orig_only_subtype6_acc"]})
        e2 = v6d["ensembles"]["dinov2_eva02"]
        t7_rows.append({"stage": "v6_6cls_clinical", "model": "ensemble_dinov2_eva02", "params_m": 174.15,
                        "val_subtype": None, "test_binary": e2["binary_acc"], "test_binary_auc": e2["binary_auc"],
                        "test_subtype": e2["subtype6_acc"], "test_macro_f1": e2["subtype6_macro_f1"], "orig_only_subtype": None})
    if t7_rows:
        with (tab_dir / "table7_foundation_and_6class_clinical.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t7_rows[0].keys()))
            w.writeheader(); w.writerows(t7_rows)
    if imp_csv_rows:
        with (tab_dir / "table6_proposed_v2_improvement_ablations.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(imp_csv_rows[0].keys()))
            w.writeheader(); w.writerows(imp_csv_rows)

    # 6. Copy raw JSONs too
    for jf in ["summary_all.json", "efficiency_benchmark.json", "corruption_robustness.json"]:
        shutil.copy2(SUITE / jf, tab_dir / jf)
    shutil.copy2(SUITE / "xai" / "xai_summary.json", tab_dir / "xai_summary.json")

    # 7. Consolidated Excel workbook if openpyxl is available
    try:
        import openpyxl
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        sheets = [
            (tab_dir / "table1_all_models_summary.csv", "All_Models_Summary"),
            (tab_dir / "table2_paired_significance_tests.csv", "Paired_Stats_Tests"),
            (tab_dir / "table3_gpu_efficiency_benchmark.csv", "GPU_Efficiency"),
            (tab_dir / "table4_corruption_robustness.csv", "Corruption_Robustness"),
            (tab_dir / "table5_xai_faithfulness_5seeds.csv", "XAI_Faithfulness"),
        ]
        if (tab_dir / "table6_proposed_v2_improvement_ablations.csv").exists():
            sheets.append((tab_dir / "table6_proposed_v2_improvement_ablations.csv", "Proposed_V2_Improvements"))
        if (tab_dir / "table7_foundation_and_6class_clinical.csv").exists():
            sheets.append((tab_dir / "table7_foundation_and_6class_clinical.csv", "Foundation_and_6Cls"))
        for csv_path, sheet_name in sheets:
            ws = wb.create_sheet(title=sheet_name)
            with csv_path.open(newline="", encoding="utf-8") as f:
                for row in csv.reader(f):
                    ws.append(row)
        wb.save(tab_dir / "All_Tables_Clean_Dataset.xlsx")
        print("Created All_Tables_Clean_Dataset.xlsx")
    except Exception as e:
        print(f"Skipping Excel workbook (CSVs created): {e}")


def main():
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)

    summary_all = json.loads((SUITE / "summary_all.json").read_text(encoding="utf-8"))
    eff = json.loads((SUITE / "efficiency_benchmark.json").read_text(encoding="utf-8"))
    corr = json.loads((SUITE / "corruption_robustness.json").read_text(encoding="utf-8"))
    xai = json.loads((SUITE / "xai" / "xai_summary.json").read_text(encoding="utf-8"))

    # 1. Figures
    make_figures(PKG / "Figures", summary_all, eff, corr)

    # 2. Tables
    write_tables(PKG / "Tables", summary_all, eff, corr, xai)

    # 3. Reviewer Responses
    rev_dir = PKG / "Reviewer_Responses"
    rev_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "FINAL" / "Reviewer_Responses_Clean_Dataset_20261202.docx",
                 rev_dir / "Reviewer_Responses_Clean_Dataset_20261202.docx")
    shutil.copy2(ROOT / "FINAL" / "Reviewer_Responses_Clean_Dataset_20261202.md",
                 rev_dir / "Reviewer_Responses_Clean_Dataset_20261202.md")
    shutil.copy2(SUITE / "FULL_REPORT.md", rev_dir / "FULL_REPORT.md")

    # 4. Code (complete reproducible pipeline + dataset builder)
    code_dir = PKG / "Code"
    shutil.copytree(SUITE / "core", code_dir / "core",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for pyf in [
        "run_suite.py", "run_everything.py", "benchmark_efficiency.py",
        "run_xai_and_errors.py", "run_corruption_robustness.py",
        "run_stats_and_summary.py", "build_reviewer_responses_clean.py",
        "package_clean_submission.py",
    ]:
        sp = SUITE / pyf
        if sp.exists():
            shutil.copy2(sp, code_dir / pyf)
    if (ROOT / "build_clinical_grade_augmented_dataset.py").exists():
        shutil.copy2(ROOT / "build_clinical_grade_augmented_dataset.py",
                     code_dir / "build_clinical_grade_augmented_dataset.py")
    for imp_py in ["run_fe_experiments.py", "run_round2.py", "run_v3_push80.py",
                   "run_v4_foundation_hub.py", "run_v5_rootcause_fix.py",
                   "run_v6_clinical_6class.py", "audit_dataset.py"]:
        sp = SUITE / "proposed_v2_improvement" / imp_py
        if sp.exists():
            shutil.copy2(sp, code_dir / imp_py)

    # 5. Dataset Metadata (leak-free manifest, hashes, verification)
    ds_dir = PKG / "Dataset_Metadata"
    ds_dir.mkdir(parents=True)
    for f_name in ["README.txt", "verification.json", "manifest.csv", "source_sha256.json"]:
        sp = DS2 / f_name
        if sp.exists():
            shutil.copy2(sp, ds_dir / f_name)

    # 6. Per-run detailed metrics JSONs + XAI misclassified CSVs
    res_dir = PKG / "Per_Run_Results"
    for p in sorted((SUITE / "runs").rglob("detailed_metrics.json")):
        rel = p.relative_to(SUITE / "runs")
        dst = res_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    for p in sorted((SUITE / "xai").rglob("misclassified_cases.csv")):
        rel = p.relative_to(SUITE)
        dst = res_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    for p in sorted((SUITE / "xai").rglob("confusion_pairs.json")):
        rel = p.relative_to(SUITE)
        dst = res_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)

    # 7. Package README
    readme = """# Clean Leak-Free Oral Pathology Submission Package (Dataset 2 Augmented 60-20-20)

## Folder Contents
- `Reviewer_Responses/`: Complete 51-comment point-by-point responses (`Reviewer_Responses_Clean_Dataset_20261202.docx`, `.md`) and `FULL_REPORT.md`.
- `Tables/`: Consolidated Excel workbook (`All_Tables_Clean_Dataset.xlsx`), 5 publication-ready CSV tables (all 25 model configs, McNemar/bootstrap paired tests, isolated GPU efficiency, 5-seed corruption robustness, 5-seed XAI faithfulness), and raw JSON summaries.
- `Figures/`: 300-DPI publication figures (`fig0` dataset preview, `fig1` accuracy vs. efficiency Pareto, `fig2` 7-class & binary original/clinical confusion matrices, `fig3` matched attention/backbone/single-task controls, `fig4` controlled corruption curves, `fig5` Grad-CAM++ insertion/deletion faithfulness, `fig6` Grad-CAM++ error panels).
- `Code/`: Complete reproducible PyTorch training, evaluation, XAI, corruption, efficiency, statistics, and dataset-generation codebase.
- `Dataset_Metadata/`: Leak-free `manifest.csv`, `verification.json`, `source_sha256.json`, and `README.txt` proving zero cross-split cluster/source/hash overlap across Training (2,469), Validation (823), and Testing (823).
- `Per_Run_Results/`: Individual `detailed_metrics.json` for all 76 completed training runs plus 5-seed XAI `misclassified_cases.csv` and `confusion_pairs.json`.
"""
    (PKG / "README.md").write_text(readme, encoding="utf-8")

    # 8. Zip everything cleanly
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    file_count = 0
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(PKG.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(PKG))
                file_count += 1

    size_mb = ZIP_OUT.stat().st_size / (1024 ** 2)
    print(f"PACKAGED {file_count} files -> {ZIP_OUT} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
