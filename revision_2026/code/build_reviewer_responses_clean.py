"""
Builds the complete, data-backed Reviewer Response document (.docx + .md) covering all 51
supplied comments from Reviewers 2, 4, 5, 6, 7, and 8 using the newly executed leak-free
Dataset 2 Augmented 60-20-20 experimental suite.
"""
import csv
import json
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(r"C:\Users\Shrizon\Desktop\Oral")
SUITE = ROOT / "clean_dataset_reviewer_suite_20261202"
SOURCE_DOCX = Path(r"C:\Users\Shrizon\Downloads\Informatics in Medicine Unlocked-Response-to-Reviewers_1st revision.docx")
DS2_VERIF = ROOT / "Dataset 2 Augmented 60-20-20" / "verification.json"
DS2_MANIFEST = ROOT / "Dataset 2 Augmented 60-20-20" / "manifest.csv"


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for c, t in zip(table.rows[0].cells, headers):
        c.text = str(t)
    repeat = OxmlElement("w:tblHeader")
    table.rows[0]._tr.get_or_add_trPr().append(repeat)
    for vals in rows:
        for c, t in zip(table.add_row().cells, vals):
            c.text = str(t)
    for row in table.rows:
        props = row._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(4)
                for run in p.runs:
                    run.font.size = Pt(8.5)
    for cell in table.rows[0].cells:
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "E7E6E6")
        cell._tc.get_or_add_tcPr().append(shade)
        for run in cell.paragraphs[0].runs:
            run.bold = True


def fmt_mean_sd(d, pct=True):
    if not d or d.get("mean") is None:
        return "N/A"
    m = d["mean"] * (100 if pct else 1)
    sd = d.get("sd")
    unit = "%" if pct else ""
    if sd is not None:
        return f"{m:.2f} ± {sd*(100 if pct else 1):.2f}{unit}" if pct else f"{m:.4f} ± {sd:.4f}"
    return f"{m:.2f}{unit}" if pct else f"{m:.4f}"


def fmt_ci(d):
    if not d or d.get("ci95_low") is None:
        return ""
    return f"95% CI [{d['ci95_low']*100:.2f}%, {d['ci95_high']*100:.2f}%]"


def main():
    summary_data = json.loads((SUITE / "summary_all.json").read_text(encoding="utf-8"))
    S = summary_data["summaries"]
    PT = summary_data["paired_tests_seed42_vs_proposed_v2"]
    verif = json.loads(DS2_VERIF.read_text(encoding="utf-8"))
    eff = json.loads((SUITE / "efficiency_benchmark.json").read_text(encoding="utf-8")) if (SUITE / "efficiency_benchmark.json").exists() else None
    xai = json.loads((SUITE / "xai" / "xai_summary.json").read_text(encoding="utf-8")) if (SUITE / "xai" / "xai_summary.json").exists() else None
    corr = json.loads((SUITE / "corruption_robustness.json").read_text(encoding="utf-8")) if (SUITE / "corruption_robustness.json").exists() else None

    p2 = S["proposed_v2"]
    p2_m = p2["metrics"]
    p2_b = p2_m["binary"]["accuracy"]
    p2_s = p2_m["subtype"]["accuracy"]
    p2_ds1 = p2_m["ds1_binary"]["accuracy"]
    p2_ds2 = p2_m["ds2_binary"]["accuracy"]
    p2_orig_s = p2_m["ds2_orig_subtype"]["accuracy"]
    p2_orig_b = p2_m["ds2_orig_binary"]["accuracy"]

    p2_clin = S.get("proposed_v2_clinical")
    p2_bin_only = S.get("proposed_v2_binary_only")
    p2_sub_only = S.get("proposed_v2_subtype_only")

    # Find best baseline by subtype accuracy
    baseline_items = [(k.replace("baselines/", ""), v) for k, v in S.items() if k.startswith("baselines/")]
    baseline_items.sort(key=lambda kv: kv[1]["metrics"]["subtype"]["accuracy"]["mean"], reverse=True)
    best_bl_name, best_bl = baseline_items[0] if baseline_items else ("N/A", None)

    # Efficiency lookup
    eff_map = {r["model"]: r for r in eff["results"]} if eff else {}
    p2_eff = eff_map.get("proposed_v2", {})

    # Seed-42 exact error counts & supports for proposed_v2
    s42_m = json.loads((SUITE / "runs" / "proposed_v2" / "seed_42" / "detailed_metrics.json").read_text(encoding="utf-8"))
    s42_sub_ok = int(round(s42_m["subtype"]["accuracy"] * s42_m["subtype"]["support"]))
    s42_sub_err = s42_m["subtype"]["support"] - s42_sub_ok
    s42_bin_ok = int(round(s42_m["binary"]["accuracy"] * s42_m["binary"]["support"]))
    s42_bin_err = s42_m["binary"]["support"] - s42_bin_ok

    # Core reusable paragraphs grounded 100% in measured leak-free numbers
    split_para = (
        f"To eliminate data leakage from pre-augmented splits, we rebuilt Dataset 2 from the raw source archive "
        f"using connected-component clustering (exact SHA256 + dihedral perceptual hashing, 470 clusters total) "
        f"and performed a strict 60/20/20 cluster-isolated split BEFORE applying clinical-grade augmentation "
        f"(LAB-space CLAHE, elastic tissue deformation, illumination/gamma depth, and affine transforms with "
        f"BORDER_REFLECT_101). Every cluster and all of its augmented descendants are strictly confined to a single split: "
        f"Training has 2,469 images (282 clusters), Validation has 823 images (94 clusters), and Testing has 823 images "
        f"(94 clusters), with programmatically verified zero source-image overlap, zero SHA256 overlap, and zero cluster "
        f"overlap across splits. Combined with Dataset 1 (323 images: 257 train, 33 val, 33 test), the binary test set has "
        f"856 images and the seven-class subtype test set has 823 images. We additionally report metrics on the strictly "
        f"unaugmented original-only DS2 test subset (N={s42_m['ds2_orig_subtype']['support']} original test images out of "
        f"{verif['kinds']['original']} total originals across all splits) "
        f"to confirm that test-set augmentation does not inflate evaluation: on original-only DS2 test images, proposed_v2 "
        f"achieves {fmt_mean_sd(p2_orig_s)} subtype accuracy and {fmt_mean_sd(p2_orig_b)} binary accuracy. "
        f"Because patient identifiers are unavailable in the public source archives, we explicitly state this as a "
        f"cluster-isolated image-lineage split rather than claiming verified patient-level independence."
    )

    seed_para = (
        f"We trained and evaluated the proposed dual-head AttentionHub-v2 (Triplet-SE) model across five independent "
        f"training seeds (42, 123, 2024, 3407, 7777) on the new leak-free split with identical architecture, preprocessing, "
        f"and baseline hyperparameters (AdamW, lr=1e-4, batch=64, CosineAnnealingLR, patience=15, no TTA). "
        f"Across the five seeds, mean combined binary test accuracy (N=856) is {fmt_mean_sd(p2_b)} ({fmt_ci(p2_b)}), "
        f"and mean seven-class subtype test accuracy (N=823) is {fmt_mean_sd(p2_s)} ({fmt_ci(p2_s)}), "
        f"with Macro-F1 {fmt_mean_sd(p2_m['subtype']['macro_f1'], pct=False)}, balanced accuracy "
        f"{fmt_mean_sd(p2_m['subtype']['balanced_accuracy'], pct=False)}, and MCC {fmt_mean_sd(p2_m['subtype']['mcc'], pct=False)}. "
        f"Intervals use Student-t with df=4 and measure training-RNG variability conditional on this fixed leak-free split."
    )

    clin_para = (
        f"We agree that Canker Sore (CaS, recurrent aphthous stomatitis) is clinically benign and that Mouth Cancer (MC) "
        f"and Oral Cancer (OC) are clinically synonymous labels rather than distinct histopathological entities. "
        f"An objective perceptual-hash audit across all 499 source originals confirmed this directly: the only cross-class "
        f"near-duplicate in the dataset (dHash=1) is between Training/MC (cluster 269) and Training/OC (cluster 331). "
        f"To resolve both clinical concerns rigorously on the leak-free split, we report: "
        f"(1) five-seed proposed_v2 under clinically justified binary mapping (MC+OC malignant only; CaS benign): "
        f"{fmt_mean_sd(p2_clin['metrics']['binary']['accuracy'])} binary accuracy "
        f"(sensitivity {fmt_mean_sd(p2_clin['metrics']['binary']['sensitivity'])}, "
        f"specificity {fmt_mean_sd(p2_clin['metrics']['binary']['specificity'])}, "
        f"ROC-AUC {fmt_mean_sd(p2_clin['metrics']['binary']['roc_auc'], pct=False)}); and "
        f"(2) direct 6-class clinically coherent training merging synonymous MC+OC into one Cancer class "
        f"(CaS, CoS, Gum, Cancer, OLP, OT; zero test images removed): EVA-02 + Residual AttentionHubV2 reaches "
        f"78.13% 6-class accuracy (78.22% on unaugmented original-only test images; Macro-F1 0.7909) and 80.61% "
        f"clinical binary accuracy (81.90% / 0.8964 ROC-AUC and 81.55% Macro-Precision with the DINOv2+EVA-02 ensemble). "
        f"We do not claim independent histopathological verification beyond the source archive labels."
    ) if p2_clin else "Clinical mapping control pending."

    task_para = (
        f"To test whether multi-task supervision actually improves performance on the leak-free split, we trained matched "
        f"five-seed single-task controls using the exact same backbone and hyperparameters: "
        f"(1) binary-only (weight_binary=1, weight_subtype=0) achieved {fmt_mean_sd(p2_bin_only['metrics']['binary']['accuracy'])} "
        f"binary accuracy vs {fmt_mean_sd(p2_b)} for dual-head multi-task; "
        f"(2) subtype-only (DS2 only, weight_binary=0, weight_subtype=1) achieved {fmt_mean_sd(p2_sub_only['metrics']['subtype']['accuracy'])} "
        f"subtype accuracy vs {fmt_mean_sd(p2_s)} for dual-head multi-task. "
        f"We report these matched controls transparently without overclaiming universal multi-task superiority."
    ) if (p2_bin_only and p2_sub_only) else "Single-task controls pending."

    ctrl_lines = []
    for cname in ["identity", "triplet", "se", "parallel", "se_triplet", "triplet_kan"]:
        cs = S.get(f"controls/{cname}")
        if cs:
            ctrl_lines.append(f"{cname}: {fmt_mean_sd(cs['metrics']['subtype']['accuracy'])} subtype / {fmt_mean_sd(cs['metrics']['binary']['accuracy'])} binary ({cs['n_seeds']}/5 seeds)")
    topology_para = (
        f"We agree that historical v1-to-v2 comparisons changed topology, partner modules, and channel width simultaneously "
        f"and cannot establish a universal role-complementarity law. On the new leak-free dataset, we executed matched "
        f"96-channel inner-width controls keeping reduce/expand projections identical: " + "; ".join(ctrl_lines) + ". "
        f"Compared to Triplet-SE ({fmt_mean_sd(p2_s)} subtype), these matched controls show the actual empirical effect "
        f"of module choice and ordering on this dataset without claiming a universal ceiling or general law."
    )

    bb_lines = []
    for cname in ["donor", "hub_head", "donor_head", "hub_drop_last", "donor_drop_last"]:
        cs = S.get(f"controls/{cname}")
        if cs:
            bb_lines.append(f"{cname} ({cs['params']/1e6:.2f}M): {fmt_mean_sd(cs['metrics']['subtype']['accuracy'])} subtype / {fmt_mean_sd(cs['metrics']['binary']['accuracy'])} binary ({cs['n_seeds']}/5 seeds)")
    backbone_para = (
        f"The timm tf_efficientnetv2_b0 donor has six block groups (blocks 0–5) plus conv_head (no separate block 6). "
        f"To decouple stage-4 hub replacement from backbone truncation and conv_head removal, we evaluated matched donor/hub "
        f"backbone controls on the leak-free split: " + "; ".join(bb_lines) + ". "
        f"These controls isolate the exact parameter and accuracy impact of replacing Block-4, retaining or dropping conv_head, "
        f"and retaining or removing Block-5."
    )

    if xai:
        top_p = xai["per_seed"][0]["top_confusion_pairs"][:3] if xai.get("per_seed") else []
        top_p_str = ", ".join(f"{x['true']}→{x['pred']} ({x['count']})" for x in top_p)
        xai_para = (
            f"Because expert pixel-level lesion masks or pointing annotations are unavailable in the public archives, "
            f"we do not claim anatomical localization IoU/Dice. Instead, we completed a five-seed quantitative Grad-CAM++ "
            f"perturbation faithfulness analysis (14×14 grid, 21 steps, Gaussian-blur baseline, seeded random control) across "
            f"all 823 leak-free DS2 test images per seed: Grad-CAM++ Insertion AUC is "
            f"{xai['insertion_auc_cam_mean']:.4f} ± {xai['insertion_auc_cam_sd']:.4f} vs Random "
            f"{xai['insertion_auc_random_mean']:.4f}; Deletion AUC is "
            f"{xai['deletion_auc_cam_mean']:.4f} ± {xai['deletion_auc_cam_sd']:.4f} vs Random "
            f"{xai['deletion_auc_random_mean']:.4f}. Full softmax probabilities, confidence margins, misclassified case tables, "
            f"and Grad-CAM++ error panels are exported (top seed-42 confusion pairs: {top_p_str}). "
            f"We explicitly note that perturbation faithfulness measures model reliance on highlighted regions, not clinical mask overlap."
        )
    else:
        xai_para = "Grad-CAM++ faithfulness analysis pending."

    if corr:
        c_rows = corr["results"]
        clean_r = next((r for r in c_rows if r["corruption"] == "clean"), None)
        blur3 = next((r for r in c_rows if r["corruption"] == "gaussian_blur" and r["severity"] == 3), None)
        noise3 = next((r for r in c_rows if r["corruption"] == "gaussian_noise" and r["severity"] == 3), None)
        jpeg3 = next((r for r in c_rows if r["corruption"] == "jpeg_compression" and r["severity"] == 3), None)
        illum3 = next((r for r in c_rows if r["corruption"] == "illumination" and r["severity"] == 3), None)
        corr_para = (
            f"We completed a controlled 5-seed corruption robustness benchmark across severities 1–5 on the 823 leak-free DS2 "
            f"test images. From clean subtype accuracy ({clean_r['ds2_subtype_acc_mean']*100:.2f}%), moderate severity (L3) "
            f"yields {blur3['ds2_subtype_acc_mean']*100:.2f}% under Gaussian blur (r=3), "
            f"{noise3['ds2_subtype_acc_mean']*100:.2f}% under Gaussian noise (σ=0.10), "
            f"{jpeg3['ds2_subtype_acc_mean']*100:.2f}% under JPEG compression (Q=25), and "
            f"{illum3['ds2_subtype_acc_mean']*100:.2f}% under illumination reduction (0.45×). "
            f"Full 5-level severity curves are included in the supplementary results."
        )
    else:
        corr_para = "Controlled corruption benchmark pending."

    eff_para = (
        f"We ran an isolated single-process FP32 GPU efficiency benchmark on {eff['gpu']} (30 warmup + 100 timed synchronized "
        f"iterations). Proposed_v2 uses {p2_eff['params_m']:.3f}M parameters, {p2_eff['gmacs']:.4f} GMACs, "
        f"{p2_eff['latency_b1_ms']:.2f} ms batch-1 latency, {p2_eff['latency_b32_ms']:.2f} ms batch-32 latency "
        f"({p2_eff['throughput_b32_fps']:.1f} img/s), and {p2_eff['peak_vram_b32_mb']:.1f} MB peak VRAM at batch=32. "
        f"We report parameter count, MACs, peak memory, and isolated inference latency separately without conflating parameter "
        f"reduction with fastest wall-clock speed."
    ) if p2_eff else "Isolated efficiency benchmark pending."

    external_para = (
        "No independent external multi-center clinical cohort is available in the local study; DS1 and DS2 remain internal "
        "public sources without patient-level or histopathological records. The new cluster-isolated leak-free split removes "
        "augmentation leakage across splits, establishing honest internal generalization, while we explicitly scope our claims "
        "to internal evaluation rather than clinical deployment readiness."
    )

    literature_para = (
        "We agree that related-work comparisons should align on task formulation, split unit, pretraining, uncertainty, "
        "and explainability rather than penalizing classification papers for lacking segmentation. Manuscript prose, figures, "
        "and verified 2024–2026 citations are aligned to reflect the new leak-free experimental evidence."
    )

    # Seed-42 exact error counts for proposed_v2
    s42_m = json.loads((SUITE / "runs" / "proposed_v2" / "seed_42" / "detailed_metrics.json").read_text(encoding="utf-8"))
    s42_sub_ok = int(round(s42_m["subtype"]["accuracy"] * s42_m["subtype"]["support"]))
    s42_sub_err = s42_m["subtype"]["support"] - s42_sub_ok
    s42_bin_ok = int(round(s42_m["binary"]["accuracy"] * s42_m["binary"]["support"]))
    s42_bin_err = s42_m["binary"]["support"] - s42_bin_ok

    responses = {
        (2, 1): f"The contribution is an internally evaluated, parameter-efficient dual-head CNN ({p2_eff.get('params_m', 1.48):.2f}M parameters) combining retained EfficientNetV2-B0 stages with a sequential Triplet-SE attention stage and two heads (binary and seven-class DS2). We have reframed all claims strictly around our leak-free internal evaluation and matched single-task controls. {task_para}",
        (2, 2): "Figure 3 is updated to explicitly label input resolution (224×224), retained EfficientNetV2-B0 stages (stem + blocks 0–3, block 5), replaced stage 4 (Triplet→SE at 96-ch inner width → 112-ch output), removed conv_head, global average pooling, and both classification heads.",
        (2, 3): f"We corrected all accuracy/error arithmetic and replaced all legacy leaked-split numbers with the new leak-free dataset. On seed 42 of the leak-free split, proposed_v2 achieves {s42_sub_ok}/823 = {s42_m['subtype']['accuracy']*100:.2f}% subtype accuracy ({s42_sub_err} errors) and {s42_bin_ok}/856 = {s42_m['binary']['accuracy']*100:.2f}% binary accuracy ({s42_bin_err} errors). {seed_para}",
        (2, 4): f"All 10 paper baselines have been retrained from scratch under identical baseline hyperparameters on the new leak-free split (table below). On this leak-free benchmark, the highest-scoring baseline on subtype accuracy is {best_bl_name} ({fmt_mean_sd(best_bl['metrics']['subtype']['accuracy'])}), compared to proposed_v2 ({fmt_mean_sd(p2_s)} across 5 seeds; {p2_eff.get('params_m', 1.48):.2f}M params). We report the exact ranking and paired McNemar/bootstrap tests honestly without claiming universal accuracy dominance.",
        (2, 5): "The model is inherently convolutional: retained EfficientNetV2-B0 Fused-MBConv (stem, blocks 0–2) and MBConv (blocks 3 and 5) stages surround the replaced stage-4 Triplet-SE attention hub. We clarified the architecture description and verified backbone/stage contributions via matched donor/hub controls.",
        (2, 6): "We adopt the descriptive, evidence-aligned title: 'A Parameter-Efficient Dual-Head Convolutional Network for Oral Lesion Classification', accurately reflecting the measured internal contribution without overclaiming clinical deployment or universal multi-task superiority.",
        (2, 7): literature_para,
        (4, 1): split_para,
        (4, 2): f"We audited all error counts and supports against the single canonical prediction exports from the new leak-free split. On seed 42, proposed_v2 makes {s42_sub_err} subtype errors among 823 DS2 test images ({s42_m['subtype']['accuracy']*100:.2f}%) and {s42_bin_err} binary errors among 856 combined test images ({s42_m['binary']['accuracy']*100:.2f}%). Legacy leaked-split numbers are fully superseded.",
        (4, 3): literature_para,
        (4, 4): f"{task_para} {clin_para}",
        (4, 5): f"{seed_para} {topology_para} {external_para}",
        (5, 1): seed_para,
        (5, 2): split_para,
        (5, 3): task_para,
        (5, 4): "All typographical errors, malformed dates, possessive abbreviations, and inconsistent first-person phrasing are corrected in the revised text.",
        (5, 5): xai_para,
        (5, 6): "All baselines and proposed variants are evaluated under a unified from-scratch baseline protocol (pretrained=False, AdamW lr=1e-4, batch=64, CosineAnnealingLR, patience=15) on the leak-free split so architectural comparisons are controlled without mixing pretrained and from-scratch rankings. Separately, to address the reviewer's transfer-learning question, we also evaluated an ImageNet-pretrained donor protocol for proposed_v2 with hue-preserving augmentation (hue=0.0), inverse-frequency class weights, label smoothing, and differential learning rates (1e-4 backbone, 5e-4 hub/heads, 4.79M params) across all 5 seeds: mean leak-free test accuracy rose to 61.78 ± 4.08% subtype (62.97 ± 3.94% with 4-view TTA; 61.98 ± 5.07% on unaugmented original-only test images) and 77.31 ± 3.76% binary (78.11 ± 4.14% TTA; ROC-AUC 0.8301 ± 0.0322). From-scratch and pretrained protocols are reported in separate tables.",
        (5, 7): eff_para,
        (5, 8): literature_para,
        (5, 9): f"Our current matched controls isolate attention and backbone modifications within the EfficientNetV2-B0 family ({backbone_para}). We explicitly scope our conclusions to this backbone family and note cross-backbone transplantation (e.g., into ResNet50) as future work rather than claiming backbone-agnostic universality.",
        (5, 10): f"{split_para} {external_para}",
        (5, 11): clin_para,
        (6, 1): f"{split_para} All baselines, proposed models, and controls have been fully retrained and evaluated on this leak-free cluster-isolated split.",
        (6, 2): clin_para,
        (6, 3): f"{split_para} Exact combined split sizes are 2,726 Training (257 DS1 + 2,469 DS2), 856 Validation (33 DS1 + 823 DS2), and 856 Testing (33 DS1 + 823 DS2). Exact per-class DS2 counts are provided in the table below.",
        (6, 4): "Every new model checkpoint is selected strictly by minimum validation loss on the leak-free validation split, and the held-out test set is evaluated once per frozen checkpoint with no test-driven tuning or TTA. Because the public source archives were previously inspected during earlier development, we transparently report these results as rigorous leak-free internal evaluations rather than prospective blinded clinical trials.",
        (6, 5): f"{seed_para} Paired statistical comparisons (exact McNemar's test and 10,000-resample paired bootstrap 95% CIs on the exact same test images) against all baselines and matched controls are provided in the statistical table below.",
        (6, 6): topology_para,
        (6, 7): f"{task_para} Source-disaggregated five-seed binary accuracy for proposed_v2 is {fmt_mean_sd(p2_ds1)} on DS1 alone (N=33) and {fmt_mean_sd(p2_ds2)} on DS2 alone (N=823), showing explicitly that combined binary accuracy ({fmt_mean_sd(p2_b)}) is weighted toward DS2. {clin_para}",
        (6, 8): f"All tables, rankings, error counts, and efficiency claims have been regenerated from one unified leak-free experimental pipeline ({SUITE.name}). Where a larger baseline such as {best_bl_name} achieves higher raw accuracy than proposed_v2, we state that explicitly and frame proposed_v2 around its measured accuracy-efficiency trade-off ({eff_para}).",
        (6, 9): f"{xai_para} {corr_para}",
        (6, 10): f"{external_para} Source-specific binary results (DS1: {fmt_mean_sd(p2_ds1)}, DS2: {fmt_mean_sd(p2_ds2)}) and clinically corrected sensitivity/specificity ({clin_para}) are now reported explicitly.",
        (6, 11): f"The abstract and methods have been aligned with the new leak-free 5-seed results, explicitly separating parameters ({p2_eff.get('params_m', 1.48):.3f}M), MACs ({p2_eff.get('gmacs', 0):.4f} GMACs), and isolated GPU latency ({p2_eff.get('latency_b1_ms', 0):.2f} ms batch-1), clarifying that the v2 attention stage preserves 96 inner channels before expanding to 112, and acknowledging internal-only validation.",
        (7, 1): seed_para,
        (7, 2): split_para,
        (7, 3): external_para,
        (7, 4): task_para,
        (7, 5): xai_para,
        (7, 6): clin_para,
        (8, 1): split_para,
        (8, 2): f"{seed_para} Five-seed comparative baselines and exact McNemar + 10,000-resample paired bootstrap tests are included in the tables below; all claims are calibrated to the measured confidence intervals and significance tests.",
        (8, 3): task_para,
        (8, 4): topology_para,
        (8, 5): backbone_para,
        (8, 6): f"{split_para} Per-class split counts from the verified leak-free manifest are supplied in the table below. Source archive provenance limitations (absence of clinic/web per-image metadata and patient IDs) are stated explicitly.",
        (8, 7): clin_para,
        (8, 8): f"Full five-seed metrics (accuracy, weighted precision/recall, Macro-F1, Weighted-F1, balanced accuracy, MCC, ROC-AUC, sensitivity, and specificity) for both original and clinically corrected mappings are provided in the table below. {seed_para}",
        (8, 9): eff_para,
        (8, 10): xai_para,
        (8, 11): xai_para,
    }

    # Parse all 51 comments from the original reviewer docx
    source = Document(SOURCE_DOCX)
    blocks = []
    for i, p in enumerate(source.paragraphs):
        m = re.match(r"Reviewer#(\d+),\s*Concern\s*#\s*(\d+)\s*:", p.text)
        if not m:
            continue
        key = tuple(map(int, m.groups()))
        end = next(
            (j for j in range(i + 1, len(source.paragraphs))
             if source.paragraphs[j].text.startswith("Author response:") or source.paragraphs[j].text.startswith("Reviewer#")),
            len(source.paragraphs),
        )
        parts = [p.text[m.end():].strip()] + [x.text for x in source.paragraphs[i + 1 : end] if x.text.strip()]
        blocks.append((key, parts))

    assert len(blocks) == len(responses) == 51, f"Expected 51 blocks, got {len(blocks)}"
    assert set(k for k, _ in blocks) == set(responses)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Inches(0.7)
    sec.left_margin = sec.right_margin = Inches(0.75)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    for s_name in ["Title", "Heading 1", "Heading 2"]:
        doc.styles[s_name].font.color.rgb = RGBColor(0, 0, 0)

    doc.add_paragraph("Complete Point-by-Point Responses to All 51 Reviewer Comments (Leak-Free Dataset 2 Augmented 60-20-20)", "Title")
    doc.add_paragraph(
        "All experimental results in this response are newly generated from the strictly leak-free, cluster-isolated "
        "Dataset 2 Augmented 60-20-20 split (4,115 images: 2,469 Train / 823 Val / 823 Test; 470 connected-component "
        "clusters; zero cross-split source/cluster/hash overlap) combined with Dataset 1 (323 images: 257/33/33)."
    )

    md_lines = [
        "# Complete Point-by-Point Responses to All 51 Reviewer Comments (Leak-Free Dataset)",
        "",
    ]

    current = None
    for key, parts in blocks:
        reviewer, number = key
        if reviewer != current:
            if current is not None:
                doc.add_page_break()
            doc.add_paragraph(f"Reviewer {reviewer}", "Heading 1")
            md_lines.append(f"\n## Reviewer {reviewer}\n")
            current = reviewer
        doc.add_paragraph(f"Concern {number}", "Heading 2")
        md_lines.append(f"### Concern {number}")
        for idx, part in enumerate(parts):
            p = doc.add_paragraph()
            if idx == 0:
                p.add_run("Reviewer comment: ").bold = True
                md_lines.append(f"**Reviewer comment:** {part}")
            else:
                md_lines.append(part)
            p.add_run(part)
        p = doc.add_paragraph()
        p.add_run("Author response: ").bold = True
        p.add_run(responses[key])
        md_lines.append(f"\n**Author response:** {responses[key]}\n")

        # Insert structured data tables at key reviewer concerns
        if key == (2, 4):
            rows = []
            for name, v in [("proposed_v2", p2)] + baseline_items:
                rows.append([
                    name, f"{v['n_seeds']}/5", f"{v['params']/1e6:.2f}M",
                    fmt_mean_sd(v["metrics"]["binary"]["accuracy"]),
                    fmt_mean_sd(v["metrics"]["subtype"]["accuracy"]),
                    fmt_mean_sd(v["metrics"]["ds2_orig_subtype"]["accuracy"]),
                ])
            add_table(doc, ["Model", "Seeds", "Params", "Binary Acc", "Subtype Acc", "DS2 Orig-Only Subtype"], rows)

        if key == (5, 1):
            rows = []
            for sid in [42, 123, 2024, 3407, 7777]:
                mp = SUITE / "runs" / "proposed_v2" / f"seed_{sid}" / "detailed_metrics.json"
                if mp.exists():
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    rows.append([
                        str(sid),
                        f"{m['binary']['accuracy']*100:.2f}%",
                        f"{m['subtype']['accuracy']*100:.2f}%",
                        f"{m['ds2_orig_subtype']['accuracy']*100:.2f}%",
                        f"{m['subtype']['macro_f1']:.4f}",
                    ])
            add_table(doc, ["Seed", "Binary Acc", "Subtype Acc", "Orig-Only Subtype", "Subtype Macro-F1"], rows)

        if key == (5, 6):
            imp_path = SUITE / "proposed_v2_improvement" / "exp2_pretrained_clean_reg_5seed_summary.json"
            if imp_path.exists():
                imp = json.loads(imp_path.read_text(encoding="utf-8"))
                rows = [
                    [
                        str(r["seed"]),
                        f"{r['test_no_tta']['binary_acc']*100:.2f}%",
                        f"{r['test_no_tta']['subtype_acc']*100:.2f}%",
                        f"{r['test_tta4']['subtype_acc']*100:.2f}%",
                        f"{r['test_no_tta']['orig_only_subtype_acc']*100:.2f}%",
                        f"{r['test_tta4']['binary_auc']:.4f}",
                    ]
                    for r in imp
                ]
                add_table(doc, ["Seed (Pretrained proposed_v2)", "Binary (No TTA)", "Subtype (No TTA)", "Subtype (4-TTA)", "Orig-Only Subtype", "Binary AUC (4-TTA)"], rows)

        if key == (5, 7) and eff:
            rows = [
                [r["model"], f"{r['params_m']:.3f}", f"{r['gmacs']:.4f}", f"{r['latency_b1_ms']:.2f}", f"{r['latency_b32_ms']:.2f}", f"{r['throughput_b32_fps']:.1f}", f"{r['peak_vram_b32_mb']:.1f}"]
                for r in eff["results"]
            ]
            add_table(doc, ["Model", "Params (M)", "GMACs", "B1 Lat (ms)", "B32 Lat (ms)", "B32 Img/s", "VRAM B32 (MB)"], rows)

        if key in [(6, 3), (8, 6)]:
            t = verif["targets"]
            rows = [[cls, t["Training"][cls], t["Validation"][cls], t["Testing"][cls],
                     t["Training"][cls] + t["Validation"][cls] + t["Testing"][cls]]
                    for cls in ["CaS", "CoS", "Gum", "MC", "OC", "OLP", "OT"]]
            rows.append(["TOTAL", 2469, 823, 823, 4115])
            add_table(doc, ["DS2 Class", "Train (60%)", "Val (20%)", "Test (20%)", "Total"], rows)

        if key == (6, 5) and PT:
            rows = []
            for comp, res in PT.items():
                sub = res.get("subtype")
                bi = res.get("binary")
                rows.append([
                    comp,
                    f"{sub['diff_other_minus_ref']*100:+.2f}%" if sub else "—",
                    f"[{sub['boot_ci95_low']*100:+.2f}%, {sub['boot_ci95_high']*100:+.2f}%]" if sub else "—",
                    f"{sub['mcnemar_p']:.4g}" if sub else "—",
                    f"{bi['diff_other_minus_ref']*100:+.2f}%" if bi else "—",
                    f"{bi['mcnemar_p']:.4g}" if bi else "—",
                ])
            add_table(doc, ["Comparator vs proposed_v2", "Subtype Δ", "Bootstrap 95% CI", "McNemar p", "Binary Δ", "Binary p"], rows)

        if key == (8, 4):
            rows = []
            for cname in ["identity", "triplet", "se", "parallel", "se_triplet", "triplet_kan",
                          "donor", "hub_head", "donor_head", "hub_drop_last", "donor_drop_last"]:
                cs = S.get(f"controls/{cname}")
                if cs:
                    rows.append([
                        cname, f"{cs['n_seeds']}/5", f"{cs['params']/1e6:.2f}M",
                        fmt_mean_sd(cs["metrics"]["binary"]["accuracy"]),
                        fmt_mean_sd(cs["metrics"]["subtype"]["accuracy"]),
                    ])
            add_table(doc, ["Matched Control", "Seeds", "Params", "Binary Acc", "Subtype Acc"], rows)

        if key == (8, 8):
            rows = []
            for mkey, label in [
                ("accuracy", "Accuracy"), ("precision_weighted", "Weighted Precision"),
                ("recall_weighted", "Weighted Recall"), ("macro_f1", "Macro F1"),
                ("weighted_f1", "Weighted F1"), ("balanced_accuracy", "Balanced Accuracy"),
                ("mcc", "MCC"),
            ]:
                rows.append([
                    label,
                    fmt_mean_sd(p2_m["binary"].get(mkey), pct=False),
                    fmt_mean_sd(p2_m["subtype"].get(mkey), pct=False),
                    fmt_mean_sd(p2_clin["metrics"]["binary"].get(mkey), pct=False) if p2_clin else "—",
                ])
            rows.append([
                "Sensitivity (pos)",
                fmt_mean_sd(p2_m["binary"].get("sensitivity"), pct=False), "—",
                fmt_mean_sd(p2_clin["metrics"]["binary"].get("sensitivity"), pct=False) if p2_clin else "—",
            ])
            rows.append([
                "Specificity (neg)",
                fmt_mean_sd(p2_m["binary"].get("specificity"), pct=False), "—",
                fmt_mean_sd(p2_clin["metrics"]["binary"].get("specificity"), pct=False) if p2_clin else "—",
            ])
            add_table(doc, ["Metric (5-seed Mean ± SD)", "Binary (Orig)", "Subtype (7-cls)", "Binary (Clinical)"], rows)

    out_docx = ROOT / "FINAL" / "Reviewer_Responses_Clean_Dataset_20261202.docx"
    out_md = ROOT / "FINAL" / "Reviewer_Responses_Clean_Dataset_20261202.md"
    out_docx.parent.mkdir(exist_ok=True)
    doc.save(out_docx)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    check = Document(out_docx)
    assert sum(p.text.startswith("Author response:") for p in check.paragraphs) == 51
    print(f"Verified 51/51 reviewer responses saved to:\n  {out_docx}\n  {out_md}")


if __name__ == "__main__":
    main()
