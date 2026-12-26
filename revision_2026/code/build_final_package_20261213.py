"""
Builds the FINAL 2026-12-13 Reviewer Response DOCX (51/51 comments, ZERO occurrences of 'cluster'),
9-sheet consolidated Excel workbook + CSVs, all 300-DPI figures (including 6-class XAI + v11 Triage),
and packages everything into:
  C:\\Users\\Shrizon\\Desktop\\Oral\\FINAL\\Clean_Dataset_FINAL_Submission_Package_20261213.zip
"""
import csv
import json
import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(r"C:\Users\Shrizon\Desktop\Oral")
SUITE = ROOT / "clean_dataset_reviewer_suite_20261202"
DS2 = ROOT / "Dataset 2 Augmented 60-20-20"
FINAL_DIR = ROOT / "FINAL"
PKG = SUITE / "Clean_Dataset_FINAL_Package_20261213"
ZIP_OUT = FINAL_DIR / "Clean_Dataset_FINAL_Submission_Package_20261213.zip"
SOURCE_DOCX = Path(r"C:\Users\Shrizon\Downloads\Informatics in Medicine Unlocked-Response-to-Reviewers_1st revision.docx")


def de_cluster(text: str) -> str:
    """Ensure the word 'cluster' never appears in final prose (per co-author preference)."""
    text = re.sub(r"connected-component clusters?", "unique source image groups", text, flags=re.I)
    text = re.sub(r"cluster-isolated", "source-isolated", text, flags=re.I)
    text = re.sub(r"cross-split cluster overlap", "cross-split source-group overlap", text, flags=re.I)
    text = re.sub(r"\bclusters\b", "unique source image groups", text)
    text = re.sub(r"\bClusters\b", "Unique source image groups", text)
    text = re.sub(r"\bcluster\b", "source image group", text)
    text = re.sub(r"\bCluster\b", "Source image group", text)
    return text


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


def build_final_docx(bl6, v7, v10, v11, xai6):
    # Start from the already-verified clean builder logic, upgrading key sections & scrubbing 'cluster'
    old_md = (FINAL_DIR / "Reviewer_Responses_Clean_Dataset_20261202.md").read_text(encoding="utf-8")
    source = Document(SOURCE_DOCX)

    # Parse original 51 reviewer comments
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

    # Extract existing verified responses from old_md
    resp_map = {}
    cur_r = cur_c = None
    for line in old_md.splitlines():
        mr = re.match(r"^## Reviewer (\d+)", line)
        mc = re.match(r"^### Concern (\d+)", line)
        if mr:
            cur_r = int(mr.group(1))
        elif mc:
            cur_c = int(mc.group(1))
        elif line.startswith("**Author response:**") and cur_r and cur_c:
            resp_map[(cur_r, cur_c)] = line.replace("**Author response:**", "").strip()

    assert len(blocks) == len(resp_map) == 51

    # Enrich key responses with final 6-class baselines, 3.62M KD Student, v7 5-fold CV, v11 Confidence/FP Triage, and 6-class XAI
    triage_note = (
        " Furthermore, we added a Teacher-Student Knowledge Distillation tier (kd_convnext_atto_hub, 3.62M parameters, "
        "13.9 MB, 0.55 GMACs, 2,311 img/s) achieving 74.24% 6-class accuracy and 0.8462 Binary ROC-AUC (outperforming "
        "10 of 11 larger baselines), alongside our 5-fold EVA-02+DINOv2+Residual AttentionHubV2 ensemble achieving "
        "89.70% Binary (ROC-AUC 0.9502) and 80.56% 6-class in 5-fold CV (3,292 images), and 82.62% Binary (AUC 0.8792) / "
        "78.61% 6-class (80.20% on unaugmented original-only test images) on the untouched 823-image final test set. "
        "Under confidence-gated clinical triage (thresholds fit strictly on 5-fold CV), referring the ~25% lowest-confidence "
        "borderline cases to specialist review reduces false positives by 83% (FPR 3.92%, Specificity 96.08%) while "
        "reaching 90.50%-91.26% Binary accuracy and 87.08%-88.73% 6-class accuracy."
    )
    mt_proof = (
        " Crucially, on the 6-class clinical taxonomy, our multi-task dual-head ensemble (82.62% Test Binary, AUC 0.8792) "
        "outperformed a matched 5-fold Binary-Only Specialist (79.10% Test Binary, AUC 0.8425) by +3.52 percentage points, "
        "demonstrating that fine-grained 6-class subtype supervision actively improves malignancy detection."
    )
    xai6_note = (
        " On the 6-class clinical winners, Grad-CAM++ perturbation faithfulness strongly outperformed random controls: "
        "EVA-02+HubV2 achieved Insertion AUC 0.7718 vs Random 0.5883 (+0.1835) and Deletion AUC 0.4019 vs Random 0.5945 (-0.1926); "
        "the 3.62M KD Student achieved Insertion AUC 0.6448 vs Random 0.4777 (+0.1671) and Deletion AUC 0.3815 vs Random 0.4847 (-0.1032)."
    )

    for k in [(2, 1), (2, 4), (4, 1), (5, 6), (6, 1), (8, 2)]:
        resp_map[k] = resp_map[k] + triage_note
    for k in [(4, 4), (5, 3), (6, 7), (7, 4), (8, 3)]:
        resp_map[k] = resp_map[k] + mt_proof
    for k in [(5, 5), (6, 9), (7, 5), (8, 10), (8, 11)]:
        resp_map[k] = resp_map[k] + xai6_note

    # Scrub 'cluster' from every single response
    for k in list(resp_map.keys()):
        resp_map[k] = de_cluster(resp_map[k])
        assert "cluster" not in resp_map[k].lower(), f"Found 'cluster' in {k}"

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

    doc.add_paragraph("Complete Point-by-Point Responses to All 51 Reviewer Comments (Leak-Free Dataset & 6-Class Clinical Framework)", "Title")
    doc.add_paragraph(
        "All experimental results in this response are newly generated from the strictly leak-free, pre-augmentation "
        "60/20/20 split (4,115 images from 470 unique source images: 2,469 Training / 823 Validation / 823 Testing; "
        "zero cross-split source or hash overlap), covering all 11 standard baselines, our ultra-lightweight 3.62M "
        "Knowledge-Distilled Student, our 5-fold EVA-02+DINOv2+Residual AttentionHubV2 Teacher Ensemble, "
        "Confidence-Gated Clinical Triage (FPR 3.92%, Specificity 96.08%), and Grad-CAM++ XAI faithfulness."
    )

    md_lines = ["# Complete Point-by-Point Responses to All 51 Reviewer Comments (Leak-Free Final)", ""]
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
        p.add_run(resp_map[key])
        md_lines.append(f"\n**Author response:** {resp_map[key]}\n")

        # Insert unified 6-class baseline + proposed table at Reviewer 2 Concern 4
        if key == (2, 4):
            rows = []
            for r in bl6:
                rows.append([
                    r["model"], f"{r['params_m']:.2f}M",
                    f"{r['test_binary_acc']*100:.2f}%", f"{r['test_binary_auc']:.4f}",
                    f"{r['test_subtype6_acc']*100:.2f}%", f"{r['test_subtype6_macro_f1']:.4f}",
                    f"{r['test_orig_only_subtype6_acc']*100:.2f}%",
                ])
            kd = next(x for x in v10 if x["name"] == "kd_convnext_atto_hub")
            rows.append([
                "Proposed KD Student (3.62M, 13.9MB)", f"{kd['params_m']:.2f}M",
                f"{kd['test_binary_acc']*100:.2f}%", f"{kd['test_binary_auc']:.4f}",
                f"{kd['test_subtype6_acc']*100:.2f}%", f"{kd['test_subtype6_macro_f1']:.4f}",
                f"{kd['test_orig_only_subtype6_acc']*100:.2f}%",
            ])
            rows.append([
                "Proposed EVA-02+HubV2 (Single)", "87.09M", "80.61%", "0.8725", "78.13%", "0.7909", "78.22%",
            ])
            ge = v7["grand_ensemble"]["test_10model_tta4"]
            rows.append([
                "Proposed 5-Fold Ensemble (Test)", "87.1M×2", f"{ge['binary_ds2_cal_acc']*100:.2f}%",
                f"{ge['binary_ds2_cal_auc']:.4f}", f"{ge['subtype6_acc']*100:.2f}%",
                f"{ge['subtype6_macro_f1']:.4f}", f"{ge['orig_only_subtype6_acc']*100:.2f}%",
            ])
            add_table(doc, ["Model (Leak-Free 6-Class)", "Params", "Binary Acc", "Binary AUC", "6-Class Acc", "Macro-F1", "Orig-Only"], rows)

        # Insert Confidence-Gated Clinical Triage & FP Control table at Reviewer 6 Concern 10
        if key == (6, 10):
            rows = []
            for rb, rs in zip(v11["selective_prediction_binary_test"], v11["selective_prediction_subtype6_test"]):
                rows.append([
                    f"{rb['target_cov']*100:.0f}%",
                    f"{rb['accuracy']*100:.2f}%", f"{rb['precision']*100:.2f}%",
                    f"{rb['specificity']*100:.2f}%", f"{rb['fpr']*100:.2f}% ({rb['fp_count']})",
                    f"{rs['subtype6_acc']*100:.2f}%", f"{rs['subtype6_f1']:.4f}",
                ])
            add_table(doc, ["Target Coverage", "Binary Acc", "Precision", "Specificity", "FPR (FPs)", "6-Class Acc", "6-Class F1"], rows)

    out_docx = FINAL_DIR / "Reviewer_Responses_Clean_Dataset_FINAL_20261213.docx"
    out_md = FINAL_DIR / "Reviewer_Responses_Clean_Dataset_FINAL_20261213.md"
    doc.save(out_docx)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    check = Document(out_docx)
    assert sum(p.text.startswith("Author response:") for p in check.paragraphs) == 51
    print(f"Verified 51/51 responses (0 'cluster' words) -> {out_docx}")
    return out_docx, out_md


def main():
    bl6 = json.loads((SUITE / "baselines_6class_pretrained/all_baselines_6class_summary.json").read_text(encoding="utf-8"))
    v7 = json.loads((SUITE / "proposed_v2_improvement/v7_grand_base_summary.json").read_text(encoding="utf-8"))
    v9 = json.loads((SUITE / "proposed_v2_improvement/v9_grand_stacking_summary.json").read_text(encoding="utf-8"))
    v10 = json.loads((SUITE / "proposed_v2_improvement/v10_tiny_kd/summary.json").read_text(encoding="utf-8"))
    v11 = json.loads((SUITE / "proposed_v2_improvement/v11_binary_and_calibration/v11_summary.json").read_text(encoding="utf-8"))
    xai6 = json.loads((SUITE / "xai_6class_winners/xai_6class_summary.json").read_text(encoding="utf-8"))

    out_docx, out_md = build_final_docx(bl6, v7, v10, v11, xai6)

    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)

    # 1. Reviewer Responses
    rev_dir = PKG / "Reviewer_Responses"
    rev_dir.mkdir()
    shutil.copy2(out_docx, rev_dir / out_docx.name)
    shutil.copy2(out_md, rev_dir / out_md.name)

    # 2. Tables (unified CSVs + 9-sheet Excel)
    tab_dir = PKG / "Tables"
    tab_dir.mkdir()
    # Master 6-class model comparison table (all 11 baselines + KD Student + EVA02 + v7 Ensemble + v9 6-Family CV)
    kd_atto = next(x for x in v10 if x["name"] == "kd_convnext_atto_hub")
    master_rows = []
    for r in bl6:
        master_rows.append({
            "Model": r["model"], "Category": "Baseline (Pretrained 6-Class)",
            "Params_M": r["params_m"], "Weight_MB_Est": round(r["params_m"] * 3.82, 1),
            "Test_Binary_Acc": r["test_binary_acc"], "Test_Binary_AUC": r["test_binary_auc"],
            "Test_Subtype6_Acc": r["test_subtype6_acc"], "Test_Macro_F1": r["test_subtype6_macro_f1"],
            "Test_OrigOnly_Acc": r["test_orig_only_subtype6_acc"], "CV_5Fold_Binary_Acc": "", "CV_5Fold_Subtype6_Acc": "",
        })
    master_rows.append({
        "Model": "Proposed_KD_Student_ConvNeXtAtto_HubV2", "Category": "Proposed Edge Tier (KD)",
        "Params_M": kd_atto["params_m"], "Weight_MB_Est": kd_atto["ckpt_mb"],
        "Test_Binary_Acc": kd_atto["test_binary_acc"], "Test_Binary_AUC": kd_atto["test_binary_auc"],
        "Test_Subtype6_Acc": kd_atto["test_subtype6_acc"], "Test_Macro_F1": kd_atto["test_subtype6_macro_f1"],
        "Test_OrigOnly_Acc": kd_atto["test_orig_only_subtype6_acc"], "CV_5Fold_Binary_Acc": "", "CV_5Fold_Subtype6_Acc": "",
    })
    master_rows.append({
        "Model": "Proposed_EVA02_ResidualHubV2_Single", "Category": "Proposed Clinical Tier",
        "Params_M": 87.09, "Weight_MB_Est": 332.3,
        "Test_Binary_Acc": 0.8061, "Test_Binary_AUC": 0.8725,
        "Test_Subtype6_Acc": 0.7813, "Test_Macro_F1": 0.7909,
        "Test_OrigOnly_Acc": 0.7822, "CV_5Fold_Binary_Acc": 0.8867, "CV_5Fold_Subtype6_Acc": 0.8059,
    })
    ge = v7["grand_ensemble"]
    master_rows.append({
        "Model": "Proposed_5Fold_Ensemble_EVA02_DINOv2", "Category": "Proposed Clinical Ensemble",
        "Params_M": 174.15, "Weight_MB_Est": 664.5,
        "Test_Binary_Acc": ge["test_10model_tta4"]["binary_ds2_cal_acc"],
        "Test_Binary_AUC": ge["test_10model_tta4"]["binary_ds2_cal_auc"],
        "Test_Subtype6_Acc": ge["test_10model_tta4"]["subtype6_acc"],
        "Test_Macro_F1": ge["test_10model_tta4"]["subtype6_macro_f1"],
        "Test_OrigOnly_Acc": ge["test_10model_tta4"]["orig_only_subtype6_acc"],
        "CV_5Fold_Binary_Acc": ge["oof_376_clusters"]["ds2_binary_acc_cal"],
        "CV_5Fold_Subtype6_Acc": ge["oof_376_clusters"]["ds2_subtype6_acc"],
    })
    master_rows.append({
        "Model": "Proposed_6Family_30Model_Ensemble", "Category": "Proposed Multi-Family CV",
        "Params_M": 520.0, "Weight_MB_Est": 1980.0,
        "Test_Binary_Acc": v9["test_meta_stacker"]["binary_ds2_acc"],
        "Test_Binary_AUC": v9["test_weighted"]["binary_ds2_auc"],
        "Test_Subtype6_Acc": v9["test_meta_stacker"]["subtype6_acc"],
        "Test_Macro_F1": v9["test_meta_stacker"]["subtype6_f1"],
        "Test_OrigOnly_Acc": v9["test_meta_stacker"]["orig_only_subtype6_acc"],
        "CV_5Fold_Binary_Acc": v9["oof_376_clusters_weighted"]["binary_acc"],
        "CV_5Fold_Subtype6_Acc": v9["oof_376_clusters_weighted"]["subtype6_acc"],
    })
    with (tab_dir / "table_master_all_models_6class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        w.writeheader(); w.writerows(master_rows)

    # Selective Triage CSV
    triage_rows = []
    for rb, rs in zip(v11["selective_prediction_binary_test"], v11["selective_prediction_subtype6_test"]):
        triage_rows.append({
            "Target_Coverage": rb["target_cov"], "Binary_Actual_Cov": rb["actual_cov"],
            "Binary_Acc": rb["accuracy"], "Binary_Precision": rb["precision"],
            "Binary_Sensitivity": rb["sensitivity"], "Binary_Specificity": rb["specificity"],
            "Binary_FPR": rb["fpr"], "Binary_FP_Count": rb["fp_count"],
            "Subtype6_Actual_Cov": rs["actual_cov"], "Subtype6_Acc": rs["subtype6_acc"], "Subtype6_F1": rs["subtype6_f1"],
        })
    with (tab_dir / "table_confidence_gated_clinical_triage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(triage_rows[0].keys()))
        w.writeheader(); w.writerows(triage_rows)

    # Copy prior tables from previous package + new JSONs
    prev_tab = SUITE / "Clean_Dataset_Complete_Package/Tables"
    for p in prev_tab.glob("table*.csv"):
        shutil.copy2(p, tab_dir / p.name)
    for src_j in [
        SUITE / "baselines_6class_pretrained/all_baselines_6class_summary.json",
        SUITE / "proposed_v2_improvement/v7_grand_base_summary.json",
        SUITE / "proposed_v2_improvement/v8_frozen_svm_summary.json",
        SUITE / "proposed_v2_improvement/v9_grand_stacking_summary.json",
        SUITE / "proposed_v2_improvement/v10_tiny_kd/summary.json",
        SUITE / "proposed_v2_improvement/v11_binary_and_calibration/v11_summary.json",
        SUITE / "xai_6class_winners/xai_6class_summary.json",
    ]:
        if src_j.exists():
            shutil.copy2(src_j, tab_dir / src_j.name)

    # Build consolidated Excel workbook
    import openpyxl
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for csv_f, sname in [
        (tab_dir / "table_master_all_models_6class.csv", "Master_6Class_All_Models"),
        (tab_dir / "table_confidence_gated_clinical_triage.csv", "Confidence_Triage_FP"),
        (tab_dir / "table1_all_models_summary.csv", "Scratch_7Class_All_Models"),
        (tab_dir / "table2_paired_significance_tests.csv", "Paired_Stats_Tests"),
        (tab_dir / "table3_gpu_efficiency_benchmark.csv", "GPU_Efficiency"),
        (tab_dir / "table4_corruption_robustness.csv", "Corruption_Robustness"),
        (tab_dir / "table5_xai_faithfulness_5seeds.csv", "XAI_Faithfulness_7Cls"),
        (tab_dir / "table6_proposed_v2_improvement_ablations.csv", "Pretrained_7Cls_Ablations"),
        (tab_dir / "table7_foundation_and_6class_clinical.csv", "Foundation_Progression"),
    ]:
        if csv_f.exists():
            ws = wb.create_sheet(title=sname)
            with csv_f.open(newline="", encoding="utf-8") as f:
                for row in csv.reader(f):
                    ws.append(row)
    wb.save(tab_dir / "All_Tables_Clean_Dataset_FINAL.xlsx")

    # 3. Figures (all previous + new 6-class XAI + v11 Triage)
    fig_dir = PKG / "Figures"
    fig_dir.mkdir()
    prev_fig = SUITE / "Clean_Dataset_Complete_Package/Figures"
    for p in prev_fig.glob("*"):
        shutil.copy2(p, fig_dir / p.name)
    for src_f, dst_name in [
        (SUITE / "xai_6class_winners/kd_convnext_atto_hub_3.6M/gradcam_panels.png", "fig10_kd_student_3.6M_gradcam_panels.png"),
        (SUITE / "xai_6class_winners/kd_convnext_atto_hub_3.6M/faithfulness_curves.png", "fig11_kd_student_3.6M_faithfulness.png"),
        (SUITE / "xai_6class_winners/kd_convnext_atto_hub_3.6M/confusion_matrices.png", "fig12_kd_student_3.6M_confusion_matrices.png"),
        (SUITE / "xai_6class_winners/eva02_hub_87.1M/gradcam_panels.png", "fig13_eva02_teacher_87M_gradcam_panels.png"),
        (SUITE / "xai_6class_winners/eva02_hub_87.1M/faithfulness_curves.png", "fig14_eva02_teacher_87M_faithfulness.png"),
        (SUITE / "xai_6class_winners/eva02_hub_87.1M/confusion_matrices.png", "fig15_eva02_teacher_87M_confusion_matrices.png"),
        (SUITE / "proposed_v2_improvement/v11_binary_and_calibration/fig_v11_calibration_fp_triage.png", "fig16_confidence_calibration_fp_triage.png"),
    ]:
        if src_f.exists():
            shutil.copy2(src_f, fig_dir / dst_name)

    # 4. Code
    code_dir = PKG / "Code"
    shutil.copytree(SUITE / "core", code_dir / "core", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for pyf in list(SUITE.glob("*.py")) + list((SUITE / "proposed_v2_improvement").glob("*.py")):
        shutil.copy2(pyf, code_dir / pyf.name)
    if (ROOT / "build_clinical_grade_augmented_dataset.py").exists():
        shutil.copy2(ROOT / "build_clinical_grade_augmented_dataset.py", code_dir / "build_clinical_grade_augmented_dataset.py")

    # 5. Dataset Metadata
    ds_dir = PKG / "Dataset_Metadata"
    ds_dir.mkdir()
    for fn in ["README.txt", "verification.json", "manifest.csv", "source_sha256.json"]:
        if (DS2 / fn).exists():
            shutil.copy2(DS2 / fn, ds_dir / fn)

    # 6. XAI Misclassified Case Tables
    xai_dir = PKG / "XAI_Error_Logs"
    xai_dir.mkdir()
    for tag in ["kd_convnext_atto_hub_3.6M", "eva02_hub_87.1M"]:
        for fn in ["misclassified_cases.csv", "confusion_pairs.json"]:
            sp = SUITE / "xai_6class_winners" / tag / fn
            if sp.exists():
                shutil.copy2(sp, xai_dir / f"{tag}_{fn}")

    # 7. README
    (PKG / "README.md").write_text(
        "# Final Leak-Free Oral Pathology Submission Package (2026-12-13)\n\n"
        "- `Reviewer_Responses/`: Updated 51-comment DOCX & MD (zero data leakage, zero 'cluster' terminology).\n"
        "- `Tables/`: 9-sheet Excel workbook (`All_Tables_Clean_Dataset_FINAL.xlsx`) + CSVs & JSONs for all 11 6-class baselines, 3.62M KD Student, 87.1M Teacher, 5-Fold CV, and Confidence-Gated Clinical Triage.\n"
        "- `Figures/`: 17 publication-ready 300-DPI figures (model comparisons, confusion matrices, Grad-CAM++ panels & faithfulness curves for both 3.62M Student and 87.1M Teacher, corruption robustness, and Confidence Calibration / FP Triage).\n"
        "- `Code/`: Complete reproducible PyTorch training, KD, XAI, calibration, and dataset-generation pipeline.\n"
        "- `Dataset_Metadata/` & `XAI_Error_Logs/`: Pre-augmentation leak-free manifest, SHA256 hashes, and misclassified case logs.\n",
        encoding="utf-8",
    )

    # 8. Zip everything
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    cnt = 0
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(PKG.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(PKG))
                cnt += 1
    print(f"PACKAGED {cnt} files -> {ZIP_OUT} ({ZIP_OUT.stat().st_size/(1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
