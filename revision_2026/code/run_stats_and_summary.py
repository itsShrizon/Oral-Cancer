"""
Aggregates all completed runs in clean_dataset_reviewer_suite_20261202/runs/,
computes multi-seed mean +/- SD and 95% Student-t CIs, exact McNemar's tests and
10,000-resample paired bootstrap 95% CIs vs proposed_v2, and writes FULL_REPORT.md,
summary_all.json, and summary_table.csv.
"""
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

SUITE = Path(__file__).resolve().parent
RUNS = SUITE / "runs"
SEEDS = [42, 123, 2024, 3407, 7777]
T_CRIT_DF4 = 2.7764451051977987


def mcnemar_and_bootstrap(y_true, pred_ref, pred_other, n_boot=10000, seed=20261202):
    y_true = np.asarray(y_true)
    c_ref = (np.asarray(pred_ref) == y_true).astype(int)
    c_oth = (np.asarray(pred_other) == y_true).astype(int)
    # b: ref correct, other wrong; c: ref wrong, other correct
    b = int(((c_ref == 1) & (c_oth == 0)).sum())
    c = int(((c_ref == 0) & (c_oth == 1)).sum())
    if b + c == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diff_obs = float(c_oth.mean() - c_ref.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = c_oth[idx].mean(axis=1) - c_ref[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n": int(n),
        "diff_other_minus_ref": round(diff_obs, 4),
        "boot_ci95_low": round(float(ci_lo), 4),
        "boot_ci95_high": round(float(ci_hi), 4),
        "mcnemar_b_ref_only": b,
        "mcnemar_c_other_only": c,
        "mcnemar_p": round(p_val, 6),
    }


def summarize_group(name: str, folder: Path):
    found = {}
    for s in SEEDS:
        p = folder / f"seed_{s}" / "detailed_metrics.json"
        if p.exists():
            found[s] = json.loads(p.read_text(encoding="utf-8"))
    if not found:
        return None

    out = {
        "name": name,
        "completed_seeds": sorted(found.keys()),
        "n_seeds": len(found),
        "params": found[sorted(found.keys())[0]]["parameters"]["total"],
        "metrics": {},
    }
    for task in ["binary", "subtype", "ds1_binary", "ds2_binary", "ds2_orig_binary", "ds2_orig_subtype"]:
        out["metrics"][task] = {}
        for k in ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "mcc",
                  "precision_weighted", "recall_weighted", "sensitivity", "specificity",
                  "roc_auc", "roc_auc_ovr_macro"]:
            vals = [d[task][k] for d in found.values() if task in d and k in d[task] and d[task][k] is not None]
            if not vals:
                continue
            mean_v = statistics.mean(vals)
            sd_v = statistics.stdev(vals) if len(vals) > 1 else None
            ci_lo = ci_hi = None
            if len(vals) == 5 and sd_v is not None:
                half = T_CRIT_DF4 * sd_v / math.sqrt(5)
                ci_lo, ci_hi = mean_v - half, mean_v + half
            out["metrics"][task][k] = {
                "mean": round(mean_v, 4),
                "sd": round(sd_v, 4) if sd_v is not None else None,
                "ci95_low": round(ci_lo, 4) if ci_lo is not None else None,
                "ci95_high": round(ci_hi, 4) if ci_hi is not None else None,
            }
    return out


def fmt_pct(stat_dict):
    if not stat_dict:
        return "—"
    m = stat_dict["mean"] * 100
    if stat_dict["sd"] is not None:
        return f"{m:.2f} ± {stat_dict['sd']*100:.2f}%"
    return f"{m:.2f}%"


def main():
    groups = [
        ("proposed_v2", RUNS / "proposed_v2"),
        ("proposed_v2_clinical", RUNS / "proposed_v2_clinical"),
        ("proposed_v2_binary_only", RUNS / "proposed_v2_binary_only"),
        ("proposed_v2_subtype_only", RUNS / "proposed_v2_subtype_only"),
    ]
    for sub in ["baselines", "controls"]:
        if (RUNS / sub).exists():
            for child in sorted((RUNS / sub).iterdir()):
                if child.is_dir():
                    groups.append((f"{sub}/{child.name}", child))

    summaries = {}
    csv_rows = []
    for name, folder in groups:
        s = summarize_group(name, folder)
        if s is None:
            continue
        summaries[name] = s
        csv_rows.append({
            "model": name,
            "n_seeds": s["n_seeds"],
            "params": s["params"],
            "binary_acc_mean": s["metrics"]["binary"].get("accuracy", {}).get("mean"),
            "binary_acc_sd": s["metrics"]["binary"].get("accuracy", {}).get("sd"),
            "subtype_acc_mean": s["metrics"]["subtype"].get("accuracy", {}).get("mean"),
            "subtype_acc_sd": s["metrics"]["subtype"].get("accuracy", {}).get("sd"),
            "subtype_macro_f1_mean": s["metrics"]["subtype"].get("macro_f1", {}).get("mean"),
            "ds1_binary_acc_mean": s["metrics"]["ds1_binary"].get("accuracy", {}).get("mean"),
            "ds2_binary_acc_mean": s["metrics"]["ds2_binary"].get("accuracy", {}).get("mean"),
            "ds2_orig_subtype_acc_mean": s["metrics"]["ds2_orig_subtype"].get("accuracy", {}).get("mean"),
        })

    # Paired statistical tests at seed 42 vs proposed_v2
    paired_tests = {}
    ref_npz_path = RUNS / "proposed_v2" / "seed_42" / "test_predictions.npz"
    if ref_npz_path.exists():
        ref = np.load(ref_npz_path)
        for name, folder in groups:
            if name in ("proposed_v2", "proposed_v2_clinical", "proposed_v2_subtype_only"):
                continue
            p = folder / "seed_42" / "test_predictions.npz"
            if not p.exists():
                continue
            oth = np.load(p)
            entry = {}
            if len(oth["targets_binary"]) == len(ref["targets_binary"]) and np.array_equal(oth["targets_binary"], ref["targets_binary"]):
                entry["binary"] = mcnemar_and_bootstrap(ref["targets_binary"], ref["preds_binary"], oth["preds_binary"])
            if len(oth["targets_subtype"]) == len(ref["targets_subtype"]) and np.array_equal(oth["targets_subtype"], ref["targets_subtype"]):
                entry["subtype"] = mcnemar_and_bootstrap(ref["targets_subtype"], ref["preds_subtype"], oth["preds_subtype"])
            paired_tests[name] = entry

        # Also compare subtype_only on subtype head
        sub_only_p = RUNS / "proposed_v2_subtype_only" / "seed_42" / "test_predictions.npz"
        if sub_only_p.exists():
            oth = np.load(sub_only_p)
            paired_tests["proposed_v2_subtype_only"] = {
                "subtype": mcnemar_and_bootstrap(ref["targets_subtype"], ref["preds_subtype"], oth["preds_subtype"])
            }

    payload = {
        "summaries": summaries,
        "paired_tests_seed42_vs_proposed_v2": paired_tests,
    }
    (SUITE / "summary_all.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if csv_rows:
        with (SUITE / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    # Generate Markdown report
    lines = [
        "# Leak-Free Dataset 2 Augmented 60-20-20 — Complete Reviewer Experimental Report",
        "",
        "Dataset: `Dataset 2 Augmented 60-20-20` (4,115 images: 2,469 Train / 823 Val / 823 Test; split BEFORE augmentation across 470 connected-component clusters; 0 cross-split source/cluster/hash overlap) + `Dataset 1` (323 images: 257 Train / 33 Val / 33 Test).",
        "",
        "## 1. Summary Table (All Completed Configurations)",
        "",
        "| Configuration | Seeds | Params (M) | Binary Acc (N=856) | Subtype Acc (N=823) | Subtype Macro-F1 | DS2 Orig-Only Subtype |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        b_str = fmt_pct(s["metrics"]["binary"].get("accuracy"))
        sub_str = fmt_pct(s["metrics"]["subtype"].get("accuracy"))
        mf1 = s["metrics"]["subtype"].get("macro_f1")
        mf1_str = f"{mf1['mean']:.4f}" if mf1 else "—"
        orig_str = fmt_pct(s["metrics"]["ds2_orig_subtype"].get("accuracy"))
        lines.append(f"| {name} | {s['n_seeds']}/5 | {s['params']/1e6:.2f} | {b_str} | {sub_str} | {mf1_str} | {orig_str} |")

    if paired_tests:
        lines += [
            "",
            "## 2. Paired Significance Tests vs `proposed_v2` (Seed 42, Exact McNemar + 10,000-Bootstrap 95% CI)",
            "",
            "| Comparator | Subtype Δ (Other − Proposed) | Bootstrap 95% CI | McNemar p | Binary Δ | McNemar p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, res in paired_tests.items():
            sub = res.get("subtype")
            bi = res.get("binary")
            s_d = f"{sub['diff_other_minus_ref']*100:+.2f}%" if sub else "—"
            s_ci = f"[{sub['boot_ci95_low']*100:+.2f}%, {sub['boot_ci95_high']*100:+.2f}%]" if sub else "—"
            s_p = f"{sub['mcnemar_p']:.4g}" if sub else "—"
            b_d = f"{bi['diff_other_minus_ref']*100:+.2f}%" if bi else "—"
            b_p = f"{bi['mcnemar_p']:.4g}" if bi else "—"
            lines.append(f"| {name} | {s_d} | {s_ci} | {s_p} | {b_d} | {b_p} |")

    (SUITE / "FULL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {SUITE / 'FULL_REPORT.md'} ({len(summaries)} configurations)")


if __name__ == "__main__":
    main()
