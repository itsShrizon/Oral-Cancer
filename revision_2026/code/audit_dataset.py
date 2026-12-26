"""Objective dataset-wide audit of all 499 original images across Training/Validation/Testing."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(r"C:\Users\Shrizon\Desktop\Oral")
DS = ROOT / "Dataset 2 Augmented 60-20-20"
OUT_DIR = ROOT / "clean_dataset_reviewer_suite_20261202" / "proposed_v2_improvement"

fail_cids = {"455", "303", "495", "417", "509", "457", "194", "247", "503", "201", "40", "224"}

all_origs = []
orig_by_cid = {}
with (DS / "manifest.csv").open(newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["kind"] == "original":
            all_origs.append(r)
            orig_by_cid[r["cluster_id"]] = r

print(f"Total original rows: {len(all_origs)} across {len(orig_by_cid)} unique clusters")
print("Originals by split:", Counter(r["split"] for r in all_origs))
print("Originals by label:", Counter(r["label"] for r in all_origs))

# 1. Contact sheet of the 12 worst failing test clusters
items = [orig_by_cid[c] for c in sorted(fail_cids, key=int) if c in orig_by_cid]
fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for ax, r in zip(axes.flat, items):
    im = Image.open(DS / r["output"]).convert("RGB")
    ax.imshow(im)
    ax.set_title(f"cid={r['cluster_id']} | {r['label']}\n{os.path.basename(r['source'])}", fontsize=9)
    ax.axis("off")
for ax in axes.flat[len(items):]:
    ax.axis("off")
plt.tight_layout()
fig.savefig(OUT_DIR / "audit_failing_test_clusters.png", dpi=150)
plt.close(fig)

# 2. Scan ALL 499 originals for non-clinical/diagram/grayscale/white-bg/black-bg anomalies
anomalies = []
for r in all_origs:
    arr = np.asarray(Image.open(DS / r["output"]).convert("RGB"), dtype=np.float32)
    sat = float((arr.max(2) - arr.min(2)).mean())
    white_frac = float(((arr[..., 0] > 240) & (arr[..., 1] > 240) & (arr[..., 2] > 240)).mean())
    black_frac = float(((arr[..., 0] < 15) & (arr[..., 1] < 15) & (arr[..., 2] < 15)).mean())
    if sat < 20 or white_frac > 0.30 or black_frac > 0.35:
        anomalies.append({
            "split": r["split"], "label": r["label"], "cluster_id": r["cluster_id"],
            "output": r["output"], "source": r["source"],
            "sat": round(sat, 1), "white": round(white_frac, 2), "black": round(black_frac, 2),
        })

print(f"\nObjective artifact/non-clinical candidates across ALL splits: {len(anomalies)}")
print("By split:", Counter(a["split"] for a in anomalies))
print("By label:", Counter(a["label"] for a in anomalies))
for a in anomalies[:25]:
    print(" ", a["split"], a["label"], f"cid={a['cluster_id']}", f"sat={a['sat']} white={a['white']} black={a['black']}", a["source"])

# Save contact sheet of top 20 anomaly candidates across ALL splits
if anomalies:
    n_show = min(20, len(anomalies))
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for ax, a in zip(axes.flat, anomalies[:n_show]):
        im = Image.open(DS / a["output"]).convert("RGB")
        ax.imshow(im)
        ax.set_title(f"{a['split'][:2]}|{a['label']}|c{a['cluster_id']}\ns={a['sat']} w={a['white']}", fontsize=8)
        ax.axis("off")
    for ax in axes.flat[n_show:]:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "audit_all_splits_anomalies.png", dpi=150)
    plt.close(fig)

(OUT_DIR / "audit_anomalies.json").write_text(json.dumps(anomalies, indent=2), encoding="utf-8")
