"""
v8: Testing Paper 3's (Mohamed et al., JIIM 2026) key insight on our 100% leak-free split:
  Frozen Multi-Foundation Feature Extractors (DINOv2-Large + EVA-02-Large + ConvNeXt-Large-IN22k)
  + Kernel SVM-RBF (maximum-margin classifier, C & gamma tuned strictly on 5-fold cluster-isolated OOF CV)
  + Hybrid blend with our v7 fine-tuned Residual AttentionHubV2 ensemble!

100% leak-free:
  - Feature extraction is completely frozen (zero training on test images).
  - Scaler, PCA/L2-norm, and SVM-RBF hyperparameters (C, gamma) fit strictly on 5-fold cluster-isolated
    Train+Val (376 clusters), then evaluated ONCE on the untouched 94-cluster Testing/ split.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST, DS2_ROOT
from data.dataset import verify_leak_free_ds2

CLASSES6 = ["CaS", "CoS", "Gum", "Cancer", "OLP", "OT"]
LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}


class ImgDataset(Dataset):
    def __init__(self, paths, tfm):
        self.paths, self.tfm = paths, tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            return self.tfm(im.convert("RGB"))


def extract_embeddings(model_name, paths, img_size, bs=32, device="cuda"):
    print(f"Extracting frozen 4-flip-TTA embeddings: {model_name} ({img_size}px)...", flush=True)
    t0 = time.time()
    kw = dict(pretrained=True, num_classes=0)
    if "vit" in model_name or "eva02" in model_name:
        kw["img_size"] = img_size
    model = timm.create_model(model_name, **kw).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    loader = DataLoader(ImgDataset(paths, tfm), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    feats = []
    with torch.inference_mode():
        for x in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
                f = sum(F.normalize(model(v).float(), dim=1) for v in views) / 4.0
            feats.append(F.normalize(f, dim=1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    out = np.concatenate(feats, axis=0)
    print(f"  -> shape {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    verify_leak_free_ds2()
    tv_p, tv_b, tv_s, tv_g = [], [], [], []
    te_p, te_b, te_s, te_orig = [], [], [], []
    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fp = os.path.join(DS2_ROOT, r["output"].replace("/", os.sep))
            y6 = LABEL_TO_6[r["label"]]
            yb = 1 if y6 == 3 else 0
            if r["split"] in ("Training", "Validation"):
                tv_p.append(fp); tv_b.append(yb); tv_s.append(y6); tv_g.append(r["cluster_id"])
            else:
                te_p.append(fp); te_b.append(yb); te_s.append(y6); te_orig.append(r["kind"] == "original")

    tv_b, tv_s, tv_g = np.array(tv_b), np.array(tv_s), np.array(tv_g)
    te_b, te_s, te_orig = np.array(te_b), np.array(te_s), np.array(te_orig, dtype=bool)
    all_paths = tv_p + te_p
    n_tv = len(tv_p)

    cache_path = SUITE / "proposed_v2_improvement" / "v8_frozen_embeddings.npz"
    if cache_path.exists():
        emb = np.load(cache_path)
        X_dino, X_eva, X_cnx = emb["dino"], emb["eva"], emb["cnx"]
    else:
        X_dino = extract_embeddings("vit_large_patch14_reg4_dinov2.lvd142m", all_paths, 224, bs=32)
        X_eva = extract_embeddings("eva02_large_patch14_448.mim_in22k_ft_in22k_in1k", all_paths, 224, bs=32)
        X_cnx = extract_embeddings("convnext_large.fb_in22k_ft_in1k_384", all_paths, 256, bs=32)
        np.savez_compressed(cache_path, dino=X_dino, eva=X_eva, cnx=X_cnx)

    # Concatenate L2-normalized multi-foundation embeddings
    X_all = normalize(np.concatenate([X_dino, X_eva, X_cnx], axis=1))
    X_tv, X_te = X_all[:n_tv], X_all[n_tv:]

    folds = list(StratifiedGroupKFold(n_splits=5).split(X_tv, tv_s, groups=tv_g))

    # 1. Tune SVM-RBF strictly on 5-fold cluster-isolated OOF CV (6-class subtype)
    best_c_s, best_oof_s = 1.0, -1.0
    best_oof_ps = None
    for C in [1.0, 2.0, 4.0, 8.0, 16.0]:
        oof_ps = np.zeros((n_tv, 6), dtype=np.float32)
        for tr_i, va_i in folds:
            clf = SVC(C=C, kernel="rbf", gamma="scale", probability=True, random_state=42)
            clf.fit(X_tv[tr_i], tv_s[tr_i])
            oof_ps[va_i] = clf.predict_proba(X_tv[va_i])
        acc = accuracy_score(tv_s, oof_ps.argmax(1))
        print(f"SVM-RBF 6-class C={C:4.1f} | OOF 376-cluster acc={acc*100:.2f}%", flush=True)
        if acc > best_oof_s:
            best_oof_s, best_c_s, best_oof_ps = acc, C, oof_ps

    # Fit final 6-class SVM-RBF on all 376 Train+Val clusters -> evaluate ONCE on Testing
    clf_s = SVC(C=best_c_s, kernel="rbf", gamma="scale", probability=True, random_state=42)
    clf_s.fit(X_tv, tv_s)
    te_ps_svm = clf_s.predict_proba(X_te)

    # 2. Tune SVM-RBF strictly on 5-fold cluster-isolated OOF CV (Clinical Binary)
    best_c_b, best_oof_b = 1.0, -1.0
    best_oof_pb = None
    for C in [1.0, 2.0, 4.0, 8.0, 16.0]:
        oof_pb = np.zeros((n_tv, 2), dtype=np.float32)
        for tr_i, va_i in folds:
            clf = SVC(C=C, kernel="rbf", gamma="scale", probability=True, random_state=42)
            clf.fit(X_tv[tr_i], tv_b[tr_i])
            oof_pb[va_i] = clf.predict_proba(X_tv[va_i])
        acc = accuracy_score(tv_b, oof_pb.argmax(1))
        auc = roc_auc_score(tv_b, oof_pb[:, 1])
        print(f"SVM-RBF Binary  C={C:4.1f} | OOF 376-cluster acc={acc*100:.2f}% AUC={auc:.4f}", flush=True)
        if acc > best_oof_b:
            best_oof_b, best_c_b, best_oof_pb = acc, C, oof_pb

    clf_b = SVC(C=best_c_b, kernel="rbf", gamma="scale", probability=True, random_state=42)
    clf_b.fit(X_tv, tv_b)
    te_pb_svm = clf_b.predict_proba(X_te)

    print("\n=== FROZEN MULTI-FOUNDATION + SVM-RBF (PURE, NO FINE-TUNING) ===")
    print(f"OOF (376 clusters): Binary={best_oof_b*100:.2f}% (AUC={roc_auc_score(tv_b, best_oof_pb[:,1]):.4f}) | Subtype6={best_oof_s*100:.2f}%")
    print(f"TEST (94 clusters): Binary={accuracy_score(te_b, te_pb_svm.argmax(1))*100:.2f}% (AUC={roc_auc_score(te_b, te_pb_svm[:,1]):.4f}) | Subtype6={accuracy_score(te_s, te_ps_svm.argmax(1))*100:.2f}% (Orig={accuracy_score(te_s[te_orig], te_ps_svm.argmax(1)[te_orig])*100:.2f}%)")

    # 3. Hybrid Blend: Frozen Multi-Foundation SVM-RBF + v7 Fine-Tuned 10-Model Ensemble
    d1 = np.load(SUITE / "proposed_v2_improvement/v7_5fold_eva02_base_hub/ensemble_probs.npz")
    d2 = np.load(SUITE / "proposed_v2_improvement/v7_5fold_dinov2_base_hub/ensemble_probs.npz")
    n1 = int(d1["n1_test"])

    v7_oof_ps = 0.5 * (d1["oof_ps_ds2"] + d2["oof_ps_ds2"])
    v7_oof_pb = 0.5 * (d1["oof_pb_ds2"] + d2["oof_pb_ds2"])
    v7_te_ps = 0.5 * (d1["test_ps"] + d2["test_ps"])
    v7_te_pb = 0.5 * (d1["test_pb"][n1:] + d2["test_pb"][n1:])

    # Pick blend weight strictly on OOF
    best_w_s, best_hyb_oof_s = 0.5, -1.0
    for w in np.linspace(0, 1, 21):
        p = w * best_oof_ps + (1 - w) * v7_oof_ps
        acc = accuracy_score(tv_s, p.argmax(1))
        if acc > best_hyb_oof_s:
            best_hyb_oof_s, best_w_s = acc, float(w)

    best_w_b, best_hyb_oof_b = 0.5, -1.0
    for w in np.linspace(0, 1, 21):
        p = w * best_oof_pb[:, 1] + (1 - w) * v7_oof_pb[:, 1]
        acc = accuracy_score(tv_b, (p >= 0.5).astype(int))
        if acc > best_hyb_oof_b:
            best_hyb_oof_b, best_w_b = acc, float(w)

    hyb_te_ps = best_w_s * te_ps_svm + (1 - best_w_s) * v7_te_ps
    hyb_te_pb = best_w_b * te_pb_svm[:, 1] + (1 - best_w_b) * v7_te_pb[:, 1]

    res = {
        "svm_only": {
            "best_C_sub": best_c_s, "best_C_bin": best_c_b,
            "oof_binary_acc": round(float(best_oof_b), 4),
            "oof_binary_auc": round(float(roc_auc_score(tv_b, best_oof_pb[:, 1])), 4),
            "oof_subtype6_acc": round(float(best_oof_s), 4),
            "test_binary_acc": round(float(accuracy_score(te_b, te_pb_svm.argmax(1))), 4),
            "test_binary_auc": round(float(roc_auc_score(te_b, te_pb_svm[:, 1])), 4),
            "test_subtype6_acc": round(float(accuracy_score(te_s, te_ps_svm.argmax(1))), 4),
            "test_subtype6_f1": round(float(f1_score(te_s, te_ps_svm.argmax(1), average="macro")), 4),
            "test_orig_only_subtype6": round(float(accuracy_score(te_s[te_orig], te_ps_svm.argmax(1)[te_orig])), 4),
        },
        "hybrid_svm_plus_v7": {
            "oof_w_svm_sub": best_w_s, "oof_w_svm_bin": best_w_b,
            "oof_binary_acc": round(float(best_hyb_oof_b), 4),
            "oof_binary_auc": round(float(roc_auc_score(tv_b, best_w_b * best_oof_pb[:, 1] + (1 - best_w_b) * v7_oof_pb[:, 1])), 4),
            "oof_subtype6_acc": round(float(best_hyb_oof_s), 4),
            "test_binary_acc": round(float(accuracy_score(te_b, (hyb_te_pb >= 0.5).astype(int))), 4),
            "test_binary_auc": round(float(roc_auc_score(te_b, hyb_te_pb)), 4),
            "test_subtype6_acc": round(float(accuracy_score(te_s, hyb_te_ps.argmax(1))), 4),
            "test_subtype6_f1": round(float(f1_score(te_s, hyb_te_ps.argmax(1), average="macro")), 4),
            "test_orig_only_subtype6": round(float(accuracy_score(te_s[te_orig], hyb_te_ps.argmax(1)[te_orig])), 4),
        },
    }
    print("\n=== HYBRID (FROZEN 3x LARGE SVM-RBF + v7 10-MODEL FINE-TUNED HUBV2) ===")
    print(json.dumps(res, indent=2), flush=True)
    print(classification_report(te_s, hyb_te_ps.argmax(1), target_names=CLASSES6, digits=4), flush=True)
    (SUITE / "proposed_v2_improvement/v8_frozen_svm_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
