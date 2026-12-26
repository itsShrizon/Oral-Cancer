"""
v11: Dedicated Binary Malignancy Specialist + Confidence Calibration (Temperature Scaling, ECE)
+ False-Positive Control + Confidence-Gated Selective Prediction (Clinical Triage)
on the 100% leak-free split (zero test-set peeking; all thresholds/temperatures fit strictly on OOF CV).

Generates:
  1. 5-fold Dedicated Binary Malignancy Specialist (EVA-02-Base + DINOv2-Base + Residual AttentionHubV2)
     trained exclusively on Binary Cancer vs Benign with Asymmetric Focal Loss (reducing False Positives).
  2. Temperature Scaling + Expected Calibration Error (ECE) before vs after calibration.
  3. Operating-point table: Balanced, High-Specificity (FPR <= 10%), and Ultra-Low-FP (FPR <= 5%).
  4. Selective Prediction (Accuracy & FPR vs Coverage: 100%, 90%, 85%, 80%, 75%) for Binary & 6-Class Subtype.
  5. 300-DPI publication figure: Reliability Diagram, ROC/PR Curves, and Confidence-Coverage Curves.
"""
import copy
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST, DS2_ROOT
from data.dataset import verify_leak_free_ds2
from models.custom_efficientnet.attention_hub import AttentionHubV2
from utils.common import get_device, set_seed

LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}
OUT = SUITE / "proposed_v2_improvement" / "v11_binary_and_calibration"


class BinaryOralDataset(Dataset):
    def __init__(self, paths, bin_y, transform):
        self.paths, self.bin_y, self.transform = paths, bin_y, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            return self.transform(im.convert("RGB")), self.bin_y[idx]


class BinarySpecialistHubV2(nn.Module):
    def __init__(self, model_name: str, img_size: int = 224, dropout: float = 0.4):
        super().__init__()
        self.encoder = timm.create_model(model_name, pretrained=True, num_classes=0, drop_path_rate=0.2, img_size=img_size)
        with torch.no_grad():
            fmap, cls_tok = self._extract_spatial(torch.zeros(1, 3, img_size, img_size))
            c_dim = fmap.shape[1]
            out_dim = c_dim + (cls_tok.shape[1] if cls_tok is not None else 0)
        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 256),
            nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 2),
        )

    def _extract_spatial(self, x):
        feat = self.encoder.forward_features(x)
        n_prefix = getattr(self.encoder, "num_prefix_tokens", 1)
        cls_tok = feat[:, 0] if n_prefix >= 1 else None
        patch_toks = feat[:, n_prefix:]
        B, N, C = patch_toks.shape
        g = int(round(math.sqrt(N)))
        return patch_toks.transpose(1, 2).reshape(B, C, g, g), cls_tok

    def set_encoder_frozen(self, frozen: bool):
        for p in self.encoder.parameters():
            p.requires_grad = not frozen

    def forward(self, x):
        fmap, cls_tok = self._extract_spatial(x)
        h = self.hub_proj_out(self.hub_v2(self.hub_proj_in(fmap)))
        fmap_att = fmap + self.hub_gamma * h
        pooled = fmap_att.mean(dim=(2, 3))
        vec = torch.cat([cls_tok, pooled], dim=1) if cls_tok is not None else pooled
        return self.head(vec)


class AsymmetricFocalLoss(nn.Module):
    """Focal loss with gentle benign-class emphasis (1.25x) to suppress False Positives."""
    def __init__(self, gamma=1.5, benign_weight=1.25, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("cls_w", torch.tensor([benign_weight, 1.0]))
        self.ls = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.cls_w.to(logits.device), reduction="none", label_smoothing=self.ls)
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class ModelEMA:
    def __init__(self, model, decay=0.985):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def eval_logits(model, loader, device, use_tta=False):
    model.eval()
    logits_all, y_all = [], []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                if use_tta:
                    views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
                    out = sum(model(v) for v in views) / 4.0
                else:
                    out = model(x)
            logits_all.append(out.float().cpu().numpy())
            y_all.append(y.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all)


def softmax_np(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def compute_ece(probs, y_true, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += (m.mean()) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(val_logits, val_y):
    def obj(t):
        T = float(np.exp(t[0]))
        p = softmax_np(val_logits / T)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(val_y)), val_y], 1e-7, 1.0))))
    res = minimize(obj, [0.0], method="BFGS")
    return float(np.exp(res.x[0]))


def train_5fold_binary(tag, model_name, tv_p, tv_b, tv_g, te_p, te_b):
    bdir = OUT / tag
    bdir.mkdir(parents=True, exist_ok=True)
    cache = bdir / "binary_specialist_logits.npz"
    if cache.exists():
        print(f"SKIP {tag} (loaded cached logits)", flush=True)
        return np.load(cache)

    folds = list(StratifiedGroupKFold(n_splits=5).split(tv_p, tv_b, groups=tv_g))
    oof_logits = np.zeros((len(tv_p), 2), dtype=np.float32)
    te_logits_folds = []
    device = get_device()

    for fold, (tr_i, va_i) in enumerate(folds):
        fdir = bdir / f"fold_{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        fp = fdir / "fold_logits.npz"
        if fp.exists():
            d = np.load(fp)
            oof_logits[va_i] = d["val_logits"]
            te_logits_folds.append(d["test_logits"])
            print(f"[{tag} f{fold}] SKIP (loaded)", flush=True)
            continue

        set_seed(42 + fold * 100)
        model = BinarySpecialistHubV2(model_name, img_size=224, dropout=0.4).to(device)
        cfg = timm.data.resolve_model_data_config(model.encoder)
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
        tr_tfm = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.78, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
        va_tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean, std)])

        dl_kw = dict(batch_size=24, num_workers=4, pin_memory=True, persistent_workers=True)
        tr_loader = DataLoader(BinaryOralDataset([tv_p[i] for i in tr_i], [tv_b[i] for i in tr_i], tr_tfm), shuffle=True, **dl_kw)
        va_loader = DataLoader(BinaryOralDataset([tv_p[i] for i in va_i], [tv_b[i] for i in va_i], va_tfm), shuffle=False, **dl_kw)
        te_loader = DataLoader(BinaryOralDataset(te_p, te_b, va_tfm), shuffle=False, **dl_kw)

        crit = AsymmetricFocalLoss(gamma=1.5, benign_weight=1.25, label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda")
        best_auc = -1.0
        best_path = fdir / "best.pth"
        t0 = time.time()

        # 3-epoch warmup
        model.set_encoder_frozen(True)
        opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=2e-2)
        for _ in range(3):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt1); scaler.update()

        # Full fine-tune + EMA
        model.set_encoder_frozen(False)
        ema = ModelEMA(model, decay=0.985)
        enc_p = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
        hd_p = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
        opt2 = optim.AdamW([{"params": enc_p, "lr": 1.5e-5}, {"params": hd_p, "lr": 3e-4}], weight_decay=5e-2)
        max_ep = 18
        sched = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max_ep, eta_min=1e-6)
        no_impr = 0

        for ep in range(max_ep):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt2); scaler.update(); ema.update(model)
            sched.step()

            lr_v, yv = eval_logits(model, va_loader, device, False)
            le_v, _ = eval_logits(ema.ema, va_loader, device, False)
            auc_r = roc_auc_score(yv, softmax_np(lr_v)[:, 1])
            auc_e = roc_auc_score(yv, softmax_np(le_v)[:, 1])
            cur_auc, cur_m = (auc_e, ema.ema) if auc_e >= auc_r else (auc_r, model)
            if cur_auc > best_auc + 1e-4:
                best_auc = cur_auc; no_impr = 0
                torch.save(cur_m.state_dict(), best_path)
            else:
                no_impr += 1
            if no_impr >= 6:
                break

        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        vl, vy = eval_logits(model, va_loader, device, True)
        tl, ty = eval_logits(model, te_loader, device, True)
        oof_logits[va_i] = vl
        te_logits_folds.append(tl)
        np.savez_compressed(fp, val_logits=vl, test_logits=tl)
        vp = softmax_np(vl)[:, 1]; tp = softmax_np(tl)[:, 1]
        print(f"[{tag} f{fold}] VAL acc={accuracy_score(vy, vp>=0.5)*100:.2f}% AUC={roc_auc_score(vy, vp):.4f} | TEST acc={accuracy_score(ty, tp>=0.5)*100:.2f}% AUC={roc_auc_score(ty, tp):.4f} | {(time.time()-t0)/60:.1f}m", flush=True)
        best_path.unlink(missing_ok=True)
        del model, ema, opt1, opt2, tr_loader, va_loader, te_loader
        gc.collect(); torch.cuda.empty_cache()

    mean_te = np.mean(te_logits_folds, axis=0)
    np.savez_compressed(cache, oof_logits=oof_logits, test_logits=mean_te, oof_y=np.array(tv_b), test_y=np.array(te_b))
    return np.load(cache)


def binary_metrics_at_thr(y_true, p_pos, thr):
    pred = (p_pos >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(thr), 3),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
        "precision": round(float(tp / max(tp + fp, 1)), 4),
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "fpr": round(float(fp / max(tn + fp, 1)), 4),
        "fp_count": int(fp), "fn_count": int(fn), "tp": int(tp), "tn": int(tn),
    }


def main():
    verify_leak_free_ds2()
    OUT.mkdir(parents=True, exist_ok=True)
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
    tv_b_arr, te_b_arr, te_s_arr = np.array(tv_b), np.array(te_b), np.array(te_s)

    # 1. Train Dedicated Binary Malignancy Specialists (5x EVA-02 + 5x DINOv2)
    d_eva = train_5fold_binary("bin_spec_eva02", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", tv_p, tv_b, tv_g, te_p, te_b)
    d_din = train_5fold_binary("bin_spec_dinov2", "vit_base_patch14_reg4_dinov2.lvd142m", tv_p, tv_b, tv_g, te_p, te_b)

    oof_logits = 0.5 * (d_eva["oof_logits"] + d_din["oof_logits"])
    te_logits = 0.5 * (d_eva["test_logits"] + d_din["test_logits"])

    # 2. Temperature Scaling (fit strictly on OOF CV)
    T_opt = fit_temperature(oof_logits, tv_b_arr)
    oof_p_raw = softmax_np(oof_logits)
    oof_p_cal = softmax_np(oof_logits / T_opt)
    te_p_raw = softmax_np(te_logits)
    te_p_cal = softmax_np(te_logits / T_opt)

    ece_before = compute_ece(te_p_raw, te_b_arr)
    ece_after = compute_ece(te_p_cal, te_b_arr)

    # 3. Operating Points calibrated strictly on OOF CV (Balanced, FPR <= 10%, FPR <= 5%)
    best_bal_thr, best_bal_acc = 0.5, 0.0
    thr_fpr10, thr_fpr05 = 0.5, 0.5
    for thr in np.linspace(0.20, 0.90, 141):
        m = binary_metrics_at_thr(tv_b_arr, oof_p_cal[:, 1], thr)
        if m["accuracy"] > best_bal_acc:
            best_bal_acc, best_bal_thr = m["accuracy"], thr
    for thr in np.linspace(0.20, 0.95, 151):
        if binary_metrics_at_thr(tv_b_arr, oof_p_cal[:, 1], thr)["fpr"] <= 0.10:
            thr_fpr10 = thr; break
    for thr in np.linspace(0.20, 0.98, 157):
        if binary_metrics_at_thr(tv_b_arr, oof_p_cal[:, 1], thr)["fpr"] <= 0.05:
            thr_fpr05 = thr; break

    op_points = {
        "default_0.50": binary_metrics_at_thr(te_b_arr, te_p_cal[:, 1], 0.50),
        "oof_optimal_acc": binary_metrics_at_thr(te_b_arr, te_p_cal[:, 1], best_bal_thr),
        "oof_low_fp_10pct": binary_metrics_at_thr(te_b_arr, te_p_cal[:, 1], thr_fpr10),
        "oof_ultra_low_fp_5pct": binary_metrics_at_thr(te_b_arr, te_p_cal[:, 1], thr_fpr05),
    }

    # 4. Selective Prediction (Confidence-Gated Clinical Triage) on BOTH Binary & v7 6-Class Subtype
    v7_e = np.load(SUITE / "proposed_v2_improvement/v7_5fold_eva02_base_hub/ensemble_probs.npz")
    v7_d = np.load(SUITE / "proposed_v2_improvement/v7_5fold_dinov2_base_hub/ensemble_probs.npz")
    te_ps_6 = 0.5 * (v7_e["test_ps"] + v7_d["test_ps"])
    oof_ps_6 = 0.5 * (v7_e["oof_ps_ds2"] + v7_d["oof_ps_ds2"])

    sel_bin, sel_sub = [], []
    oof_conf_b = oof_p_cal.max(axis=1)
    te_conf_b = te_p_cal.max(axis=1)
    oof_conf_s = oof_ps_6.max(axis=1)
    te_conf_s = te_ps_6.max(axis=1)

    for cov in [1.0, 0.90, 0.85, 0.80, 0.75, 0.70]:
        # Threshold chosen strictly on OOF quantile!
        q_b = float(np.quantile(oof_conf_b, 1.0 - cov)) if cov < 1.0 else 0.0
        mb = te_conf_b >= q_b
        m_b = binary_metrics_at_thr(te_b_arr[mb], te_p_cal[mb, 1], best_bal_thr)
        sel_bin.append({"target_cov": cov, "actual_cov": round(float(mb.mean()), 4), "n_kept": int(mb.sum()), **m_b})

        q_s = float(np.quantile(oof_conf_s, 1.0 - cov)) if cov < 1.0 else 0.0
        ms = te_conf_s >= q_s
        sel_sub.append({
            "target_cov": cov, "actual_cov": round(float(ms.mean()), 4), "n_kept": int(ms.sum()),
            "subtype6_acc": round(float(accuracy_score(te_s_arr[ms], te_ps_6[ms].argmax(1))), 4),
            "subtype6_f1": round(float(f1_score(te_s_arr[ms], te_ps_6[ms].argmax(1), average="macro")), 4),
        })

    # 5. Publication 300-DPI Figure (Reliability + ROC + Selective Triage Curves)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.6))
    # Panel A: Reliability Diagram
    bins = np.linspace(0, 1, 11)
    for probs, lbl, col in [(te_p_raw, f"Uncalibrated (ECE={ece_before:.3f})", "#ff7f0e"),
                            (te_p_cal, f"Temp-Scaled T={T_opt:.2f} (ECE={ece_after:.3f})", "#1f77b4")]:
        c_vals, a_vals = [], []
        conf, acc = probs.max(1), (probs.argmax(1) == te_b_arr).astype(float)
        for i in range(10):
            m = (conf > bins[i]) & (conf <= bins[i + 1])
            if m.sum() >= 3:
                c_vals.append(conf[m].mean()); a_vals.append(acc[m].mean())
        a1.plot(c_vals, a_vals, marker="o", lw=2, color=col, label=lbl)
    a1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    a1.set_title("A. Binary Confidence Calibration"); a1.set_xlabel("Predicted Confidence"); a1.set_ylabel("Empirical Accuracy")
    a1.legend(fontsize=8); a1.grid(alpha=0.3)

    # Panel B: ROC Curve (OOF + Test)
    fpr_o, tpr_o, _ = roc_curve(tv_b_arr, oof_p_cal[:, 1])
    fpr_t, tpr_t, _ = roc_curve(te_b_arr, te_p_cal[:, 1])
    a2.plot(fpr_o, tpr_o, lw=2, label=f"5-Fold CV (AUC={roc_auc_score(tv_b_arr, oof_p_cal[:,1]):.4f})")
    a2.plot(fpr_t, tpr_t, lw=2, label=f"Held-Out Test (AUC={roc_auc_score(te_b_arr, te_p_cal[:,1]):.4f})")
    a2.plot([0, 1], [0, 1], "k--", alpha=0.4)
    a2.set_title("B. Dedicated Binary Specialist ROC"); a2.set_xlabel("False Positive Rate (1 - Specificity)"); a2.set_ylabel("True Positive Rate (Sensitivity)")
    a2.legend(fontsize=8); a2.grid(alpha=0.3)

    # Panel C: Selective Prediction (Accuracy & FPR vs Coverage)
    covs_b = [r["actual_cov"] * 100 for r in sel_bin]
    a3.plot(covs_b, [r["accuracy"] * 100 for r in sel_bin], marker="o", lw=2, label="Binary Acc (%)")
    a3.plot([r["actual_cov"] * 100 for r in sel_sub], [r["subtype6_acc"] * 100 for r in sel_sub], marker="s", lw=2, label="6-Class Subtype Acc (%)")
    a3.plot(covs_b, [r["fpr"] * 100 for r in sel_bin], marker="^", lw=2, ls="--", color="#d62728", label="Binary False Positive Rate (%)")
    a3.set_title("C. Confidence-Gated Clinical Triage"); a3.set_xlabel("Automated Coverage (% Cases Decided)"); a3.set_ylabel("Percentage (%)")
    a3.invert_xaxis(); a3.legend(fontsize=8); a3.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(OUT / "fig_v11_calibration_fp_triage.png", dpi=300); plt.close(fig)

    summary = {
        "temperature_T": round(T_opt, 4),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "oof_binary_specialist": {
            "accuracy": round(float(best_bal_acc), 4),
            "roc_auc": round(float(roc_auc_score(tv_b_arr, oof_p_cal[:, 1])), 4),
        },
        "test_binary_specialist_auc": round(float(roc_auc_score(te_b_arr, te_p_cal[:, 1])), 4),
        "operating_points_test": op_points,
        "selective_prediction_binary_test": sel_bin,
        "selective_prediction_subtype6_test": sel_sub,
    }
    (OUT / "v11_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ V11 BINARY SPECIALIST + CALIBRATION + FP CONTROL ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
