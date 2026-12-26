"""
Systematic Validation-driven Feature Engineering & Improvement Study for proposed_v2
on the strictly leak-free Dataset 2 Augmented 60-20-20 split.

Experiments (Seed 42 screening on Validation split; test evaluated ONCE on frozen best checkpoint):
  1. exp1_scratch_clinical_fe   : From-scratch proposed_v2 + 42-dim Clinical Color/Texture FE + GAP+GMP + LabelSmooth/ClassWeights/Mixup (no hue jitter)
  2. exp2_pretrained_clean_reg  : ImageNet-pretrained donor stages + AttentionHubV2 + no hue jitter + LabelSmooth/ClassWeights
  3. exp3_pretrained_clinical_fe: ImageNet-pretrained donor stages + AttentionHubV2 + 42-dim Clinical Color/Texture FE + GAP+GMP + LabelSmooth/ClassWeights/Mixup
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_CLASSES, DS2_MANIFEST, IMG_SIZE, NUM_SUBTYPES
from data.dataset import load_dataset1_split, load_dataset2_split, verify_leak_free_ds2
from models.custom_efficientnet import CustomEfficientNetV2
from utils.common import get_device, set_seed


# ---------------------------------------------------------------------------
# 1. Domain-Specific Clinical Oral Pathology Feature Extractor (42-dim)
# ---------------------------------------------------------------------------
def extract_clinical_features(pil_img: Image.Image) -> np.ndarray:
    """
    Extracts 42 interpretable oral mucosal pathology features from a 224x224 RGB image:
      - RGB global mean & std (6)
      - CIELAB global mean, std, 10th/90th percentiles (12) -> erythema (a*), keratin/plaque (b*), luminance (L*)
      - HSV global mean & std (6) -> mucosal saturation & hue distribution
      - Erythema & Redness-to-Background indices: R/(G+B+eps), (R-G)/(R+G+eps) mean/std (4)
      - Center-vs-Border contrast in LAB (6): lesion center (inner 50%) minus outer ring mean & abs diff
      - Texture descriptors (8): Laplacian variance (sharpness/ulcer border), Sobel gradient mean/std/p90,
        local L-channel contrast std, high-keratin pixel fraction (L>180 & S<60), high-erythema pixel fraction (a*>150),
        dark-necrotic pixel fraction (L<70)
    """
    rgb = np.asarray(pil_img.resize((224, 224)), dtype=np.uint8)
    rgb_f = rgb.astype(np.float32) / 255.0

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    feats = []
    # RGB mean, std (6)
    feats.extend(rgb_f.mean(axis=(0, 1)).tolist())
    feats.extend(rgb_f.std(axis=(0, 1)).tolist())

    # LAB mean, std, p10, p90 scaled to [0, 1] (12)
    lab_n = lab / 255.0
    feats.extend(lab_n.mean(axis=(0, 1)).tolist())
    feats.extend(lab_n.std(axis=(0, 1)).tolist())
    feats.extend(np.percentile(lab_n, 10, axis=(0, 1)).tolist())
    feats.extend(np.percentile(lab_n, 90, axis=(0, 1)).tolist())

    # HSV mean, std scaled (6)
    hsv_n = hsv / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    feats.extend(hsv_n.mean(axis=(0, 1)).tolist())
    feats.extend(hsv_n.std(axis=(0, 1)).tolist())

    # Clinical erythema / vascularity indices (4)
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    ery1 = r / (g + b + 1e-4)
    ery2 = (r - g) / (r + g + 1e-4)
    feats.extend([float(ery1.mean()), float(ery1.std()), float(ery2.mean()), float(ery2.std())])

    # Center (inner 50%) vs outer border ring in LAB (6)
    center = lab_n[56:168, 56:168, :]
    mask_outer = np.ones((224, 224), dtype=bool)
    mask_outer[56:168, 56:168] = False
    outer = lab_n[mask_outer]
    c_mean = center.mean(axis=(0, 1))
    o_mean = outer.mean(axis=0)
    feats.extend((c_mean - o_mean).tolist())
    feats.extend(np.abs(c_mean - o_mean).tolist())

    # Mucosal texture & lesion-area fractions (8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    local_blur = cv2.GaussianBlur(lab_n[..., 0], (15, 15), 0)
    local_contrast = float(np.std(lab_n[..., 0] - local_blur))

    keratin_frac = float(((lab[..., 0] > 180) & (hsv[..., 1] < 60)).mean())
    erythema_frac = float((lab[..., 1] > 150).mean())
    dark_frac = float((lab[..., 0] < 70).mean())

    feats.extend([
        min(lap_var * 10.0, 5.0),
        float(gmag.mean()),
        float(gmag.std()),
        float(np.percentile(gmag, 90)),
        local_contrast,
        keratin_frac,
        erythema_frac,
        dark_frac,
    ])
    return np.asarray(feats, dtype=np.float32)


class ClinicalOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, transform, use_clinical_fe=False, fe_mean=None, fe_std=None):
        self.paths = paths
        self.bin_y = bin_y
        self.sub_y = sub_y
        self.transform = transform
        self.use_clinical_fe = use_clinical_fe
        self.fe_mean = fe_mean
        self.fe_std = fe_std
        self.fe_cache = None
        if use_clinical_fe:
            feats = []
            for p in paths:
                with Image.open(p) as im:
                    feats.append(extract_clinical_features(im.convert("RGB")))
            self.fe_cache = np.stack(feats, axis=0)
            if self.fe_mean is not None and self.fe_std is not None:
                self.fe_cache = (self.fe_cache - self.fe_mean) / (self.fe_std + 1e-6)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        x = self.transform(img)
        fe = torch.from_numpy(self.fe_cache[idx]) if self.use_clinical_fe else torch.zeros(1)
        return x, fe, self.bin_y[idx], self.sub_y[idx]


# ---------------------------------------------------------------------------
# 2. Proposed_v2 + Optional GAP+GMP Pooling + Gated Clinical Feature Fusion
# ---------------------------------------------------------------------------
class ImprovedProposedV2(nn.Module):
    def __init__(self, pretrained=False, use_clinical_fe=False, fe_dim=42, use_gap_gmp=False, dropout=0.4):
        super().__init__()
        self.use_clinical_fe = use_clinical_fe
        self.use_gap_gmp = use_gap_gmp
        self.backbone = CustomEfficientNetV2(num_classes=0, pretrained=pretrained, hub_version="v2")
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        cnn_dim = 384 if use_gap_gmp else 192

        if use_clinical_fe:
            self.fe_encoder = nn.Sequential(
                nn.Linear(fe_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            fused_dim = cnn_dim + 64
            self.fusion_gate = nn.Sequential(
                nn.Linear(fused_dim, fused_dim),
                nn.Sigmoid(),
            )
        else:
            fused_dim = cnn_dim

        self.head_binary = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )
        self.head_subtype = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_SUBTYPES),
        )

    def forward_features(self, x):
        b = self.backbone
        x = b.stem(x)
        x = b.stage1(x)
        x = b.stage2(x)
        x = b.stage3(x)
        x = b.stage4(x)
        x = b.stage5(x)
        avg_f = b.flatten(b.pool(x))
        if self.use_gap_gmp:
            max_f = b.flatten(self.maxpool(x))
            return torch.cat([avg_f, max_f], dim=1)
        return avg_f

    def forward(self, x, fe=None):
        feat = self.forward_features(x)
        if self.use_clinical_fe and fe is not None:
            fe_emb = self.fe_encoder(fe)
            fused = torch.cat([feat, fe_emb], dim=1)
            feat = fused * self.fusion_gate(fused)
        return self.head_binary(feat), self.head_subtype(feat)


def get_transforms(preserve_color=True):
    if preserve_color:
        # Preserve diagnostic mucosal hue (no hue shift!); mild brightness/contrast only
        tr = transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.82, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
    else:
        tr = transforms.Compose([
            transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    va = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return tr, va


def load_orig_test_names():
    names = set()
    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "Testing" and r["kind"] == "original":
                names.add(os.path.basename(r["output"]))
    return names


def evaluate_loader(model, loader, device, use_tta=False):
    model.eval()
    pb_all, tb_all, ps_all, ts_all = [], [], [], []
    with torch.inference_mode():
        for x, fe, tb, ts in loader:
            x = x.to(device, non_blocking=True)
            fe = fe.to(device, non_blocking=True)
            if use_tta:
                views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
                prob_b = sum(F.softmax(model(v, fe)[0], dim=1) for v in views) / len(views)
                prob_s = sum(F.softmax(model(v, fe)[1], dim=1) for v in views) / len(views)
            else:
                ob, os_ = model(x, fe)
                prob_b = F.softmax(ob, dim=1)
                prob_s = F.softmax(os_, dim=1)
            pb_all.append(prob_b.cpu().numpy())
            tb_all.append(tb.numpy())
            mask = ts.numpy() != -1
            if mask.any():
                ps_all.append(prob_s.cpu().numpy()[mask])
                ts_all.append(ts.numpy()[mask])
    pb_all = np.concatenate(pb_all)
    tb_all = np.concatenate(tb_all)
    ps_all = np.concatenate(ps_all)
    ts_all = np.concatenate(ts_all)
    return pb_all, tb_all, ps_all, ts_all


def run_experiment(name, seed, pretrained, use_fe, use_gap_gmp, use_mixup, lr_bb, lr_head, clinical_mapping=False):
    out_dir = SUITE / "proposed_v2_improvement" / name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metrics.json").exists():
        print(f"SKIP {name}/seed_{seed} (already done)", flush=True)
        return json.loads((out_dir / "metrics.json").read_text())

    verify_leak_free_ds2()
    set_seed(seed)
    device = get_device()

    ds1_tr_p, ds1_tr_b, ds1_tr_s = load_dataset1_split("train")
    ds1_va_p, ds1_va_b, ds1_va_s = load_dataset1_split("val")
    ds1_te_p, ds1_te_b, ds1_te_s = load_dataset1_split("test")

    ds2_tr_p, ds2_tr_b, ds2_tr_s = load_dataset2_split("train", clinical_mapping=clinical_mapping)
    ds2_va_p, ds2_va_b, ds2_va_s = load_dataset2_split("val", clinical_mapping=clinical_mapping)
    ds2_te_p, ds2_te_b, ds2_te_s = load_dataset2_split("test", clinical_mapping=clinical_mapping)

    tr_p, tr_b, tr_s = ds1_tr_p + ds2_tr_p, ds1_tr_b + ds2_tr_b, ds1_tr_s + ds2_tr_s
    va_p, va_b, va_s = ds1_va_p + ds2_va_p, ds1_va_b + ds2_va_b, ds1_va_s + ds2_va_s
    te_p, te_b, te_s = ds1_te_p + ds2_te_p, ds1_te_b + ds2_te_b, ds1_te_s + ds2_te_s

    tr_tfm, va_tfm = get_transforms(preserve_color=True)

    # Fit clinical FE standardization strictly on Training set only (zero leakage!)
    fe_mean = fe_std = None
    tr_ds = ClinicalOralDataset(tr_p, tr_b, tr_s, tr_tfm, use_clinical_fe=use_fe)
    if use_fe:
        fe_mean = tr_ds.fe_cache.mean(axis=0)
        fe_std = tr_ds.fe_cache.std(axis=0)
        tr_ds.fe_cache = (tr_ds.fe_cache - fe_mean) / (fe_std + 1e-6)
    va_ds = ClinicalOralDataset(va_p, va_b, va_s, va_tfm, use_clinical_fe=use_fe, fe_mean=fe_mean, fe_std=fe_std)
    te_ds = ClinicalOralDataset(te_p, te_b, te_s, va_tfm, use_clinical_fe=use_fe, fe_mean=fe_mean, fe_std=fe_std)

    dl_kw = dict(batch_size=64, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(tr_ds, shuffle=True, **dl_kw)
    va_loader = DataLoader(va_ds, shuffle=False, **dl_kw)
    te_loader = DataLoader(te_ds, shuffle=False, **dl_kw)

    model = ImprovedProposedV2(
        pretrained=pretrained, use_clinical_fe=use_fe, use_gap_gmp=use_gap_gmp, dropout=0.4
    ).to(device)
    params_total = sum(p.numel() for p in model.parameters())

    # Inverse-frequency class weights computed strictly on Training split
    sub_counts = np.bincount([y for y in tr_s if y != -1], minlength=NUM_SUBTYPES).astype(np.float32)
    sub_weights = torch.tensor(sub_counts.sum() / (NUM_SUBTYPES * np.maximum(sub_counts, 1.0)), device=device)
    bin_counts = np.bincount(tr_b, minlength=2).astype(np.float32)
    bin_weights = torch.tensor(bin_counts.sum() / (2.0 * np.maximum(bin_counts, 1.0)), device=device)

    crit_b = nn.CrossEntropyLoss(weight=bin_weights, label_smoothing=0.05)
    crit_s = nn.CrossEntropyLoss(weight=sub_weights, ignore_index=-1, label_smoothing=0.10)

    # Differential LR: retained donor stages vs new AttentionHubV2 + FE + heads
    bb_params, head_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("backbone.") and not pname.startswith("backbone.stage4."):
            bb_params.append(p)
        else:
            head_params.append(p)

    optimizer = optim.AdamW([
        {"params": bb_params, "lr": lr_bb},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=1e-2)
    max_epochs = 80
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_val_loss = float("inf")
    best_ep = -1
    no_impr = 0
    best_path = out_dir / "best_model.pth"
    t0 = time.time()
    rng = np.random.default_rng(seed)

    for ep in range(max_epochs):
        model.train()
        for x, fe, tb, ts in tr_loader:
            x = x.to(device, non_blocking=True)
            fe = fe.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            ts = ts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                if use_mixup and rng.random() < 0.5:
                    lam = float(rng.beta(0.2, 0.2))
                    perm = torch.randperm(x.size(0), device=device)
                    xm = lam * x + (1 - lam) * x[perm]
                    fem = lam * fe + (1 - lam) * fe[perm]
                    ob, os_ = model(xm, fem)
                    lb = lam * crit_b(ob, tb) + (1 - lam) * crit_b(ob, tb[perm])
                    ls1 = crit_s(os_, ts)
                    ls2 = crit_s(os_, ts[perm])
                    ls = lam * (0.0 if torch.isnan(ls1) else ls1) + (1 - lam) * (0.0 if torch.isnan(ls2) else ls2)
                else:
                    ob, os_ = model(x, fe)
                    lb = crit_b(ob, tb)
                    ls = crit_s(os_, ts)
                    if torch.isnan(ls):
                        ls = torch.tensor(0.0, device=device)
                loss = lb + ls

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # Validation
        pb, tb_v, ps, ts_v = evaluate_loader(model, va_loader, device, use_tta=False)
        val_acc_b = float(accuracy_score(tb_v, pb.argmax(1)))
        val_acc_s = float(accuracy_score(ts_v, ps.argmax(1)))
        val_f1_s = float(f1_score(ts_v, ps.argmax(1), average="macro", zero_division=0))
        # Selection criterion strictly on Validation: Macro-F1 + 0.5 * Binary Acc
        sel_score = val_f1_s + 0.5 * val_acc_b

        if sel_score > best_score + 1e-4:
            best_score = sel_score
            best_ep = ep + 1
            no_impr = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_impr += 1

        if (ep + 1) % 10 == 0 or ep == 0 or no_impr == 0:
            print(f"[{name} s{seed}] Ep {ep+1:2d} | val_b={val_acc_b*100:.2f}% val_s={val_acc_s*100:.2f}% val_f1={val_f1_s:.4f} | no_impr={no_impr}", flush=True)

        if no_impr >= 15:
            print(f"[{name} s{seed}] Early stop at ep {ep+1} (best ep {best_ep})", flush=True)
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    # Validation final + Test final (no TTA & 4-view flip TTA)
    v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, use_tta=False)
    t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, use_tta=False)
    tt_pb, tt_tb, tt_ps, tt_ts = evaluate_loader(model, te_loader, device, use_tta=True)

    orig_names = load_orig_test_names()
    n1 = len(ds1_te_p)
    is_orig = np.array([os.path.basename(p) in orig_names for p in te_p[n1:]], dtype=bool)

    res = {
        "name": name,
        "seed": seed,
        "params": params_total,
        "best_epoch": best_ep,
        "wall_time_s": round(wall_s, 1),
        "val": {
            "binary_acc": round(float(accuracy_score(v_tb, v_pb.argmax(1))), 4),
            "subtype_acc": round(float(accuracy_score(v_ts, v_ps.argmax(1))), 4),
            "subtype_macro_f1": round(float(f1_score(v_ts, v_ps.argmax(1), average="macro", zero_division=0)), 4),
        },
        "test_no_tta": {
            "binary_acc": round(float(accuracy_score(t_tb, t_pb.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(t_tb, t_pb[:, 1])), 4),
            "subtype_acc": round(float(accuracy_score(t_ts, t_ps.argmax(1))), 4),
            "subtype_macro_f1": round(float(f1_score(t_ts, t_ps.argmax(1), average="macro", zero_division=0)), 4),
            "subtype_bal_acc": round(float(balanced_accuracy_score(t_ts, t_ps.argmax(1))), 4),
            "subtype_mcc": round(float(matthews_corrcoef(t_ts, t_ps.argmax(1))), 4),
            "orig_only_subtype_acc": round(float(accuracy_score(t_ts[is_orig], t_ps.argmax(1)[is_orig])), 4),
        },
        "test_tta4": {
            "binary_acc": round(float(accuracy_score(tt_tb, tt_pb.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(tt_tb, tt_pb[:, 1])), 4),
            "subtype_acc": round(float(accuracy_score(tt_ts, tt_ps.argmax(1))), 4),
            "subtype_macro_f1": round(float(f1_score(tt_ts, tt_ps.argmax(1), average="macro", zero_division=0)), 4),
            "orig_only_subtype_acc": round(float(accuracy_score(tt_ts[is_orig], tt_ps.argmax(1)[is_orig])), 4),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"DONE {name}/s{seed} | VAL sub={res['val']['subtype_acc']*100:.2f}% | "
        f"TEST sub={res['test_no_tta']['subtype_acc']*100:.2f}% (TTA4={res['test_tta4']['subtype_acc']*100:.2f}%) | "
        f"bin={res['test_no_tta']['binary_acc']*100:.2f}% | orig={res['test_no_tta']['orig_only_subtype_acc']*100:.2f}% | {wall_s/60:.1f}m",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="screen", choices=["screen", "multiseed"])
    parser.add_argument("--winner", default="exp3_pretrained_clinical_fe")
    args = parser.parse_args()

    configs = {
        "exp1_scratch_clinical_fe": dict(pretrained=False, use_fe=True, use_gap_gmp=True, use_mixup=True, lr_bb=3e-4, lr_head=3e-4, clinical_mapping=False),
        "exp2_pretrained_clean_reg": dict(pretrained=True, use_fe=False, use_gap_gmp=False, use_mixup=False, lr_bb=1e-4, lr_head=5e-4, clinical_mapping=False),
        "exp3_pretrained_clinical_fe": dict(pretrained=True, use_fe=True, use_gap_gmp=True, use_mixup=True, lr_bb=1e-4, lr_head=5e-4, clinical_mapping=False),
        "exp4_pretrained_clinical_fe_clinmap": dict(pretrained=True, use_fe=True, use_gap_gmp=True, use_mixup=True, lr_bb=1e-4, lr_head=5e-4, clinical_mapping=True),
    }

    if args.mode == "screen":
        results = []
        for cname, cfg in configs.items():
            results.append(run_experiment(cname, seed=42, **cfg))
        out = SUITE / "proposed_v2_improvement" / "screening_summary.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved screening summary to {out}", flush=True)
    else:
        cfg = configs[args.winner]
        results = []
        for s in [42, 123, 2024, 3407, 7777]:
            results.append(run_experiment(args.winner, seed=s, **cfg))
        out = SUITE / "proposed_v2_improvement" / f"{args.winner}_5seed_summary.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved 5-seed summary to {out}", flush=True)


if __name__ == "__main__":
    main()
