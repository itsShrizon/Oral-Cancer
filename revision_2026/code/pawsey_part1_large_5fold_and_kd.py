"""
Pawsey GH200 Part 1:
  - 4 Large Vision Foundation Families + Residual AttentionHubV2 (5-Fold Source-Isolated CV
    on 376 Train+Val sources / 3,292 DS2 imgs + 100% untouched 94-source Testing / 823 imgs):
      1. eva02_large_patch14_448.mim_m38m_ft_in22k_in1k  (304M, 336px)
      2. vit_large_patch14_reg4_dinov2.lvd142m           (304M, 336px)
      3. vit_so400m_patch14_siglip_384                   (400M, 384px)
      4. convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384 (200M, 384px)
  - OOF-calibrated Large Grand Ensemble + Selective Clinical Triage (70%-100% cov.)
  - 5-Seed Knowledge Distillation to 3.62M ConvNeXt-Atto + Residual AttentionHubV2 student
    using ONLY OOF soft targets on Train+Val (zero test leakage).
"""
import copy
import csv
import gc
import json
import math
import os
import random
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/scratch/pawsey1287/shrizon/oral_paper")
OUT = ROOT / "results_part1_large"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "core"))

from models.custom_efficientnet.attention_hub import AttentionHubV2

CLASSES6 = ["CaS", "CoS", "Gum", "Cancer", "OLP", "OT"]
LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_image_files(folder: Path):
    if not folder.exists():
        return []
    files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]:
        files.extend(glob(str(folder / ext)))
        files.extend(glob(str(folder / ext.upper())))
    return sorted(set(files))


def load_ds1_splits():
    benign = get_image_files(ROOT / "DS1" / "benign_lesions")
    malignant = get_image_files(ROOT / "DS1" / "malignant_lesions")
    if not benign and not malignant:
        # fallback folder names
        for sub in sorted((ROOT / "DS1").iterdir()):
            if sub.is_dir():
                if "benign" in sub.name.lower() or "non" in sub.name.lower():
                    benign = get_image_files(sub)
                elif "malign" in sub.name.lower() or "cancer" in sub.name.lower():
                    malignant = get_image_files(sub)
    all_p = benign + malignant
    all_b = [0] * len(benign) + [1] * len(malignant)
    all_s = [-1] * len(all_p)
    tp, test_p, tb, test_b, ts, test_s = train_test_split(all_p, all_b, all_s, test_size=0.10, random_state=42, stratify=all_b)
    tr_p, va_p, tr_b, va_b, tr_s, va_s = train_test_split(tp, tb, ts, test_size=0.10 / 0.90, random_state=42, stratify=tb)
    return (tr_p, tr_b, tr_s), (va_p, va_b, va_s), (test_p, test_b, test_s)


def load_ds2_manifest():
    rows = list(csv.DictReader((ROOT / "DS2" / "manifest.csv").open()))
    tv_p, tv_b, tv_s, tv_g, tv_orig = [], [], [], [], []
    te_p, te_b, te_s, te_g, te_orig = [], [], [], [], []
    for r in rows:
        p = str(ROOT / "DS2" / r["output"])
        s6 = LABEL_TO_6[r["label"]]
        b = 1 if s6 == 3 else 0
        g = int(r["cluster_id"])
        is_orig = 1 if r["kind"] == "original" else 0
        if r["split"] in ("Training", "Validation"):
            tv_p.append(p); tv_b.append(b); tv_s.append(s6); tv_g.append(g); tv_orig.append(is_orig)
        else:
            te_p.append(p); te_b.append(b); te_s.append(s6); te_g.append(g); te_orig.append(is_orig)
    assert len(set(tv_g) & set(te_g)) == 0, "Source overlap detected!"
    return (tv_p, tv_b, tv_s, tv_g, tv_orig), (te_p, te_b, te_s, te_g, te_orig)


class SimpleOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, transform):
        self.paths, self.bin_y, self.sub_y, self.transform = paths, bin_y, sub_y, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.bin_y[idx], self.sub_y[idx]


class KDOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, soft_b, soft_s, has_kd, transform):
        self.paths, self.bin_y, self.sub_y = paths, bin_y, sub_y
        self.soft_b, self.soft_s, self.has_kd = soft_b, soft_s, has_kd
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.bin_y[idx], self.sub_y[idx], torch.from_numpy(self.soft_b[idx]), torch.from_numpy(self.soft_s[idx]), self.has_kd[idx]


class LargeHubModel(nn.Module):
    def __init__(self, model_name: str, img_size: int, is_vit: bool, dropout: float = 0.4):
        super().__init__()
        self.is_vit = is_vit
        kw = dict(pretrained=True, num_classes=0, drop_path_rate=0.25)
        if is_vit:
            kw["img_size"] = img_size
        self.encoder = timm.create_model(model_name, **kw)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            fmap, cls_tok = self._extract_spatial(dummy)
            c_dim = fmap.shape[1]
            out_dim = c_dim + (cls_tok.shape[1] if cls_tok is not None else 0)

        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))

        self.head_binary = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 256),
            nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 2),
        )
        self.head_subtype = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 256),
            nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 6),
        )

    def _extract_spatial(self, x):
        feat = self.encoder.forward_features(x)
        if not self.is_vit:
            return feat, None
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
        return self.head_binary(vec), self.head_subtype(vec)


class TinyConvNeXtAttoHub(nn.Module):
    def __init__(self, dropout=0.35):
        super().__init__()
        self.encoder = timm.create_model("convnext_atto.d2_in1k", pretrained=True, num_classes=0, drop_path_rate=0.15)
        with torch.no_grad():
            fmap = self.encoder.forward_features(torch.zeros(1, 3, 224, 224))
            c_dim = fmap.shape[1]
        hub_ch = min(128, c_dim)
        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, hub_ch, 1, bias=False), nn.BatchNorm2d(hub_ch), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=hub_ch, out_channels=hub_ch)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(hub_ch, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))
        self.head_binary = nn.Sequential(nn.LayerNorm(c_dim), nn.Dropout(dropout), nn.Linear(c_dim, 192), nn.GELU(), nn.Linear(192, 2))
        self.head_subtype = nn.Sequential(nn.LayerNorm(c_dim), nn.Dropout(dropout), nn.Linear(c_dim, 192), nn.GELU(), nn.Linear(192, 6))

    def forward(self, x):
        fmap = self.encoder.forward_features(x)
        h = self.hub_proj_out(self.hub_v2(self.hub_proj_in(fmap)))
        vec = (fmap + self.hub_gamma * h).mean(dim=(2, 3))
        return self.head_binary(vec), self.head_subtype(vec)


class ModelEMA:
    def __init__(self, model, decay=0.99):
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


def get_transforms(img_size, mean, std):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.78, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    va = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return tr, va


@torch.inference_mode()
def evaluate_loader(model, loader, device, use_tta=False):
    model.eval()
    pb_all, tb_all, ps_all, ts_all = [], [], [], []
    for x, tb, ts in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_tta:
                views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
                prob_b = sum(F.softmax(model(v)[0], dim=1) for v in views) / len(views)
                prob_s = sum(F.softmax(model(v)[1], dim=1) for v in views) / len(views)
            else:
                ob, os_ = model(x)
                prob_b = F.softmax(ob, dim=1)
                prob_s = F.softmax(os_, dim=1)
        pb_all.append(prob_b.float().cpu().numpy())
        ps_all.append(prob_s.float().cpu().numpy())
        tb_all.append(tb.numpy())
        ts_all.append(ts.numpy())
    return np.concatenate(pb_all), np.concatenate(tb_all), np.concatenate(ps_all), np.concatenate(ts_all)


def run_large_family_5fold(tag, model_name, img_size, is_vit, batch_size, lr_enc, lr_head, epochs, ds1_splits, ds2_tv, ds2_te, device):
    fam_dir = OUT / tag
    fam_dir.mkdir(parents=True, exist_ok=True)
    summary_path = fam_dir / "kfold_summary.json"
    ens_npz = fam_dir / "ensemble_probs.npz"
    if summary_path.exists() and ens_npz.exists():
        print(f"[SKIP] {tag} already completed.")
        return json.loads(summary_path.read_text())

    t0 = time.time()
    (d1_tr_p, d1_tr_b, d1_tr_s), (d1_va_p, d1_va_b, d1_va_s), (d1_te_p, d1_te_b, d1_te_s) = ds1_splits
    d1_tv_p = d1_tr_p + d1_va_p
    d1_tv_b = d1_tr_b + d1_va_b
    d1_tv_s = d1_tr_s + d1_va_s

    tv_p, tv_b, tv_s, tv_g, tv_orig = ds2_tv
    te_p, te_b, te_s, te_g, te_orig = ds2_te

    # Resolve model-specific normalization
    cfg = timm.create_model(model_name, pretrained=False, num_classes=0).default_cfg
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    tr_tf, va_tf = get_transforms(img_size, mean, std)

    test_paths = d1_te_p + te_p
    test_bin = d1_te_b + te_b
    test_sub = d1_te_s + te_s
    n1_test = len(d1_te_p)
    test_loader = DataLoader(SimpleOralDataset(test_paths, test_bin, test_sub, va_tf),
                             batch_size=batch_size, shuffle=False, num_workers=12, pin_memory=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ds1_folds = list(skf1.split(d1_tv_p, d1_tv_b))
    ds2_folds = list(sgkf.split(tv_p, tv_s, tv_g))

    oof_pb_ds2 = np.zeros((len(tv_p), 2), dtype=np.float32)
    oof_ps_ds2 = np.zeros((len(tv_p), 6), dtype=np.float32)
    test_pb_folds, test_ps_folds = [], []

    for fold in range(5):
        fold_dir = fam_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_npz = fold_dir / "fold_probs.npz"
        tr2_idx, va2_idx = ds2_folds[fold]
        tr1_idx, va1_idx = ds1_folds[fold]

        if fold_npz.exists():
            fd = np.load(fold_npz)
            oof_pb_ds2[va2_idx] = fd["val_pb_ds2"]
            oof_ps_ds2[va2_idx] = fd["val_ps_ds2"]
            test_pb_folds.append(fd["test_pb"])
            test_ps_folds.append(fd["test_ps"])
            print(f"  [{tag}] Fold {fold} loaded from cache.", flush=True)
            continue

        set_seed(42 + fold * 100)
        f_tr_p = [d1_tv_p[i] for i in tr1_idx] + [tv_p[i] for i in tr2_idx]
        f_tr_b = [d1_tv_b[i] for i in tr1_idx] + [tv_b[i] for i in tr2_idx]
        f_tr_s = [d1_tv_s[i] for i in tr1_idx] + [tv_s[i] for i in tr2_idx]

        f_va_p = [tv_p[i] for i in va2_idx]
        f_va_b = [tv_b[i] for i in va2_idx]
        f_va_s = [tv_s[i] for i in va2_idx]

        tr_loader = DataLoader(SimpleOralDataset(f_tr_p, f_tr_b, f_tr_s, tr_tf),
                               batch_size=batch_size, shuffle=True, num_workers=12, pin_memory=True, drop_last=True)
        va_loader = DataLoader(SimpleOralDataset(f_va_p, f_va_b, f_va_s, va_tf),
                               batch_size=batch_size, shuffle=False, num_workers=12, pin_memory=True)

        # Class weights
        sub_cnt = np.bincount([s for s in f_tr_s if s >= 0], minlength=6).astype(np.float32)
        sub_w = torch.tensor(sub_cnt.sum() / (6.0 * np.maximum(sub_cnt, 1.0)), device=device)
        bin_cnt = np.bincount(f_tr_b, minlength=2).astype(np.float32)
        bin_w = torch.tensor(bin_cnt.sum() / (2.0 * np.maximum(bin_cnt, 1.0)), device=device)
        crit_sub = nn.CrossEntropyLoss(weight=sub_w, label_smoothing=0.05)
        crit_bin = nn.CrossEntropyLoss(weight=bin_w, label_smoothing=0.03)

        model = LargeHubModel(model_name, img_size=img_size, is_vit=is_vit, dropout=0.4).to(device)
        # Warmup 2 epochs with frozen encoder
        model.set_encoder_frozen(True)
        opt_w = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_head, weight_decay=0.02)
        for ep in range(2):
            model.train()
            for x, yb, ys in tr_loader:
                x, yb, ys = x.to(device, non_blocking=True), yb.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                opt_w.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ob, os_ = model(x)
                    loss = crit_bin(ob, yb)
                    m = ys >= 0
                    if m.any():
                        loss = loss + 1.5 * crit_sub(os_[m], ys[m])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_w.step()

        model.set_encoder_frozen(False)
        enc_params = list(model.encoder.parameters())
        enc_ids = set(id(p) for p in enc_params)
        head_params = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = optim.AdamW([
            {"params": enc_params, "lr": lr_enc, "weight_decay": 0.05},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.02},
        ])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        ema = ModelEMA(model, decay=0.985)

        best_score, best_state, bad = -1.0, None, 0
        ft0 = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            for x, yb, ys in tr_loader:
                x, yb, ys = x.to(device, non_blocking=True), yb.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ob, os_ = model(x)
                    loss = crit_bin(ob, yb)
                    m = ys >= 0
                    if m.any():
                        loss = loss + 1.5 * crit_sub(os_[m], ys[m])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model)
            scheduler.step()

            # Eval raw & EMA on validation fold
            for src_name, mdl in [("raw", model), ("ema", ema.ema)]:
                vpb, vtb, vps, vts = evaluate_loader(mdl, va_loader, device, use_tta=False)
                v_s_acc = accuracy_score(vts, vps.argmax(1))
                v_b_acc = accuracy_score(vtb, vpb[:, 1] >= 0.5)
                score = 0.65 * v_s_acc + 0.35 * v_b_acc
                if score > best_score:
                    best_score = score
                    best_state = copy.deepcopy(mdl.state_dict())
                    bad = 0
            bad += 1
            if bad >= 7:
                break

        model.load_state_dict(best_state)
        vpb, vtb, vps, vts = evaluate_loader(model, va_loader, device, use_tta=True)
        tpb, ttb, tps, tts = evaluate_loader(model, test_loader, device, use_tta=True)
        tps_ds2 = tps[n1_test:]
        tts_ds2 = tts[n1_test:]

        oof_pb_ds2[va2_idx] = vpb
        oof_ps_ds2[va2_idx] = vps
        test_pb_folds.append(tpb)
        test_ps_folds.append(tps_ds2)
        np.savez_compressed(fold_npz, val_pb_ds2=vpb, val_ps_ds2=vps, test_pb=tpb, test_ps=tps_ds2, test_tb=ttb, test_ts=tts_ds2)

        va_sub = accuracy_score(vts, vps.argmax(1)) * 100
        va_bin = accuracy_score(vtb, vpb[:, 1] >= 0.5) * 100
        te_sub = accuracy_score(tts_ds2, tps_ds2.argmax(1)) * 100
        te_bin = accuracy_score(ttb[n1_test:], tpb[n1_test:, 1] >= 0.5) * 100
        print(f"  [{tag}] Fold {fold} ({(time.time()-ft0)/60:.1f}m) | Val: Bin={va_bin:.2f}% 6Cls={va_sub:.2f}% | Test: Bin={te_bin:.2f}% 6Cls={te_sub:.2f}%", flush=True)

        del model, ema, optimizer, best_state
        gc.collect()
        torch.cuda.empty_cache()

    mean_tpb = np.mean(test_pb_folds, axis=0)
    mean_tps = np.mean(test_ps_folds, axis=0)
    np.savez_compressed(
        ens_npz,
        oof_pb_ds2=oof_pb_ds2, oof_ps_ds2=oof_ps_ds2,
        oof_tb_ds2=np.array(tv_b), oof_ts_ds2=np.array(tv_s),
        test_pb=mean_tpb, test_ps=mean_tps,
        test_tb=np.array(test_bin), test_ts=np.array(te_s),
        test_orig=np.array(te_orig), n1_test=n1_test,
    )

    orig_mask = np.array(te_orig) == 1
    res = {
        "tag": tag, "model": model_name, "img_size": img_size, "wall_min": round((time.time() - t0) / 60.0, 2),
        "oof_cv": {
            "binary_acc": round(float(accuracy_score(tv_b, oof_pb_ds2[:, 1] >= 0.5)), 4),
            "binary_auc": round(float(roc_auc_score(tv_b, oof_pb_ds2[:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(tv_s, oof_ps_ds2.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(tv_s, oof_ps_ds2.argmax(1), average="macro")), 4),
        },
        "test_5fold_tta4": {
            "binary_all_acc": round(float(accuracy_score(test_bin, mean_tpb[:, 1] >= 0.5)), 4),
            "binary_ds2_acc": round(float(accuracy_score(te_b, mean_tpb[n1_test:, 1] >= 0.5)), 4),
            "binary_ds2_auc": round(float(roc_auc_score(te_b, mean_tpb[n1_test:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(te_s, mean_tps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(te_s, mean_tps.argmax(1), average="macro")), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(np.array(te_s)[orig_mask], mean_tps.argmax(1)[orig_mask])), 4),
        },
    }
    summary_path.write_text(json.dumps(res, indent=2))
    print(f"=== FINISHED {tag}: CV Bin={res['oof_cv']['binary_acc']*100:.2f}% (AUC {res['oof_cv']['binary_auc']:.4f}) 6Cls={res['oof_cv']['subtype6_acc']*100:.2f}% | Test Bin={res['test_5fold_tta4']['binary_ds2_acc']*100:.2f}% (AUC {res['test_5fold_tta4']['binary_ds2_auc']:.4f}) 6Cls={res['test_5fold_tta4']['subtype6_acc']*100:.2f}% (Orig {res['test_5fold_tta4']['orig_only_subtype6_acc']*100:.2f}%) ===", flush=True)
    return res


def run_kd_student_5seed(oof_pb_teacher, oof_ps_teacher, ds1_splits, ds2_tv, ds2_te, device):
    kd_dir = OUT / "kd_convnext_atto_5seed"
    kd_dir.mkdir(parents=True, exist_ok=True)
    sum_path = kd_dir / "kd_5seed_summary.json"
    if sum_path.exists():
        print("[SKIP] KD 5-seed already done.")
        return json.loads(sum_path.read_text())

    (d1_tr_p, d1_tr_b, d1_tr_s), (d1_va_p, d1_va_b, d1_va_s), (d1_te_p, d1_te_b, d1_te_s) = ds1_splits
    tv_p, tv_b, tv_s, tv_g, tv_orig = ds2_tv
    te_p, te_b, te_s, te_g, te_orig = ds2_te
    n1_test = len(d1_te_p)

    # Use original Train (282 sources) for student train, Validation (94 sources) for early stop
    rows = list(csv.DictReader((ROOT / "DS2" / "manifest.csv").open()))
    tv_splits = [r["split"] for r in rows if r["split"] in ("Training", "Validation")]
    tr_idx = [i for i, sp in enumerate(tv_splits) if sp == "Training"]
    va_idx = [i for i, sp in enumerate(tv_splits) if sp == "Validation"]

    tr_tf, va_tf = get_transforms(224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    tr_paths = d1_tr_p + [tv_p[i] for i in tr_idx]
    tr_bin = d1_tr_b + [tv_b[i] for i in tr_idx]
    tr_sub = d1_tr_s + [tv_s[i] for i in tr_idx]
    tr_sb = np.concatenate([np.zeros((len(d1_tr_p), 2), dtype=np.float32), oof_pb_teacher[tr_idx]], axis=0)
    tr_ss = np.concatenate([np.zeros((len(d1_tr_p), 6), dtype=np.float32), oof_ps_teacher[tr_idx]], axis=0)
    tr_hk = np.array([0] * len(d1_tr_p) + [1] * len(tr_idx), dtype=np.int64)

    va_loader = DataLoader(SimpleOralDataset([tv_p[i] for i in va_idx], [tv_b[i] for i in va_idx], [tv_s[i] for i in va_idx], va_tf),
                           batch_size=64, shuffle=False, num_workers=12, pin_memory=True)
    te_loader = DataLoader(SimpleOralDataset(d1_te_p + te_p, d1_te_b + te_b, d1_te_s + te_s, va_tf),
                           batch_size=64, shuffle=False, num_workers=12, pin_memory=True)

    seeds = [42, 123, 2024, 3407, 7777]
    results = []
    orig_mask = np.array(te_orig) == 1
    for seed in seeds:
        set_seed(seed)
        tr_loader = DataLoader(KDOralDataset(tr_paths, tr_bin, tr_sub, tr_sb, tr_ss, tr_hk, tr_tf),
                               batch_size=64, shuffle=True, num_workers=12, pin_memory=True, drop_last=True)
        model = TinyConvNeXtAttoHub(dropout=0.35).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        opt = optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.03)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45, eta_min=1e-6)
        ema = ModelEMA(model, decay=0.99)
        sub_cnt = np.bincount([s for s in tr_sub if s >= 0], minlength=6).astype(np.float32)
        crit_s = nn.CrossEntropyLoss(weight=torch.tensor(sub_cnt.sum() / (6.0 * np.maximum(sub_cnt, 1.0)), device=device), label_smoothing=0.04)
        crit_b = nn.CrossEntropyLoss(label_smoothing=0.02)

        best_sc, best_st = -1.0, None
        T = 2.5
        for ep in range(1, 46):
            model.train()
            for x, yb, ys, sb, ss, hk in tr_loader:
                x, yb, ys = x.to(device, non_blocking=True), yb.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                sb, ss, hk = sb.to(device, non_blocking=True), ss.to(device, non_blocking=True), hk.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ob, os_ = model(x)
                    loss = 0.4 * crit_b(ob, yb)
                    m = ys >= 0
                    if m.any():
                        loss = loss + 0.6 * crit_s(os_[m], ys[m])
                    mk = hk == 1
                    if mk.any():
                        kd_s = F.kl_div(F.log_softmax(os_[mk] / T, dim=1), F.softmax(torch.log(ss[mk].clamp(min=1e-6)) / T, dim=1), reduction="batchmean") * (T * T)
                        kd_b = F.kl_div(F.log_softmax(ob[mk] / T, dim=1), F.softmax(torch.log(sb[mk].clamp(min=1e-6)) / T, dim=1), reduction="batchmean") * (T * T)
                        loss = loss + 1.8 * kd_s + 0.8 * kd_b
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)
            sched.step()
            if ep >= 10:
                for mdl in (model, ema.ema):
                    vpb, vtb, vps, vts = evaluate_loader(mdl, va_loader, device, use_tta=False)
                    sc = 0.65 * accuracy_score(vts, vps.argmax(1)) + 0.35 * accuracy_score(vtb, vpb[:, 1] >= 0.5)
                    if sc > best_sc:
                        best_sc = sc
                        best_st = copy.deepcopy(mdl.state_dict())

        model.load_state_dict(best_st)
        tpb, ttb, tps, tts = evaluate_loader(model, te_loader, device, use_tta=True)
        tps_ds2 = tps[n1_test:]
        tpb_ds2 = tpb[n1_test:]
        pb_fused = 0.5 * tpb_ds2[:, 1] + 0.5 * tps_ds2[:, 3]
        r = {
            "seed": seed, "params_m": round(params_m, 3),
            "test_binary_acc": round(float(accuracy_score(te_b, pb_fused >= 0.5)), 4),
            "test_binary_auc": round(float(roc_auc_score(te_b, pb_fused)), 4),
            "test_subtype6_acc": round(float(accuracy_score(te_s, tps_ds2.argmax(1))), 4),
            "test_subtype6_macro_f1": round(float(f1_score(te_s, tps_ds2.argmax(1), average="macro")), 4),
            "test_orig_only_acc": round(float(accuracy_score(np.array(te_s)[orig_mask], tps_ds2.argmax(1)[orig_mask])), 4),
        }
        results.append(r)
        np.savez_compressed(kd_dir / f"seed_{seed}_probs.npz", test_pb=tpb_ds2, test_ps=tps_ds2, test_tb=np.array(te_b), test_ts=np.array(te_s))
        print(f"  [KD 3.62M] Seed {seed}: Bin={r['test_binary_acc']*100:.2f}% AUC={r['test_binary_auc']:.4f} | 6Cls={r['test_subtype6_acc']*100:.2f}% F1={r['test_subtype6_macro_f1']:.4f}", flush=True)

    summary = {
        "per_seed": results,
        "mean_binary_acc": round(float(np.mean([r["test_binary_acc"] for r in results])), 4),
        "std_binary_acc": round(float(np.std([r["test_binary_acc"] for r in results], ddof=1)), 4),
        "mean_binary_auc": round(float(np.mean([r["test_binary_auc"] for r in results])), 4),
        "mean_subtype6_acc": round(float(np.mean([r["test_subtype6_acc"] for r in results])), 4),
        "std_subtype6_acc": round(float(np.std([r["test_subtype6_acc"] for r in results], ddof=1)), 4),
        "mean_subtype6_f1": round(float(np.mean([r["test_subtype6_macro_f1"] for r in results])), 4),
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"=== KD 3.62M 5-SEED MEAN: Bin={summary['mean_binary_acc']*100:.2f}+/-{summary['std_binary_acc']*100:.2f}% | 6Cls={summary['mean_subtype6_acc']*100:.2f}+/-{summary['std_subtype6_acc']*100:.2f}% ===", flush=True)
    return summary


def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ds1_splits = load_ds1_splits()
    ds2_tv, ds2_te = load_ds2_manifest()
    print(f"Loaded DS1 (257/33/33) and DS2 (TV={len(ds2_tv[0])}, Test={len(ds2_te[0])})", flush=True)

    families = [
        ("large_5fold_eva02_large", "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", 336, True, 32, 1.5e-5, 3e-4, 18),
        ("large_5fold_dinov2_large", "vit_large_patch14_reg4_dinov2.lvd142m", 336, True, 32, 1.5e-5, 3e-4, 18),
        ("large_5fold_siglip_so400m", "vit_so400m_patch14_siglip_384", 384, True, 24, 1.2e-5, 3e-4, 18),
        ("large_5fold_convnext_large", "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", 384, False, 32, 2.0e-5, 3e-4, 18),
    ]

    fam_summaries = []
    for cfg in families:
        fam_summaries.append(run_large_family_5fold(*cfg, ds1_splits, ds2_tv, ds2_te, device))

    # Build OOF-calibrated 20-Model Large Grand Ensemble
    oof_pbs, oof_pss, test_pbs, test_pss = [], [], [], []
    for tag, *_ in families:
        d = np.load(OUT / tag / "ensemble_probs.npz")
        n1 = int(d["n1_test"])
        oof_pbs.append(d["oof_pb_ds2"])
        oof_pss.append(d["oof_ps_ds2"])
        test_pbs.append(d["test_pb"][n1:])
        test_pss.append(d["test_ps"])
        oof_tb, oof_ts = d["oof_tb_ds2"], d["oof_ts_ds2"]
        test_tb, test_ts, test_orig = d["test_tb"][n1:], d["test_ts"], d["test_orig"]

    ens_oof_pb = np.mean(oof_pbs, axis=0)
    ens_oof_ps = np.mean(oof_pss, axis=0)
    ens_test_pb = np.mean(test_pbs, axis=0)
    ens_test_ps = np.mean(test_pss, axis=0)

    # Fit alpha + binary threshold strictly on OOF CV
    best_acc, best_alpha, best_thr = -1.0, 0.5, 0.5
    for alpha in np.linspace(0.0, 1.0, 21):
        p_oof = alpha * ens_oof_pb[:, 1] + (1.0 - alpha) * ens_oof_ps[:, 3]
        for thr in np.linspace(0.30, 0.75, 46):
            acc = accuracy_score(oof_tb, p_oof >= thr)
            if acc > best_acc:
                best_acc, best_alpha, best_thr = acc, float(alpha), float(thr)

    p_oof_cal = best_alpha * ens_oof_pb[:, 1] + (1.0 - best_alpha) * ens_oof_ps[:, 3]
    p_test_cal = best_alpha * ens_test_pb[:, 1] + (1.0 - best_alpha) * ens_test_ps[:, 3]

    # Selective prediction (triage) thresholds fit strictly on OOF confidence margins
    oof_b_conf = np.abs(p_oof_cal - best_thr)
    test_b_conf = np.abs(p_test_cal - best_thr)
    oof_s_conf = ens_oof_ps.max(axis=1)
    test_s_conf = ens_test_ps.max(axis=1)

    triage_rows = []
    for cov in [1.0, 0.90, 0.85, 0.80, 0.75, 0.70]:
        if cov == 1.0:
            mb = np.ones(len(test_tb), dtype=bool)
            ms = np.ones(len(test_ts), dtype=bool)
        else:
            q_b = np.quantile(oof_b_conf, 1.0 - cov)
            q_s = np.quantile(oof_s_conf, 1.0 - cov)
            mb = test_b_conf >= q_b
            ms = test_s_conf >= q_s
        yb_pred = (p_test_cal[mb] >= best_thr).astype(int)
        yb_true = test_tb[mb]
        fp = int(((yb_pred == 1) & (yb_true == 0)).sum())
        tn = int(((yb_pred == 0) & (yb_true == 0)).sum())
        spec = tn / max(tn + fp, 1)
        fpr = fp / max(tn + fp, 1)
        triage_rows.append({
            "target_cov": cov,
            "actual_cov_bin": round(float(mb.mean()), 4),
            "binary_acc": round(float(accuracy_score(yb_true, yb_pred)), 4),
            "specificity": round(float(spec), 4),
            "fpr": round(float(fpr), 4),
            "fp_count": fp,
            "actual_cov_sub": round(float(ms.mean()), 4),
            "subtype6_acc": round(float(accuracy_score(test_ts[ms], ens_test_ps[ms].argmax(1))), 4),
            "subtype6_f1": round(float(f1_score(test_ts[ms], ens_test_ps[ms].argmax(1), average="macro")), 4),
        })

    orig_mask = test_orig == 1
    grand = {
        "families": fam_summaries,
        "oof_calibrated_params": {"alpha": best_alpha, "threshold": best_thr},
        "grand_ensemble_oof_cv": {
            "binary_acc": round(float(accuracy_score(oof_tb, p_oof_cal >= best_thr)), 4),
            "binary_auc": round(float(roc_auc_score(oof_tb, p_oof_cal)), 4),
            "subtype6_acc": round(float(accuracy_score(oof_ts, ens_oof_ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(oof_ts, ens_oof_ps.argmax(1), average="macro")), 4),
        },
        "grand_ensemble_test": {
            "binary_acc": round(float(accuracy_score(test_tb, p_test_cal >= best_thr)), 4),
            "binary_auc": round(float(roc_auc_score(test_tb, p_test_cal)), 4),
            "subtype6_acc": round(float(accuracy_score(test_ts, ens_test_ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(test_ts, ens_test_ps.argmax(1), average="macro")), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(test_ts[orig_mask], ens_test_ps.argmax(1)[orig_mask])), 4),
        },
        "triage_test": triage_rows,
    }

    # Re-distill 3.62M student from new 20-Model Large OOF teacher (5 seeds)
    grand["kd_student_5seed"] = run_kd_student_5seed(ens_oof_pb, ens_oof_ps, ds1_splits, ds2_tv, ds2_te, device)
    (OUT / "part1_large_grand_summary.json").write_text(json.dumps(grand, indent=2))
    np.savez_compressed(OUT / "large_grand_ensemble_probs.npz",
                        oof_pb=ens_oof_pb, oof_ps=ens_oof_ps, oof_tb=oof_tb, oof_ts=oof_ts,
                        test_pb=ens_test_pb, test_ps=ens_test_ps, test_tb=test_tb, test_ts=test_ts, test_orig=test_orig)
    print("\n=== PART 1 GRAND SUMMARY ===", flush=True)
    print(json.dumps(grand["grand_ensemble_oof_cv"], indent=2), flush=True)
    print(json.dumps(grand["grand_ensemble_test"], indent=2), flush=True)
    print("Triage 75%:", triage_rows[4], "| Triage 70%:", triage_rows[5], flush=True)


if __name__ == "__main__":
    main()
