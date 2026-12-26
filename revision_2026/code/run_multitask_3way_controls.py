"""
Complete 6-Class 3-Way Multi-Task Ablation Suite (resolving missing Subtype-Only control):
  Part A: Uniform 5/5-seed Pretrained 6-Class 3-Way Multi-Task Control on Proposed-v2 (4.79M)
          (binary_only vs subtype_only vs dual_head_multitask, identical split & hyperparams)
  Part B: Matched 5-Fold 10-Model Foundation Subtype-Only Control (5x EVA-02-Base + 5x DINOv2-Base,
          weight_binary=0, weight_subtype=1, DS2-only) matching v7 Dual-Head & v11 Binary-Only!
  Saves incremental results & exact paired McNemar + 10,000-resample bootstrap CIs.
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
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from scipy.special import softmax
from scipy.stats import binomtest, t as student_t
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

ROOT = Path(r"C:\Users\Shrizon\Desktop\Oral")
SUITE = ROOT / "clean_dataset_reviewer_suite_20261202"
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(CORE / "models"))

from configs.config import DS2_MANIFEST, DS2_ROOT
from data.dataset import load_dataset1_split
from models.custom_efficientnet.attention_hub import AttentionHubV2
from models.custom_efficientnet.model import CustomEfficientNetV2

OUT = SUITE / "proposed_v2_improvement" / "multitask_3way_6class"
OUT.mkdir(parents=True, exist_ok=True)

LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}
SEEDS = [42, 123, 2024, 3407, 7777]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_ds2_manifest():
    rows = list(csv.DictReader(Path(DS2_MANIFEST).open(encoding="utf-8")))
    splits = {"Training": ([], [], [], [], []), "Validation": ([], [], [], [], []), "Testing": ([], [], [], [], [])}
    for r in rows:
        sp = r["split"]
        p = str(Path(DS2_ROOT) / r["output"])
        s6 = LABEL_TO_6[r["label"]]
        b = 1 if s6 == 3 else 0
        g = int(r["cluster_id"])
        is_orig = 1 if r["kind"] == "original" else 0
        splits[sp][0].append(p); splits[sp][1].append(b); splits[sp][2].append(s6); splits[sp][3].append(g); splits[sp][4].append(is_orig)
    return splits["Training"], splits["Validation"], splits["Testing"]


class SimpleOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, transform, img_cache=None):
        self.paths, self.bin_y, self.sub_y, self.transform = paths, bin_y, sub_y, transform
        self.img_cache = img_cache

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        if self.img_cache is not None and p in self.img_cache:
            img = self.img_cache[p]
        else:
            with Image.open(p) as im:
                img = im.convert("RGB")
        return self.transform(img), self.bin_y[idx], self.sub_y[idx]


def build_ram_cache(all_paths):
    t0 = time.time()
    cache = {}
    for p in set(all_paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((320, 320))
            cache[p] = im.copy()
    print(f"Preloaded {len(cache)} RGB images into RAM in {time.time()-t0:.1f}s (zero disk/spawn overhead!)", flush=True)
    return cache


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


class ProposedV2DualHead(nn.Module):
    def __init__(self, dropout=0.35):
        super().__init__()
        self.backbone = CustomEfficientNetV2(num_classes=0, pretrained=True, hub_version="v2", variant=None)
        fd = self.backbone.num_features
        self.head_binary = nn.Sequential(nn.Dropout(dropout), nn.Linear(fd, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 2))
        self.head_subtype = nn.Sequential(nn.Dropout(dropout), nn.Linear(fd, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 6))

    def forward(self, x):
        f = self.backbone(x)
        return self.head_binary(f), self.head_subtype(f)


class SubtypeOnlyFoundationHub(nn.Module):
    """Exact match to v7 Clinical6ClassHubModel, trained strictly subtype-only (DS2 6-class)."""
    def __init__(self, model_name: str, img_size: int = 224, dropout: float = 0.4):
        super().__init__()
        self.encoder = timm.create_model(model_name, pretrained=True, num_classes=0, drop_path_rate=0.2, img_size=img_size)
        with torch.no_grad():
            fmap, cls_tok = self._extract_spatial(torch.zeros(1, 3, img_size, img_size))
            c_dim = fmap.shape[1]
            out_dim = c_dim * (2 if cls_tok is not None else 1)
        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))
        self.head_subtype = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 256),
            nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 6),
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
        pooled = (fmap + self.hub_gamma * h).mean(dim=(2, 3))
        vec = torch.cat([cls_tok, pooled], dim=1) if cls_tok is not None else pooled
        return self.head_subtype(vec)


def get_transforms(img_size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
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
def eval_b0(model, loader, device, use_tta=False):
    model.eval()
    pb_a, ps_a, tb_a, ts_a = [], [], [], []
    for x, tb, ts in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            if use_tta:
                views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
                pb = sum(F.softmax(model(v)[0], 1) for v in views) / 4.0
                ps = sum(F.softmax(model(v)[1], 1) for v in views) / 4.0
            else:
                ob, os_ = model(x)
                pb, ps = F.softmax(ob, 1), F.softmax(os_, 1)
        pb_a.append(pb.float().cpu().numpy()); ps_a.append(ps.float().cpu().numpy())
        tb_a.append(tb.numpy()); ts_a.append(ts.numpy())
    return np.concatenate(pb_a), np.concatenate(tb_a), np.concatenate(ps_a), np.concatenate(ts_a)


@torch.inference_mode()
def eval_sub_only(model, loader, device, use_tta=False):
    model.eval()
    ps_a, ts_a = [], []
    for x, _, ts in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            if use_tta:
                views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
                ps = sum(F.softmax(model(v), 1) for v in views) / 4.0
            else:
                ps = F.softmax(model(x), 1)
        ps_a.append(ps.float().cpu().numpy()); ts_a.append(ts.numpy())
    return np.concatenate(ps_a), np.concatenate(ts_a)


def ci95(vals):
    a = np.array(vals, dtype=np.float64)
    m, sd = float(a.mean()), float(a.std(ddof=1))
    h = float(student_t.ppf(0.975, len(a) - 1) * sd / np.sqrt(len(a)))
    return round(m, 4), round(sd, 4), [round(m - h, 4), round(m + h, 4)]


def run_part_a_b0_3way(device, d1_tr, d1_va, d1_te, d2_tr, d2_va, d2_te, img_cache):
    out_file = OUT / "b0_3way_5seed_summary.json"
    if out_file.exists():
        print("[SKIP] Part A B0 3-way 5-seed already complete.")
        return json.loads(out_file.read_text())

    tr_tf, va_tf = get_transforms(224)
    d2_va_loader = DataLoader(SimpleOralDataset(d2_va[0], d2_va[1], d2_va[2], va_tf, img_cache), batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    d2_te_loader = DataLoader(SimpleOralDataset(d2_te[0], d2_te[1], d2_te[2], va_tf, img_cache), batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    all_te_loader = DataLoader(SimpleOralDataset(d1_te[0] + d2_te[0], d1_te[1] + d2_te[1], d1_te[2] + d2_te[2], va_tf, img_cache), batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    orig_mask = np.array(d2_te[4]) == 1

    modes = [
        ("binary_only", 1.0, 0.0, True),
        ("subtype_only", 0.0, 1.0, False),
        ("dual_head_multitask", 1.0, 1.5, True),
    ]
    res_all = {}
    for mode, wb, ws, use_ds1 in modes:
        t0 = time.time()
        tr_p = (d1_tr[0] if use_ds1 else []) + d2_tr[0]
        tr_b = (d1_tr[1] if use_ds1 else []) + d2_tr[1]
        tr_s = (d1_tr[2] if use_ds1 else []) + d2_tr[2]
        sub_cnt = np.bincount([s for s in tr_s if s >= 0], minlength=6).astype(np.float32)
        crit_s = nn.CrossEntropyLoss(weight=torch.tensor(sub_cnt.sum() / (6.0 * np.maximum(sub_cnt, 1.0)), device=device), label_smoothing=0.05)
        bin_cnt = np.bincount(tr_b, minlength=2).astype(np.float32)
        crit_b = nn.CrossEntropyLoss(weight=torch.tensor(bin_cnt.sum() / (2.0 * np.maximum(bin_cnt, 1.0)), device=device), label_smoothing=0.03)

        seed_rows = []
        for seed in SEEDS:
            st0 = time.time()
            set_seed(seed)
            tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tf, img_cache), batch_size=64, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
            model = ProposedV2DualHead(dropout=0.35).to(device)
            hh_ids = set(id(p) for p in list(model.backbone.stage4.parameters()) + list(model.head_binary.parameters()) + list(model.head_subtype.parameters()))
            opt = optim.AdamW([
                {"params": [p for p in model.parameters() if id(p) not in hh_ids], "lr": 1.5e-4, "weight_decay": 0.03},
                {"params": [p for p in model.parameters() if id(p) in hh_ids], "lr": 6.0e-4, "weight_decay": 0.02},
            ])
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=1e-6)
            ema = ModelEMA(model, decay=0.985)
            scaler = torch.amp.GradScaler("cuda")

            best_sc, best_st, bad = -1.0, None, 0
            for ep in range(1, 29):
                model.train()
                for x, yb, ys in tr_loader:
                    x, yb, ys = x.to(device, non_blocking=True), yb.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        ob, os_ = model(x)
                        loss = torch.tensor(0.0, device=device)
                        if wb > 0:
                            loss = loss + wb * crit_b(ob, yb)
                        if ws > 0:
                            m = ys >= 0
                            if m.any():
                                loss = loss + ws * crit_s(os_[m], ys[m])
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    ema.update(model)
                sched.step()
                if ep >= 8:
                    for mdl in (model, ema.ema):
                        vpb, vtb, vps, vts = eval_b0(mdl, d2_va_loader, device, use_tta=False)
                        if mode == "binary_only":
                            sc = accuracy_score(vtb, vpb[:, 1] >= 0.5)
                        elif mode == "subtype_only":
                            sc = accuracy_score(vts, vps.argmax(1))
                        else:
                            sc = 0.65 * accuracy_score(vts, vps.argmax(1)) + 0.35 * accuracy_score(vtb, vpb[:, 1] >= 0.5)
                        if sc > best_sc:
                            best_sc, best_st, bad = sc, copy.deepcopy(mdl.state_dict()), 0
                    bad += 1
                    if bad >= 9:
                        break

            model.load_state_dict(best_st)
            pb_all, tb_all, _, _ = eval_b0(model, all_te_loader, device, use_tta=True)
            pb_ds2, tb_ds2, ps_ds2, ts_ds2 = eval_b0(model, d2_te_loader, device, use_tta=True)
            row = {"seed": seed}
            if wb > 0:
                row["bin_n856_acc"] = round(float(accuracy_score(tb_all, pb_all[:, 1] >= 0.5)), 4)
                row["bin_n856_auc"] = round(float(roc_auc_score(tb_all, pb_all[:, 1])), 4)
                p_bin_ds2 = 0.5 * pb_ds2[:, 1] + 0.5 * ps_ds2[:, 3] if ws > 0 else pb_ds2[:, 1]
                row["bin_n823_acc"] = round(float(accuracy_score(tb_ds2, p_bin_ds2 >= 0.5)), 4)
                row["bin_n823_auc"] = round(float(roc_auc_score(tb_ds2, p_bin_ds2)), 4)
            if ws > 0:
                row["sub6_acc"] = round(float(accuracy_score(ts_ds2, ps_ds2.argmax(1))), 4)
                row["sub6_f1"] = round(float(f1_score(ts_ds2, ps_ds2.argmax(1), average="macro")), 4)
                row["orig_acc"] = round(float(accuracy_score(ts_ds2[orig_mask], ps_ds2.argmax(1)[orig_mask])), 4)
            seed_rows.append(row)
            print(f"  [B0 {mode}] seed={seed} ({time.time()-st0:.0f}s) -> {row}", flush=True)
            del model, ema, opt, best_st
            gc.collect(); torch.cuda.empty_cache()

        entry = {"mode": mode, "n_seeds": 5, "wall_min": round((time.time() - t0) / 60.0, 2), "per_seed": seed_rows}
        if wb > 0:
            entry["bin_n823_mean"], entry["bin_n823_sd"], entry["bin_n823_ci95"] = ci95([r["bin_n823_acc"] for r in seed_rows])
            entry["bin_n856_mean"], entry["bin_n856_sd"], entry["bin_n856_ci95"] = ci95([r["bin_n856_acc"] for r in seed_rows])
            entry["bin_auc_mean"] = round(float(np.mean([r["bin_n823_auc"] for r in seed_rows])), 4)
        if ws > 0:
            entry["sub6_mean"], entry["sub6_sd"], entry["sub6_ci95"] = ci95([r["sub6_acc"] for r in seed_rows])
            entry["sub6_f1_mean"] = round(float(np.mean([r["sub6_f1"] for r in seed_rows])), 4)
            entry["orig_mean"] = round(float(np.mean([r["orig_acc"] for r in seed_rows])), 4)
        res_all[mode] = entry
        print(f"[B0 3-Way] {mode:20s} ({entry['wall_min']:.1f}m) -> Bin823={entry.get('bin_n823_mean','N/A')} | Sub6={entry.get('sub6_mean','N/A')}", flush=True)

    out_file.write_text(json.dumps(res_all, indent=2))
    return res_all


def run_part_b_foundation_subtype_only(device, d2_tr, d2_va, d2_te, img_cache):
    """Exact 10-model 5-fold Subtype-Only control matching v7 Base Dual & v11 Binary-Only."""
    out_file = OUT / "foundation_subtype_only_10model_summary.json"
    if out_file.exists():
        print("[SKIP] Part B Foundation Subtype-Only already complete.")
        return json.loads(out_file.read_text())

    tv_p = d2_tr[0] + d2_va[0]
    tv_s = d2_tr[2] + d2_va[2]
    tv_g = d2_tr[3] + d2_va[3]
    te_p, te_b, te_s, _, te_orig = d2_te
    orig_mask = np.array(te_orig) == 1

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(tv_p, tv_s, tv_g))

    fams = [
        ("sub_only_eva02_base", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", 1.5e-5, 3e-4),
        ("sub_only_dinov2_base", "vit_base_patch14_reg4_dinov2.lvd142m", 1.5e-5, 3e-4),
    ]
    fam_oof_ps, fam_te_ps = [], []
    fam_res = {}

    for tag, mname, lr_e, lr_h in fams:
        fdir = OUT / tag
        fdir.mkdir(parents=True, exist_ok=True)
        ens_npz = fdir / "ensemble_probs.npz"
        if ens_npz.exists():
            d = np.load(ens_npz)
            fam_oof_ps.append(d["oof_ps"])
            fam_te_ps.append(d["test_ps"])
            fam_res[tag] = json.loads((fdir / "summary.json").read_text())
            print(f"[SKIP] {tag} loaded from cache.", flush=True)
            continue

        cfg = timm.create_model(mname, pretrained=False, num_classes=0).default_cfg
        tr_tf, va_tf = get_transforms(224, cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225)))
        te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tf, img_cache), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

        oof_ps = np.zeros((len(tv_p), 6), dtype=np.float32)
        te_ps_folds = []
        t0 = time.time()

        for fold, (tr_i, va_i) in enumerate(folds):
            fnpz = fdir / f"fold_{fold}_probs.npz"
            if fnpz.exists():
                fd = np.load(fnpz)
                oof_ps[va_i] = fd["val_ps"]
                te_ps_folds.append(fd["test_ps"])
                continue

            set_seed(42 + fold * 100)
            tr_loader = DataLoader(SimpleOralDataset([tv_p[i] for i in tr_i], [0]*len(tr_i), [tv_s[i] for i in tr_i], tr_tf, img_cache),
                                   batch_size=32, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
            va_loader = DataLoader(SimpleOralDataset([tv_p[i] for i in va_i], [0]*len(va_i), [tv_s[i] for i in va_i], va_tf, img_cache),
                                   batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

            sub_cnt = np.bincount([tv_s[i] for i in tr_i], minlength=6).astype(np.float32)
            crit_s = nn.CrossEntropyLoss(weight=torch.tensor(sub_cnt.sum() / (6.0 * np.maximum(sub_cnt, 1.0)), device=device), label_smoothing=0.05)

            model = SubtypeOnlyFoundationHub(mname, img_size=224, dropout=0.4).to(device)
            scaler = torch.amp.GradScaler("cuda")

            # 2-epoch frozen warmup
            model.set_encoder_frozen(True)
            opt_w = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_h, weight_decay=0.02)
            for _ in range(2):
                model.train()
                for x, _, ys in tr_loader:
                    x, ys = x.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                    opt_w.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        loss = crit_s(model(x), ys)
                    scaler.scale(loss).backward(); scaler.step(opt_w); scaler.update()

            model.set_encoder_frozen(False)
            enc_ids = set(id(p) for p in model.encoder.parameters())
            opt = optim.AdamW([
                {"params": [p for p in model.parameters() if id(p) in enc_ids], "lr": lr_e, "weight_decay": 0.05},
                {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": lr_h, "weight_decay": 0.02},
            ])
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1e-6)
            ema = ModelEMA(model, decay=0.985)

            best_sc, best_st, bad = -1.0, None, 0
            ft0 = time.time()
            for ep in range(1, 17):
                model.train()
                for x, _, ys in tr_loader:
                    x, ys = x.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        loss = crit_s(model(x), ys)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                    ema.update(model)
                sched.step()
                for mdl in (model, ema.ema):
                    vps, vts = eval_sub_only(mdl, va_loader, device, use_tta=False)
                    sc = accuracy_score(vts, vps.argmax(1))
                    if sc > best_sc:
                        best_sc, best_st, bad = sc, copy.deepcopy(mdl.state_dict()), 0
                bad += 1
                if bad >= 6:
                    break

            model.load_state_dict(best_st)
            vps, vts = eval_sub_only(model, va_loader, device, use_tta=True)
            tps, tts = eval_sub_only(model, te_loader, device, use_tta=True)
            oof_ps[va_i] = vps
            te_ps_folds.append(tps)
            np.savez_compressed(fnpz, val_ps=vps, test_ps=tps)
            print(f"  [{tag}] Fold {fold} ({(time.time()-ft0)/60:.1f}m) | Val 6Cls={accuracy_score(vts, vps.argmax(1))*100:.2f}% | Test 6Cls={accuracy_score(tts, tps.argmax(1))*100:.2f}%", flush=True)
            del model, ema, opt, best_st
            gc.collect(); torch.cuda.empty_cache()

        mean_tps = np.mean(te_ps_folds, axis=0)
        np.savez_compressed(ens_npz, oof_ps=oof_ps, test_ps=mean_tps, oof_ts=np.array(tv_s), test_ts=np.array(te_s))
        fsum = {
            "tag": tag, "wall_min": round((time.time() - t0) / 60.0, 2),
            "oof_sub6_acc": round(float(accuracy_score(tv_s, oof_ps.argmax(1))), 4),
            "oof_sub6_f1": round(float(f1_score(tv_s, oof_ps.argmax(1), average="macro")), 4),
            "test_sub6_acc": round(float(accuracy_score(te_s, mean_tps.argmax(1))), 4),
            "test_sub6_f1": round(float(f1_score(te_s, mean_tps.argmax(1), average="macro")), 4),
            "test_orig_acc": round(float(accuracy_score(np.array(te_s)[orig_mask], mean_tps.argmax(1)[orig_mask])), 4),
        }
        (fdir / "summary.json").write_text(json.dumps(fsum, indent=2))
        fam_res[tag] = fsum
        fam_oof_ps.append(oof_ps); fam_te_ps.append(mean_tps)
        print(f"=== {tag}: CV 6Cls={fsum['oof_sub6_acc']*100:.2f}% | Test 6Cls={fsum['test_sub6_acc']*100:.2f}% (Orig {fsum['test_orig_acc']*100:.2f}%) ===", flush=True)

    ens_oof_ps = np.mean(fam_oof_ps, axis=0)
    ens_te_ps = np.mean(fam_te_ps, axis=0)
    np.savez_compressed(OUT / "subtype_only_10model_probs.npz", oof_ps=ens_oof_ps, test_ps=ens_te_ps, oof_ts=np.array(tv_s), test_ts=np.array(te_s))

    # Paired McNemar & Bootstrap vs v7 Dual-Head Multi-Task (exact same 823 test images!)
    v7_ev = np.load(SUITE / "proposed_v2_improvement/v7_5fold_eva02_base_hub/ensemble_probs.npz")
    v7_di = np.load(SUITE / "proposed_v2_improvement/v7_5fold_dinov2_base_hub/ensemble_probs.npz")
    v7_ps = 0.5 * (v7_ev["test_ps"] + v7_di["test_ps"])
    ts_arr = np.array(te_s)
    c_dual = (v7_ps.argmax(1) == ts_arr).astype(int)
    c_sub = (ens_te_ps.argmax(1) == ts_arr).astype(int)
    b10 = int(((c_dual == 1) & (c_sub == 0)).sum())
    b01 = int(((c_dual == 0) & (c_sub == 1)).sum())
    p_mcn = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(ts_arr), size=(10000, len(ts_arr)))
    diffs = c_dual[idx].mean(1) - c_sub[idx].mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    summary = {
        "families": fam_res,
        "subtype_only_10model": {
            "oof_sub6_acc": round(float(accuracy_score(tv_s, ens_oof_ps.argmax(1))), 4),
            "oof_sub6_f1": round(float(f1_score(tv_s, ens_oof_ps.argmax(1), average="macro")), 4),
            "test_sub6_acc": round(float(accuracy_score(te_s, ens_te_ps.argmax(1))), 4),
            "test_sub6_f1": round(float(f1_score(te_s, ens_te_ps.argmax(1), average="macro")), 4),
            "test_orig_acc": round(float(accuracy_score(ts_arr[orig_mask], ens_te_ps.argmax(1)[orig_mask])), 4),
        },
        "paired_vs_v7_dual_head": {
            "dual_head_sub6_acc": round(float(c_dual.mean()), 4),
            "subtype_only_sub6_acc": round(float(c_sub.mean()), 4),
            "delta_dual_minus_subonly": round(float(c_dual.mean() - c_sub.mean()), 4),
            "boot_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "b10_dual_wins": b10, "b01_subonly_wins": b01,
            "mcnemar_p": p_mcn,
        },
    }
    out_file.write_text(json.dumps(summary, indent=2))
    print("\n=== PART B FOUNDATION 10-MODEL SUBTYPE-ONLY COMPLETE ===", flush=True)
    print(json.dumps(summary["subtype_only_10model"], indent=2), flush=True)
    print(json.dumps(summary["paired_vs_v7_dual_head"], indent=2), flush=True)
    return summary


def main():
    device = torch.device("cuda")
    d1_tr = load_dataset1_split("train")
    d1_va = load_dataset1_split("val")
    d1_te = load_dataset1_split("test")
    d2_tr, d2_va, d2_te = load_ds2_manifest()
    print("Starting 3-Way Multi-Task Control Suite on local RTX 4060 Ti (RAM-cached)...", flush=True)
    img_cache = build_ram_cache(d1_tr[0] + d1_va[0] + d1_te[0] + d2_tr[0] + d2_va[0] + d2_te[0])
    run_part_a_b0_3way(device, d1_tr, d1_va, d1_te, d2_tr, d2_va, d2_te, img_cache)
    run_part_b_foundation_subtype_only(device, d2_tr, d2_va, d2_te, img_cache)
    print("ALL 3-WAY MULTI-TASK CONTROLS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
