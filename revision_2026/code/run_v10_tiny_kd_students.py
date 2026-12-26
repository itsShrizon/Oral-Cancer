"""
v10: Ultra-Lightweight (<6M params) Proposed Students with Knowledge Distillation (KD)
from our 100% leak-free v7 10-model OOF Teacher (5x EVA-02 + 5x DINOv2).

Zero leakage guarantee:
  - Teacher soft labels come ONLY from the v7 Out-of-Fold predictions on Training+Validation (3,292 DS2 images).
  - The 823-image Testing/ split is NEVER seen by the teacher or student during training.

3 Ultra-Lightweight Candidates (<6M params):
  1. kd_proposed_v2_b0       : Exact CustomEfficientNetV2 (AttentionHubV2 Triplet->SE, ~4.79M params, 18.5 MB)
  2. kd_convnext_atto_hub    : ConvNeXt-Atto + Residual AttentionHubV2 (~3.7M params, 14 MB!)
  3. kd_eva02_tiny_hub       : EVA-02-Tiny (MIM-IN22k) + Residual AttentionHubV2 (~5.8M params, 22 MB!)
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

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST, DS2_ROOT
from data.dataset import load_dataset1_split, verify_leak_free_ds2
from models.custom_efficientnet import CustomEfficientNetV2
from models.custom_efficientnet.attention_hub import AttentionHubV2
from utils.common import get_device, set_seed

LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}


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
        return (
            x,
            self.bin_y[idx],
            self.sub_y[idx],
            torch.from_numpy(self.soft_b[idx]),
            torch.from_numpy(self.soft_s[idx]),
            self.has_kd[idx],
        )


class TinyProposedV2Student(nn.Module):
    """Exact lightweight CustomEfficientNetV2 (AttentionHubV2 Triplet->SE, 4.79M params)."""
    def __init__(self, dropout=0.35):
        super().__init__()
        self.backbone = CustomEfficientNetV2(num_classes=0, pretrained=True, hub_version="v2")
        self.head_binary = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(192, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 2)
        )
        self.head_subtype = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(192, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 6)
        )

    def forward(self, x):
        f = self.backbone(x)
        return self.head_binary(f), self.head_subtype(f)


class TinyBackboneHubStudent(nn.Module):
    """Ultra-lightweight ConvNeXt-Atto (~3.7M) or EVA-02-Tiny (~5.8M) + Residual AttentionHubV2."""
    def __init__(self, model_name: str, is_vit: bool, img_size: int = 224, dropout: float = 0.35):
        super().__init__()
        self.is_vit = is_vit
        kw = dict(pretrained=True, num_classes=0, drop_path_rate=0.15)
        if is_vit:
            kw["img_size"] = img_size
        self.encoder = timm.create_model(model_name, **kw)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            fmap, cls_tok = self._extract_spatial(dummy)
            c_dim = fmap.shape[1]
            out_dim = c_dim + (cls_tok.shape[1] if cls_tok is not None else 0)

        hub_ch = min(128, c_dim)
        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, hub_ch, 1, bias=False), nn.BatchNorm2d(hub_ch), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=hub_ch, out_channels=hub_ch)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(hub_ch, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))

        self.head_binary = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 192), nn.GELU(), nn.Linear(192, 2)
        )
        self.head_subtype = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 192), nn.GELU(), nn.Linear(192, 6)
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

    def forward(self, x):
        fmap, cls_tok = self._extract_spatial(x)
        h = self.hub_proj_out(self.hub_v2(self.hub_proj_in(fmap)))
        fmap_att = fmap + self.hub_gamma * h
        pooled = fmap_att.mean(dim=(2, 3))
        vec = torch.cat([cls_tok, pooled], dim=1) if cls_tok is not None else pooled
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


def get_transforms(img_size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.10, scale=(0.02, 0.10)),
    ])
    va = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return tr, va


def evaluate_loader(model, loader, device, use_tta=False):
    model.eval()
    pb_all, tb_all, ps_all, ts_all = [], [], [], []
    with torch.inference_mode():
        for x, tb, ts, _, _, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                if use_tta:
                    views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
                    prob_b = sum(F.softmax(model(v)[0], dim=1) for v in views) / 4.0
                    prob_s = sum(F.softmax(model(v)[1], dim=1) for v in views) / 4.0
                else:
                    ob, os_ = model(x)
                    prob_b = F.softmax(ob, dim=1)
                    prob_s = F.softmax(os_, dim=1)
            pb_all.append(prob_b.float().cpu().numpy())
            tb_all.append(tb.numpy())
            mask = ts.numpy() != -1
            if mask.any():
                ps_all.append(prob_s.float().cpu().numpy()[mask])
                ts_all.append(ts.numpy()[mask])
    return np.concatenate(pb_all), np.concatenate(tb_all), np.concatenate(ps_all), np.concatenate(ts_all)


def load_data_with_teacher():
    # Load v7 10-model OOF teacher probabilities for Training+Validation (3,292 DS2 images)
    d1 = np.load(SUITE / "proposed_v2_improvement/v7_5fold_eva02_base_hub/ensemble_probs.npz")
    d2 = np.load(SUITE / "proposed_v2_improvement/v7_5fold_dinov2_base_hub/ensemble_probs.npz")
    oof_pb = 0.5 * (d1["oof_pb_ds2"] + d2["oof_pb_ds2"])
    oof_ps = 0.5 * (d1["oof_ps_ds2"] + d2["oof_ps_ds2"])

    tr_p, tr_b, tr_s, tr_sb, tr_ss = [], [], [], [], []
    va_p, va_b, va_s = [], [], []
    te_p, te_b, te_s, te_orig = [], [], [], []
    tv_idx = 0

    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fp = os.path.join(DS2_ROOT, r["output"].replace("/", os.sep))
            y6 = LABEL_TO_6[r["label"]]
            yb = 1 if y6 == 3 else 0
            if r["split"] == "Training":
                tr_p.append(fp); tr_b.append(yb); tr_s.append(y6)
                tr_sb.append(oof_pb[tv_idx]); tr_ss.append(oof_ps[tv_idx])
                tv_idx += 1
            elif r["split"] == "Validation":
                va_p.append(fp); va_b.append(yb); va_s.append(y6)
                tv_idx += 1
            else:
                te_p.append(fp); te_b.append(yb); te_s.append(y6); te_orig.append(r["kind"] == "original")

    d1_tr_p, d1_tr_b, d1_tr_s = load_dataset1_split("train")
    d1_va_p, d1_va_b, d1_va_s = load_dataset1_split("val")
    d1_te_p, d1_te_b, d1_te_s = load_dataset1_split("test")

    n_d1_tr = len(d1_tr_p)
    tr_p_all = d1_tr_p + tr_p
    tr_b_all = d1_tr_b + tr_b
    tr_s_all = d1_tr_s + tr_s
    tr_sb_all = np.vstack([np.zeros((n_d1_tr, 2), dtype=np.float32), np.array(tr_sb, dtype=np.float32)])
    tr_ss_all = np.vstack([np.zeros((n_d1_tr, 6), dtype=np.float32), np.array(tr_ss, dtype=np.float32)])
    tr_kd_all = [0] * n_d1_tr + [1] * len(tr_p)

    va_p_all, va_b_all, va_s_all = d1_va_p + va_p, d1_va_b + va_b, d1_va_s + va_s
    te_p_all, te_b_all, te_s_all = d1_te_p + te_p, d1_te_b + te_b, d1_te_s + te_s
    return (
        (tr_p_all, tr_b_all, tr_s_all, tr_sb_all, tr_ss_all, tr_kd_all),
        (va_p_all, va_b_all, va_s_all),
        (te_p_all, te_b_all, te_s_all, np.array(te_orig, dtype=bool), len(d1_te_p)),
    )


def run_student(name, kind, model_name=None, img_size=224, seed=42):
    out_dir = SUITE / "proposed_v2_improvement" / "v10_tiny_kd" / name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metrics.json").exists():
        print(f"SKIP {name}", flush=True)
        return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    verify_leak_free_ds2()
    set_seed(seed)
    device = get_device()
    (tr_p, tr_b, tr_s, tr_sb, tr_ss, tr_kd), (va_p, va_b, va_s), (te_p, te_b, te_s, te_orig, n1) = load_data_with_teacher()

    if kind == "proposed_v2":
        model = TinyProposedV2Student(dropout=0.35).to(device)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        model = TinyBackboneHubStudent(model_name, is_vit=(kind == "vit"), img_size=img_size, dropout=0.35).to(device)
        cfg = timm.data.resolve_model_data_config(model.encoder)
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))

    params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=0.99)
    tr_tfm, va_tfm = get_transforms(img_size, mean=mean, std=std)

    z_vb, z_vs, z_vk = np.zeros((len(va_p), 2), np.float32), np.zeros((len(va_p), 6), np.float32), [0] * len(va_p)
    z_tb, z_ts, z_tk = np.zeros((len(te_p), 2), np.float32), np.zeros((len(te_p), 6), np.float32), [0] * len(te_p)

    dl_kw = dict(batch_size=64, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(KDOralDataset(tr_p, tr_b, tr_s, tr_sb, tr_ss, tr_kd, tr_tfm), shuffle=True, **dl_kw)
    va_loader = DataLoader(KDOralDataset(va_p, va_b, va_s, z_vb, z_vs, z_vk, va_tfm), shuffle=False, **dl_kw)
    te_loader = DataLoader(KDOralDataset(te_p, te_b, te_s, z_tb, z_ts, z_tk, va_tfm), shuffle=False, **dl_kw)

    opt = optim.AdamW(model.parameters(), lr=2e-4 if kind == "proposed_v2" else 1.5e-4, weight_decay=2e-2)
    max_epochs = 50
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)
    crit_b = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_s = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_ep = -1
    no_impr = 0
    best_path = out_dir / "best_model.pth"
    t0 = time.time()

    for ep in range(max_epochs):
        model.train()
        for x, tb, ts, sb, ss, has_kd in tr_loader:
            x = x.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            ts = ts.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)
            ss = ss.to(device, non_blocking=True)
            has_kd = has_kd.to(device, non_blocking=True).bool()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
                lb = crit_b(ob, tb)
                ls = crit_s(os_, ts)
                if torch.isnan(ls):
                    ls = torch.tensor(0.0, device=device)

                # Knowledge Distillation loss against OOF teacher soft probabilities
                lkd = torch.tensor(0.0, device=device)
                if has_kd.any():
                    # Temperature-softened teacher targets (sharpened/softened via power 1/T)
                    T = 2.0
                    t_ps = (ss[has_kd].clamp(1e-6, 1.0) ** (1.0 / T))
                    t_ps = t_ps / t_ps.sum(dim=1, keepdim=True)
                    t_pb = (sb[has_kd].clamp(1e-6, 1.0) ** (1.0 / T))
                    t_pb = t_pb / t_pb.sum(dim=1, keepdim=True)

                    kl_s = F.kl_div(F.log_softmax(os_[has_kd] / T, dim=1), t_ps, reduction="batchmean") * (T * T)
                    kl_b = F.kl_div(F.log_softmax(ob[has_kd] / T, dim=1), t_pb, reduction="batchmean") * (T * T)
                    lkd = 0.6 * kl_b + 1.0 * kl_s

                loss = 0.5 * (0.6 * lb + 1.0 * ls) + 0.5 * lkd

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
        sched.step()

        pb_r, tb_v, ps_r, ts_v = evaluate_loader(model, va_loader, device, False)
        sc_r = float(f1_score(ts_v, ps_r.argmax(1), average="macro")) + 0.5 * float(accuracy_score(tb_v, pb_r.argmax(1)))
        pb_e, _, ps_e, _ = evaluate_loader(ema.ema, va_loader, device, False)
        sc_e = float(f1_score(ts_v, ps_e.argmax(1), average="macro")) + 0.5 * float(accuracy_score(tb_v, pb_e.argmax(1)))
        cur_sc, cur_m = (sc_e, ema.ema) if sc_e >= sc_r else (sc_r, model)

        if cur_sc > best_score + 1e-4:
            best_score = cur_sc
            best_ep = ep + 1
            no_impr = 0
            torch.save(cur_m.state_dict(), best_path)
        else:
            no_impr += 1
        if no_impr >= 12:
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, True)
    t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, True)

    ckpt_mb = round(best_path.stat().st_size / (1024 ** 2), 2)
    res = {
        "name": name, "params": params, "params_m": round(params / 1e6, 2), "ckpt_mb": ckpt_mb,
        "best_epoch": best_ep, "wall_min": round(wall_s / 60, 1),
        "val_binary_acc": round(float(accuracy_score(v_tb, v_pb.argmax(1))), 4),
        "val_subtype6_acc": round(float(accuracy_score(v_ts, v_ps.argmax(1))), 4),
        "test_binary_acc": round(float(accuracy_score(t_tb, t_pb.argmax(1))), 4),
        "test_binary_auc": round(float(roc_auc_score(t_tb, t_pb[:, 1])), 4),
        "test_subtype6_acc": round(float(accuracy_score(t_ts, t_ps.argmax(1))), 4),
        "test_subtype6_macro_f1": round(float(f1_score(t_ts, t_ps.argmax(1), average="macro")), 4),
        "test_orig_only_subtype6_acc": round(float(accuracy_score(t_ts[te_orig], t_ps.argmax(1)[te_orig])), 4),
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"DONE {name:24s} ({res['params_m']:4.2f}M, {ckpt_mb:4.1f}MB) | VAL b={res['val_binary_acc']*100:.2f}% s6={res['val_subtype6_acc']*100:.2f}% | "
        f"TEST b={res['test_binary_acc']*100:.2f}% (AUC={res['test_binary_auc']:.4f}) | "
        f"s6={res['test_subtype6_acc']*100:.2f}% (F1={res['test_subtype6_macro_f1']:.4f}, orig={res['test_orig_only_subtype6_acc']*100:.2f}%) | {res['wall_min']:.1f}m",
        flush=True,
    )
    del model, ema, opt, tr_loader, va_loader, te_loader
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    results = [
        run_student("kd_proposed_v2_b0", "proposed_v2", None, img_size=224),
        run_student("kd_convnext_atto_hub", "cnn", "convnext_atto.d2_in1k", img_size=224),
        run_student("kd_eva02_tiny_hub", "vit", "eva02_tiny_patch14_336.mim_in22k_ft_in1k", img_size=224),
    ]
    out = SUITE / "proposed_v2_improvement/v10_tiny_kd/summary.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out}", flush=True)


if __name__ == "__main__":
    main()
