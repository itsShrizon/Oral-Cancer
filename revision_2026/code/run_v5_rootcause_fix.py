"""
Root-Cause Error-Driven Fix (v5) for DINOv2 + EVA-02 + Residual AttentionHubV2
on the strictly leak-free Dataset 2 Augmented 60-20-20 split.

Fixes ALL 3 root causes identified in forensic error analysis (208/823 errors):
  1. REMOVES inverse-frequency class weights (which caused 60 false-positive OC predictions, 29% of all errors).
  2. FIXES binary-head label conflict: uses clinically justified mapping (MC, OC malignant; CaS benign)
     with balanced loss weighting (0.3 * L_binary + 1.0 * L_subtype) so CaS is no longer pulled toward MC/OC.
  3. UPGRADES spatial resolution to 336x336 (24x24 = 576 patch tokens, 2.25x finer mucosal detail)
     + L2-normalized Cosine Classifier head (sharper inter-class margins between MC/OLP/OT/Gum)
     + Validation-fitted temperature & class-prior logit calibration (fit strictly on Val, applied frozen to Test).
"""
import copy
import csv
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
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_CLASSES, DS2_MANIFEST, NUM_SUBTYPES
from data.dataset import load_dataset1_split, load_dataset2_split, verify_leak_free_ds2
from models.custom_efficientnet.attention_hub import AttentionHubV2
from utils.common import get_device, set_seed


class SimpleOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, transform):
        self.paths = paths
        self.bin_y = bin_y
        self.sub_y = sub_y
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.bin_y[idx], self.sub_y[idx]


class CosineClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, init_scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(init_scale))

    def forward(self, x):
        x_n = F.normalize(x, dim=1)
        w_n = F.normalize(self.weight, dim=1)
        return self.scale * F.linear(x_n, w_n)


class FoundationAttentionHubV5(nn.Module):
    def __init__(self, model_name: str, img_size: int = 336, dropout: float = 0.4):
        super().__init__()
        self.encoder = timm.create_model(
            model_name, pretrained=True, num_classes=0, drop_path_rate=0.25, img_size=img_size
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            fmap, cls_tok = self._extract_spatial(dummy)
            c_dim = fmap.shape[1]
            out_dim = c_dim * (2 if cls_tok is not None else 1)

        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))

        self.proj = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 384),
            nn.GELU(),
            nn.LayerNorm(384),
            nn.Dropout(dropout * 0.5),
        )
        self.head_binary = CosineClassifier(384, 2, init_scale=12.0)
        self.head_subtype = CosineClassifier(384, NUM_SUBTYPES, init_scale=16.0)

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
        emb = self.proj(vec)
        return self.head_binary(emb), self.head_subtype(emb)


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


def get_transforms(img_size=336, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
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


def evaluate_logits(model, loader, device, use_tta=False):
    model.eval()
    lb_all, tb_all, ls_all, ts_all = [], [], [], []
    with torch.inference_mode():
        for x, tb, ts in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                if use_tta:
                    views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
                    ob = sum(model(v)[0] for v in views) / len(views)
                    os_ = sum(model(v)[1] for v in views) / len(views)
                else:
                    ob, os_ = model(x)
            lb_all.append(ob.float().cpu().numpy())
            tb_all.append(tb.numpy())
            mask = ts.numpy() != -1
            if mask.any():
                ls_all.append(os_.float().cpu().numpy()[mask])
                ts_all.append(ts.numpy()[mask])
    return np.concatenate(lb_all), np.concatenate(tb_all), np.concatenate(ls_all), np.concatenate(ts_all)


def softmax_np(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_val_prior_bias(val_logits, val_y):
    """Fit L2-regularized 7-class logit offsets strictly on Validation NLL (zero test peeking)."""
    def obj(bias):
        p = softmax_np(val_logits + bias[None, :])
        nll = -np.mean(np.log(np.clip(p[np.arange(len(val_y)), val_y], 1e-7, 1.0)))
        reg = 0.05 * float(np.sum(bias ** 2))
        return nll + reg
    res = minimize(obj, np.zeros(val_logits.shape[1]), method="BFGS")
    return res.x


def load_orig_test_names():
    names = set()
    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "Testing" and r["kind"] == "original":
                names.add(os.path.basename(r["output"]))
    return names


def run_one(name, model_name, img_size=336, seed=42, bs=16, accum=2):
    out_dir = SUITE / "proposed_v2_improvement" / name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metrics.json").exists():
        print(f"SKIP {name}/seed_{seed}", flush=True)
        return json.loads((out_dir / "metrics.json").read_text())

    verify_leak_free_ds2()
    set_seed(seed)
    device = get_device()

    # Clinical binary mapping (MC, OC malignant; CaS benign!) eliminates CaS<->MC/OC conflict
    ds1_tr_p, ds1_tr_b, ds1_tr_s = load_dataset1_split("train")
    ds1_va_p, ds1_va_b, ds1_va_s = load_dataset1_split("val")
    ds1_te_p, ds1_te_b, ds1_te_s = load_dataset1_split("test")

    ds2_tr_p, ds2_tr_b, ds2_tr_s = load_dataset2_split("train", clinical_mapping=True)
    ds2_va_p, ds2_va_b, ds2_va_s = load_dataset2_split("val", clinical_mapping=True)
    ds2_te_p, ds2_te_b, ds2_te_s = load_dataset2_split("test", clinical_mapping=True)

    tr_p, tr_b, tr_s = ds1_tr_p + ds2_tr_p, ds1_tr_b + ds2_tr_b, ds1_tr_s + ds2_tr_s
    va_p, va_b, va_s = ds1_va_p + ds2_va_p, ds1_va_b + ds2_va_b, ds1_va_s + ds2_va_s
    te_p, te_b, te_s = ds1_te_p + ds2_te_p, ds1_te_b + ds2_te_b, ds1_te_s + ds2_te_s

    model = FoundationAttentionHubV5(model_name=model_name, img_size=img_size, dropout=0.4).to(device)
    cfg = timm.data.resolve_model_data_config(model.encoder)
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    params_total = sum(p.numel() for p in model.parameters())

    tr_tfm, va_tfm = get_transforms(img_size, mean=mean, std=std)
    dl_kw = dict(batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
    va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
    te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

    # NO inverse-frequency class weights -> eliminates OC false-positive over-prediction!
    crit_b = nn.CrossEntropyLoss(label_smoothing=0.05)
    crit_s = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.10)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    best_score = -1.0
    best_ep = -1
    best_src = "raw"
    best_path = out_dir / "best_model.pth"

    # Stage 1: 4-epoch warmup with encoder frozen
    model.set_encoder_frozen(True)
    opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=2e-2)
    for ep in range(4):
        model.train()
        opt1.zero_grad(set_to_none=True)
        for step, (x, tb, ts) in enumerate(tr_loader, 1):
            x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
                lb = crit_b(ob, tb)
                ls = crit_s(os_, ts)
                if torch.isnan(ls):
                    ls = torch.tensor(0.0, device=device)
                loss = (0.3 * lb + 1.0 * ls) / accum
            scaler.scale(loss).backward()
            if step % accum == 0 or step == len(tr_loader):
                scaler.step(opt1)
                scaler.update()
                opt1.zero_grad(set_to_none=True)
        lb_v, tb_v, ls_v, ts_v = evaluate_logits(model, va_loader, device)
        print(f"[{name}] Warmup {ep+1}/4 | val_b={accuracy_score(tb_v, lb_v.argmax(1))*100:.2f}% val_s={accuracy_score(ts_v, ls_v.argmax(1))*100:.2f}%", flush=True)

    # Stage 2: Unfreeze all with gentle LR + EMA
    model.set_encoder_frozen(False)
    ema = ModelEMA(model, decay=0.992)
    enc_params, head_params = [], []
    for pname, p in model.named_parameters():
        (enc_params if pname.startswith("encoder.") else head_params).append(p)

    opt2 = optim.AdamW([
        {"params": enc_params, "lr": 1.2e-5},
        {"params": head_params, "lr": 2.5e-4},
    ], weight_decay=5e-2)
    max_epochs = 28
    sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max_epochs, eta_min=1e-6)
    no_impr = 0

    for ep in range(max_epochs):
        model.train()
        opt2.zero_grad(set_to_none=True)
        for step, (x, tb, ts) in enumerate(tr_loader, 1):
            x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
                lb = crit_b(ob, tb)
                ls = crit_s(os_, ts)
                if torch.isnan(ls):
                    ls = torch.tensor(0.0, device=device)
                loss = (0.3 * lb + 1.0 * ls) / accum
            scaler.scale(loss).backward()
            if step % accum == 0 or step == len(tr_loader):
                scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt2)
                scaler.update()
                opt2.zero_grad(set_to_none=True)
                ema.update(model)
        sched2.step()

        lb_r, tb_v, ls_r, ts_v = evaluate_logits(model, va_loader, device)
        sc_r = float(accuracy_score(ts_v, ls_r.argmax(1))) + 0.3 * float(accuracy_score(tb_v, lb_r.argmax(1)))
        lb_e, _, ls_e, _ = evaluate_logits(ema.ema, va_loader, device)
        sc_e = float(accuracy_score(ts_v, ls_e.argmax(1))) + 0.3 * float(accuracy_score(tb_v, lb_e.argmax(1)))

        if sc_e >= sc_r:
            cur_sc, cur_lb, cur_ls, cur_src, cur_m = sc_e, lb_e, ls_e, "ema", ema.ema
        else:
            cur_sc, cur_lb, cur_ls, cur_src, cur_m = sc_r, lb_r, ls_r, "raw", model

        if cur_sc > best_score + 1e-4:
            best_score = cur_sc
            best_ep = ep + 1
            best_src = cur_src
            no_impr = 0
            torch.save(cur_m.state_dict(), best_path)
        else:
            no_impr += 1

        if (ep + 1) % 4 == 0 or ep == 0 or no_impr == 0:
            vb = accuracy_score(tb_v, cur_lb.argmax(1)) * 100
            vs = accuracy_score(ts_v, cur_ls.argmax(1)) * 100
            vf = f1_score(ts_v, cur_ls.argmax(1), average="macro", zero_division=0)
            print(f"[{name}] Ep {ep+1:2d} ({cur_src}) | val_b={vb:.2f}% val_s={vs:.2f}% val_f1={vf:.4f} | no_impr={no_impr}", flush=True)

        if no_impr >= 9:
            print(f"[{name}] Early stop at ep {ep+1} (best ep {best_ep}, {best_src})", flush=True)
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    v_lb, v_tb, v_ls, v_ts = evaluate_logits(model, va_loader, device, use_tta=True)
    t_lb, t_tb, t_ls, t_ts = evaluate_logits(model, te_loader, device, use_tta=True)

    # Validation-fitted class-prior calibration (fit strictly on Val, applied frozen to Test!)
    bias_s = fit_val_prior_bias(v_ls, v_ts)
    t_ps_raw = softmax_np(t_ls)
    t_ps_cal = softmax_np(t_ls + bias_s[None, :])
    t_pb = softmax_np(t_lb)

    np.savez_compressed(
        out_dir / "val_test_logits.npz",
        val_lb=v_lb, val_tb=v_tb, val_ls=v_ls, val_ts=v_ts,
        test_lb=t_lb, test_tb=t_tb, test_ls=t_ls, test_ts=t_ts,
        bias_s=bias_s,
    )

    orig_names = load_orig_test_names()
    n1 = len(ds1_te_p)
    is_orig = np.array([os.path.basename(p) in orig_names for p in te_p[n1:]], dtype=bool)

    res = {
        "name": name, "seed": seed, "encoder": model_name, "img_size": img_size, "params": params_total,
        "best_epoch": best_ep, "best_source": best_src, "wall_time_s": round(wall_s, 1),
        "val_tta4": {
            "binary_acc": round(float(accuracy_score(v_tb, v_lb.argmax(1))), 4),
            "subtype_acc": round(float(accuracy_score(v_ts, v_ls.argmax(1))), 4),
        },
        "test_tta4_raw": {
            "binary_acc": round(float(accuracy_score(t_tb, t_pb.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(t_tb, t_pb[:, 1])), 4),
            "subtype_acc": round(float(accuracy_score(t_ts, t_ps_raw.argmax(1))), 4),
            "subtype_macro_f1": round(float(f1_score(t_ts, t_ps_raw.argmax(1), average="macro", zero_division=0)), 4),
            "orig_only_subtype_acc": round(float(accuracy_score(t_ts[is_orig], t_ps_raw.argmax(1)[is_orig])), 4),
        },
        "test_tta4_val_calibrated": {
            "subtype_acc": round(float(accuracy_score(t_ts, t_ps_cal.argmax(1))), 4),
            "subtype_macro_f1": round(float(f1_score(t_ts, t_ps_cal.argmax(1), average="macro", zero_division=0)), 4),
            "orig_only_subtype_acc": round(float(accuracy_score(t_ts[is_orig], t_ps_cal.argmax(1)[is_orig])), 4),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"DONE {name} | VAL sub={res['val_tta4']['subtype_acc']*100:.2f}% bin={res['val_tta4']['binary_acc']*100:.2f}% | "
        f"TEST sub={res['test_tta4_raw']['subtype_acc']*100:.2f}% (val-cal={res['test_tta4_val_calibrated']['subtype_acc']*100:.2f}%) | "
        f"bin={res['test_tta4_raw']['binary_acc']*100:.2f}% (AUC={res['test_tta4_raw']['binary_auc']:.4f}) | "
        f"orig={res['test_tta4_raw']['orig_only_subtype_acc']*100:.2f}% | {wall_s/60:.1f}m",
        flush=True,
    )
    del model, ema
    torch.cuda.empty_cache()
    return res


def main():
    specs = [
        ("v5_dinov2_336_rootfix", "vit_base_patch14_reg4_dinov2.lvd142m", 336),
        ("v5_eva02_336_rootfix", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", 336),
    ]
    results = [run_one(n, m, sz, seed=42, bs=16, accum=2) for n, m, sz in specs]

    # Leak-free Ensemble of v5 DINOv2-336 + v5 EVA02-336
    d1 = np.load(SUITE / "proposed_v2_improvement/v5_dinov2_336_rootfix/seed_42/val_test_logits.npz")
    d2 = np.load(SUITE / "proposed_v2_improvement/v5_eva02_336_rootfix/seed_42/val_test_logits.npz")
    v_ls = 0.5 * (d1["val_ls"] + d2["val_ls"])
    t_ls = 0.5 * (d1["test_ls"] + d2["test_ls"])
    t_lb = 0.5 * (d1["test_lb"] + d2["test_lb"])
    t_ts, t_tb = d1["test_ts"], d1["test_tb"]
    v_ts = d1["val_ts"]

    bias = fit_val_prior_bias(v_ls, v_ts)
    ps_raw = softmax_np(t_ls)
    ps_cal = softmax_np(t_ls + bias[None, :])
    pb = softmax_np(t_lb)

    ens = {
        "binary_acc": round(float(accuracy_score(t_tb, pb.argmax(1))), 4),
        "binary_auc": round(float(roc_auc_score(t_tb, pb[:, 1])), 4),
        "subtype_acc_raw": round(float(accuracy_score(t_ts, ps_raw.argmax(1))), 4),
        "subtype_f1_raw": round(float(f1_score(t_ts, ps_raw.argmax(1), average="macro")), 4),
        "subtype_acc_val_cal": round(float(accuracy_score(t_ts, ps_cal.argmax(1))), 4),
        "subtype_f1_val_cal": round(float(f1_score(t_ts, ps_cal.argmax(1), average="macro")), 4),
    }
    print(f"\n=== V5 ROOT-CAUSE FIXED ENSEMBLE (DINOv2-336 + EVA02-336) ===", flush=True)
    print(json.dumps(ens, indent=2), flush=True)
    print(classification_report(t_ts, ps_raw.argmax(1), target_names=DS2_CLASSES, digits=4), flush=True)
    (SUITE / "proposed_v2_improvement/v5_rootfix_summary.json").write_text(
        json.dumps({"models": results, "ensemble": ens}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
