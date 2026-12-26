"""
Clinically Coherent 6-Class Taxonomy (MC + OC merged -> Cancer) + Clinical Binary Mapping (Cancer vs Benign)
trained directly on the 100% leak-free Dataset 2 Augmented 60-20-20 split (zero deleted test images, zero leakage).

Classes (6): CaS, CoS, Gum, Cancer (MC+OC), OLP, OT.
Models (all using Residual AttentionHubV2 Triplet->SE):
  1. v6_6cls_dinov2_hub   : vit_base_patch14_reg4_dinov2.lvd142m (224px)
  2. v6_6cls_eva02_hub    : eva02_base_patch14_448.mim_in22k_ft_in22k_in1k (224px)
  3. v6_6cls_effnetv2s_hub: tf_efficientnetv2_s.in21k_ft_in1k (256px)
  + Automatic 3-model & 2-model leak-free probability ensemble!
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST
from data.dataset import load_dataset1_split, load_dataset2_split, verify_leak_free_ds2
from models.custom_efficientnet.attention_hub import AttentionHubV2
from utils.common import get_device, set_seed

CLASSES6 = ["CaS", "CoS", "Gum", "Cancer", "OLP", "OT"]
MAP_7_TO_6 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, -1: -1}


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


class Clinical6ClassHubModel(nn.Module):
    def __init__(self, model_name: str, img_size: int = 224, is_vit: bool = True, dropout: float = 0.4):
        super().__init__()
        self.is_vit = is_vit
        kw = dict(pretrained=True, num_classes=0, drop_path_rate=0.2)
        if is_vit:
            kw["img_size"] = img_size
        self.encoder = timm.create_model(model_name, **kw)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            fmap, cls_tok = self._extract_spatial(dummy)
            c_dim = fmap.shape[1]
            out_dim = c_dim * (2 if cls_tok is not None else 1)

        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))

        self.head_binary = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 2),
        )
        self.head_subtype = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 6),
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
        for x, tb, ts in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                if use_tta:
                    views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
                    prob_b = sum(F.softmax(model(v)[0], dim=1) for v in views) / len(views)
                    prob_s = sum(F.softmax(model(v)[1], dim=1) for v in views) / len(views)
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


def run_one(name, model_name, img_size, is_vit, seed=42, bs=24):
    out_dir = SUITE / "proposed_v2_improvement" / name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metrics.json").exists():
        print(f"SKIP {name}/seed_{seed}", flush=True)
        return json.loads((out_dir / "metrics.json").read_text())

    verify_leak_free_ds2()
    set_seed(seed)
    device = get_device()

    ds1_tr_p, ds1_tr_b, ds1_tr_s = load_dataset1_split("train")
    ds1_va_p, ds1_va_b, ds1_va_s = load_dataset1_split("val")
    ds1_te_p, ds1_te_b, ds1_te_s = load_dataset1_split("test")

    # Clinical mapping (MC+OC -> binary 1, all others -> 0) + 6-class merged subtype
    ds2_tr_p, ds2_tr_b, ds2_tr_s7 = load_dataset2_split("train", clinical_mapping=True)
    ds2_va_p, ds2_va_b, ds2_va_s7 = load_dataset2_split("val", clinical_mapping=True)
    ds2_te_p, ds2_te_b, ds2_te_s7 = load_dataset2_split("test", clinical_mapping=True)

    ds2_tr_s = [MAP_7_TO_6[y] for y in ds2_tr_s7]
    ds2_va_s = [MAP_7_TO_6[y] for y in ds2_va_s7]
    ds2_te_s = [MAP_7_TO_6[y] for y in ds2_te_s7]

    tr_p, tr_b, tr_s = ds1_tr_p + ds2_tr_p, ds1_tr_b + ds2_tr_b, ds1_tr_s + ds2_tr_s
    va_p, va_b, va_s = ds1_va_p + ds2_va_p, ds1_va_b + ds2_va_b, ds1_va_s + ds2_va_s
    te_p, te_b, te_s = ds1_te_p + ds2_te_p, ds1_te_b + ds2_te_b, ds1_te_s + ds2_te_s

    model = Clinical6ClassHubModel(model_name=model_name, img_size=img_size, is_vit=is_vit, dropout=0.4).to(device)
    cfg = timm.data.resolve_model_data_config(model.encoder)
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    params_total = sum(p.numel() for p in model.parameters())

    tr_tfm, va_tfm = get_transforms(img_size, mean=mean, std=std)
    dl_kw = dict(batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
    va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
    te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

    crit_b = nn.CrossEntropyLoss(label_smoothing=0.05)
    crit_s = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.10)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    best_score = -1.0
    best_ep = -1
    best_src = "raw"
    best_path = out_dir / "best_model.pth"

    # Stage 1: 4-epoch warmup
    model.set_encoder_frozen(True)
    opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=2e-2)
    for ep in range(4):
        model.train()
        for x, tb, ts in tr_loader:
            x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
                lb = crit_b(ob, tb)
                ls = crit_s(os_, ts)
                if torch.isnan(ls):
                    ls = torch.tensor(0.0, device=device)
                loss = 0.5 * lb + 1.0 * ls
            scaler.scale(loss).backward()
            scaler.step(opt1)
            scaler.update()
        pb, tb_v, ps, ts_v = evaluate_loader(model, va_loader, device)
        print(f"[{name}] Warmup {ep+1}/4 | val_b={accuracy_score(tb_v, pb.argmax(1))*100:.2f}% val_s6={accuracy_score(ts_v, ps.argmax(1))*100:.2f}%", flush=True)

    # Stage 2: Unfreeze all + EMA
    model.set_encoder_frozen(False)
    ema = ModelEMA(model, decay=0.99)
    enc_params, head_params = [], []
    for pname, p in model.named_parameters():
        (enc_params if pname.startswith("encoder.") else head_params).append(p)

    lr_enc = 1.5e-5 if is_vit else 6e-5
    opt2 = optim.AdamW([
        {"params": enc_params, "lr": lr_enc},
        {"params": head_params, "lr": 3e-4},
    ], weight_decay=5e-2 if is_vit else 1e-2)
    max_epochs = 30
    sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max_epochs, eta_min=1e-6)
    no_impr = 0

    for ep in range(max_epochs):
        model.train()
        for x, tb, ts in tr_loader:
            x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
                lb = crit_b(ob, tb)
                ls = crit_s(os_, ts)
                if torch.isnan(ls):
                    ls = torch.tensor(0.0, device=device)
                loss = 0.5 * lb + 1.0 * ls
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt2)
            scaler.update()
            ema.update(model)
        sched2.step()

        pb_r, tb_v, ps_r, ts_v = evaluate_loader(model, va_loader, device)
        sc_r = float(f1_score(ts_v, ps_r.argmax(1), average="macro")) + 0.4 * float(accuracy_score(tb_v, pb_r.argmax(1)))
        pb_e, _, ps_e, _ = evaluate_loader(ema.ema, va_loader, device)
        sc_e = float(f1_score(ts_v, ps_e.argmax(1), average="macro")) + 0.4 * float(accuracy_score(tb_v, pb_e.argmax(1)))

        if sc_e >= sc_r:
            cur_sc, cur_pb, cur_ps, cur_src, cur_m = sc_e, pb_e, ps_e, "ema", ema.ema
        else:
            cur_sc, cur_pb, cur_ps, cur_src, cur_m = sc_r, pb_r, ps_r, "raw", model

        if cur_sc > best_score + 1e-4:
            best_score = cur_sc
            best_ep = ep + 1
            best_src = cur_src
            no_impr = 0
            torch.save(cur_m.state_dict(), best_path)
        else:
            no_impr += 1

        if (ep + 1) % 5 == 0 or ep == 0 or no_impr == 0:
            vb = accuracy_score(tb_v, cur_pb.argmax(1)) * 100
            vs = accuracy_score(ts_v, cur_ps.argmax(1)) * 100
            vf = f1_score(ts_v, cur_ps.argmax(1), average="macro")
            print(f"[{name}] Ep {ep+1:2d} ({cur_src}) | val_b={vb:.2f}% val_s6={vs:.2f}% val_f1={vf:.4f} | no_impr={no_impr}", flush=True)

        if no_impr >= 10:
            print(f"[{name}] Early stop at ep {ep+1} (best ep {best_ep}, {best_src})", flush=True)
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, use_tta=True)
    t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, use_tta=True)

    np.savez_compressed(
        out_dir / "test_probs.npz",
        val_pb=v_pb, val_tb=v_tb, val_ps=v_ps, val_ts=v_ts,
        test_pb=t_pb, test_tb=t_tb, test_ps=t_ps, test_ts=t_ts,
    )

    orig_names = load_orig_test_names()
    n1 = len(ds1_te_p)
    is_orig = np.array([os.path.basename(p) in orig_names for p in te_p[n1:]], dtype=bool)

    res = {
        "name": name, "seed": seed, "encoder": model_name, "params": params_total,
        "best_epoch": best_ep, "best_source": best_src, "wall_time_s": round(wall_s, 1),
        "val_tta4": {
            "binary_acc": round(float(accuracy_score(v_tb, v_pb.argmax(1))), 4),
            "subtype6_acc": round(float(accuracy_score(v_ts, v_ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(v_ts, v_ps.argmax(1), average="macro")), 4),
        },
        "test_tta4": {
            "binary_acc": round(float(accuracy_score(t_tb, t_pb.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(t_tb, t_pb[:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(t_ts, t_ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(t_ts, t_ps.argmax(1), average="macro")), 4),
            "subtype6_bal_acc": round(float(balanced_accuracy_score(t_ts, t_ps.argmax(1))), 4),
            "subtype6_mcc": round(float(matthews_corrcoef(t_ts, t_ps.argmax(1))), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(t_ts[is_orig], t_ps.argmax(1)[is_orig])), 4),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"DONE {name} | VAL b={res['val_tta4']['binary_acc']*100:.2f}% s6={res['val_tta4']['subtype6_acc']*100:.2f}% | "
        f"TEST b={res['test_tta4']['binary_acc']*100:.2f}% (AUC={res['test_tta4']['binary_auc']:.4f}) | "
        f"s6={res['test_tta4']['subtype6_acc']*100:.2f}% (F1={res['test_tta4']['subtype6_macro_f1']:.4f}, orig={res['test_tta4']['orig_only_subtype6_acc']*100:.2f}%) | {wall_s/60:.1f}m",
        flush=True,
    )
    del model, ema
    torch.cuda.empty_cache()
    return res


def main():
    specs = [
        ("v6_6cls_dinov2_hub", "vit_base_patch14_reg4_dinov2.lvd142m", 224, True, 24),
        ("v6_6cls_eva02_hub", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", 224, True, 24),
        ("v6_6cls_effnetv2s_hub", "tf_efficientnetv2_s.in21k_ft_in1k", 256, False, 32),
    ]
    results = [run_one(n, m, sz, iv, seed=42, bs=bs) for n, m, sz, iv, bs in specs]

    # Ensembles
    d1 = np.load(SUITE / "proposed_v2_improvement/v6_6cls_dinov2_hub/seed_42/test_probs.npz")
    d2 = np.load(SUITE / "proposed_v2_improvement/v6_6cls_eva02_hub/seed_42/test_probs.npz")
    d3 = np.load(SUITE / "proposed_v2_improvement/v6_6cls_effnetv2s_hub/seed_42/test_probs.npz")
    tb, ts = d1["test_tb"], d1["test_ts"]

    ensembles = {}
    for label, items in [("dinov2_eva02", [d1, d2]), ("dinov2_eva02_effnetv2s", [d1, d2, d3])]:
        pb = np.mean([x["test_pb"] for x in items], axis=0)
        ps = np.mean([x["test_ps"] for x in items], axis=0)
        ensembles[label] = {
            "binary_acc": round(float(accuracy_score(tb, pb.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(tb, pb[:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(ts, ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(ts, ps.argmax(1), average="macro")), 4),
        }
        print(f"\n=== 6-CLASS CLINICAL ENSEMBLE ({label}) ===", flush=True)
        print(json.dumps(ensembles[label], indent=2), flush=True)
        print(classification_report(ts, ps.argmax(1), target_names=CLASSES6, digits=4), flush=True)

    (SUITE / "proposed_v2_improvement/v6_6class_summary.json").write_text(
        json.dumps({"models": results, "ensembles": ensembles}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
