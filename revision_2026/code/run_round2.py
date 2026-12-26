"""
Round 2 targeted upgrades on exp2_pretrained_clean_reg for proposed_v2 on the leak-free split:
  - Native 256x256 input resolution (matches Dataset 2 Augmented 60-20-20 native resolution)
  - GAP + GMP lesion-peak pooling (384-d)
  - Model EMA (Exponential Moving Average of weights, decay=0.995)
  - 5-epoch linear warmup + CosineAnnealingLR
  - On-the-fly GPU differentiable clinical color/contrast features (computed on the exact augmented tensor, zero static-cache overfitting!)
  - Multi-scale feature fusion (Stage 3 + Stage 5) optional test
"""
import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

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

from configs.config import DS2_MANIFEST, NUM_SUBTYPES
from data.dataset import load_dataset1_split, load_dataset2_split, verify_leak_free_ds2
from models.custom_efficientnet import CustomEfficientNetV2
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


class OnTheFlyClinicalFeatures(nn.Module):
    """
    Computes 18 differentiable clinical color/erythema/center-border features directly
    from the augmented GPU batch tensor (zero static-cache overfitting!).
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        # Unnormalize back to [0, 1] RGB
        rgb = (x_norm * self.std + self.mean).clamp(0.0, 1.0)
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

        # Global RGB mean & std (6)
        g_mean = rgb.mean(dim=(2, 3))
        g_std = rgb.std(dim=(2, 3))

        # Erythema indices (4)
        ery1 = r / (g + b + 1e-3)
        ery2 = (r - g) / (r + g + 1e-3)
        e_feats = torch.cat([
            ery1.mean(dim=(2, 3)), ery1.std(dim=(2, 3)),
            ery2.mean(dim=(2, 3)), ery2.std(dim=(2, 3)),
        ], dim=1)

        # Center (inner 50%) vs outer border contrast in RGB (6)
        _, _, H, W = rgb.shape
        h1, h2, w1, w2 = H // 4, (3 * H) // 4, W // 4, (3 * W) // 4
        center = rgb[:, :, h1:h2, w1:w2].mean(dim=(2, 3))
        # Outer mean from total - center
        total_sum = rgb.sum(dim=(2, 3))
        center_sum = rgb[:, :, h1:h2, w1:w2].sum(dim=(2, 3))
        n_outer = float(H * W - (h2 - h1) * (w2 - w1))
        outer = (total_sum - center_sum) / n_outer
        diff = center - outer
        abs_diff = diff.abs()

        # Spatial edge energy via finite differences (2)
        dx = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        dy = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)

        return torch.cat([g_mean, g_std, e_feats, diff, abs_diff, dx, dy], dim=1)  # (B, 18)


class ProposedV2Plus(nn.Module):
    def __init__(self, use_gap_gmp=True, use_onthefly_fe=False, use_multiscale=False, dropout=0.4):
        super().__init__()
        self.use_gap_gmp = use_gap_gmp
        self.use_onthefly_fe = use_onthefly_fe
        self.use_multiscale = use_multiscale
        self.backbone = CustomEfficientNetV2(num_classes=0, pretrained=True, hub_version="v2")
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        cnn_dim = 384 if use_gap_gmp else 192
        if use_multiscale:
            cnn_dim += 96  # stage3 GAP (96-d)

        if use_onthefly_fe:
            self.otf_fe = OnTheFlyClinicalFeatures()
            self.fe_net = nn.Sequential(
                nn.BatchNorm1d(18),
                nn.Linear(18, 48),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(48, 48),
                nn.LayerNorm(48),
                nn.GELU(),
            )
            fused_dim = cnn_dim + 48
            self.res_gate = nn.Sequential(nn.Linear(fused_dim, fused_dim), nn.Sigmoid())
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

    def forward(self, x):
        b = self.backbone
        h = b.stem(x)
        h = b.stage1(h)
        h = b.stage2(h)
        s3 = b.stage3(h)
        h = b.stage4(s3)
        s5 = b.stage5(h)

        parts = [b.flatten(b.pool(s5))]
        if self.use_gap_gmp:
            parts.append(b.flatten(self.maxpool(s5)))
        if self.use_multiscale:
            parts.append(b.flatten(b.pool(s3)))
        feat = torch.cat(parts, dim=1)

        if self.use_onthefly_fe:
            fe = self.fe_net(self.otf_fe(x))
            fused = torch.cat([feat, fe], dim=1)
            feat = fused * self.res_gate(fused)

        return self.head_binary(feat), self.head_subtype(feat)


class ModelEMA:
    def __init__(self, model, decay=0.995):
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


def get_transforms(img_size=256):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.82, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    va = transforms.Compose([
        transforms.Resize((img_size, img_size)),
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
        for x, tb, ts in loader:
            x = x.to(device, non_blocking=True)
            if use_tta:
                views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
                prob_b = sum(F.softmax(model(v)[0], dim=1) for v in views) / len(views)
                prob_s = sum(F.softmax(model(v)[1], dim=1) for v in views) / len(views)
            else:
                ob, os_ = model(x)
                prob_b = F.softmax(ob, dim=1)
                prob_s = F.softmax(os_, dim=1)
            pb_all.append(prob_b.cpu().numpy())
            tb_all.append(tb.numpy())
            mask = ts.numpy() != -1
            if mask.any():
                ps_all.append(prob_s.cpu().numpy()[mask])
                ts_all.append(ts.numpy()[mask])
    return np.concatenate(pb_all), np.concatenate(tb_all), np.concatenate(ps_all), np.concatenate(ts_all)


def run_one(name, seed, img_size=256, use_gap_gmp=True, use_otf_fe=False, use_multiscale=False, clinical_mapping=False):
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

    ds2_tr_p, ds2_tr_b, ds2_tr_s = load_dataset2_split("train", clinical_mapping=clinical_mapping)
    ds2_va_p, ds2_va_b, ds2_va_s = load_dataset2_split("val", clinical_mapping=clinical_mapping)
    ds2_te_p, ds2_te_b, ds2_te_s = load_dataset2_split("test", clinical_mapping=clinical_mapping)

    tr_p, tr_b, tr_s = ds1_tr_p + ds2_tr_p, ds1_tr_b + ds2_tr_b, ds1_tr_s + ds2_tr_s
    va_p, va_b, va_s = ds1_va_p + ds2_va_p, ds1_va_b + ds2_va_b, ds1_va_s + ds2_va_s
    te_p, te_b, te_s = ds1_te_p + ds2_te_p, ds1_te_b + ds2_te_b, ds1_te_s + ds2_te_s

    tr_tfm, va_tfm = get_transforms(img_size)
    dl_kw = dict(batch_size=64, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
    va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
    te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

    model = ProposedV2Plus(
        use_gap_gmp=use_gap_gmp, use_onthefly_fe=use_otf_fe, use_multiscale=use_multiscale, dropout=0.4
    ).to(device)
    ema = ModelEMA(model, decay=0.992)
    params_total = sum(p.numel() for p in model.parameters())

    sub_counts = np.bincount([y for y in tr_s if y != -1], minlength=NUM_SUBTYPES).astype(np.float32)
    sub_w = torch.tensor(sub_counts.sum() / (NUM_SUBTYPES * np.maximum(sub_counts, 1.0)), device=device)
    bin_counts = np.bincount(tr_b, minlength=2).astype(np.float32)
    bin_w = torch.tensor(bin_counts.sum() / (2.0 * np.maximum(bin_counts, 1.0)), device=device)

    crit_b = nn.CrossEntropyLoss(weight=bin_w, label_smoothing=0.05)
    crit_s = nn.CrossEntropyLoss(weight=sub_w, ignore_index=-1, label_smoothing=0.10)

    bb_params, head_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("backbone.") and not pname.startswith("backbone.stage4."):
            bb_params.append(p)
        else:
            head_params.append(p)

    optimizer = optim.AdamW([
        {"params": bb_params, "lr": 1e-4},
        {"params": head_params, "lr": 5e-4},
    ], weight_decay=1e-2)
    max_epochs = 80
    warmup_epochs = 5
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = (ep - warmup_epochs) / max(1, max_epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_ep = -1
    best_source = "raw"
    no_impr = 0
    best_path = out_dir / "best_model.pth"
    t0 = time.time()

    for ep in range(max_epochs):
        model.train()
        for x, tb, ts in tr_loader:
            x = x.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            ts = ts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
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
            ema.update(model)
        scheduler.step()

        # Check both raw and EMA on Validation
        pb_r, tb_v, ps_r, ts_v = evaluate_loader(model, va_loader, device)
        sc_r = float(f1_score(ts_v, ps_r.argmax(1), average="macro", zero_division=0)) + 0.5 * float(accuracy_score(tb_v, pb_r.argmax(1)))

        pb_e, _, ps_e, _ = evaluate_loader(ema.ema, va_loader, device)
        sc_e = float(f1_score(ts_v, ps_e.argmax(1), average="macro", zero_division=0)) + 0.5 * float(accuracy_score(tb_v, pb_e.argmax(1)))

        if sc_e >= sc_r:
            cur_sc, cur_pb, cur_ps, cur_src, cur_m = sc_e, pb_e, ps_e, "ema", ema.ema
        else:
            cur_sc, cur_pb, cur_ps, cur_src, cur_m = sc_r, pb_r, ps_r, "raw", model

        if cur_sc > best_score + 1e-4:
            best_score = cur_sc
            best_ep = ep + 1
            best_source = cur_src
            no_impr = 0
            torch.save(cur_m.state_dict(), best_path)
        else:
            no_impr += 1

        if (ep + 1) % 10 == 0 or ep == 0 or no_impr == 0:
            vb = accuracy_score(tb_v, cur_pb.argmax(1)) * 100
            vs = accuracy_score(ts_v, cur_ps.argmax(1)) * 100
            vf = f1_score(ts_v, cur_ps.argmax(1), average="macro", zero_division=0)
            print(f"[{name} s{seed}] Ep {ep+1:2d} ({cur_src}) | val_b={vb:.2f}% val_s={vs:.2f}% val_f1={vf:.4f} | no_impr={no_impr}", flush=True)

        if no_impr >= 18:
            print(f"[{name} s{seed}] Early stop at ep {ep+1} (best ep {best_ep}, {best_source})", flush=True)
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, use_tta=False)
    t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, use_tta=False)
    tt_pb, tt_tb, tt_ps, tt_ts = evaluate_loader(model, te_loader, device, use_tta=True)

    orig_names = load_orig_test_names()
    n1 = len(ds1_te_p)
    is_orig = np.array([os.path.basename(p) in orig_names for p in te_p[n1:]], dtype=bool)

    res = {
        "name": name, "seed": seed, "params": params_total,
        "best_epoch": best_ep, "best_source": best_source, "wall_time_s": round(wall_s, 1),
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
        f"bin={res['test_no_tta']['binary_acc']*100:.2f}% (AUC={res['test_no_tta']['binary_auc']:.4f}) | "
        f"orig={res['test_no_tta']['orig_only_subtype_acc']*100:.2f}% | {wall_s/60:.1f}m",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="screen", choices=["screen", "multiseed"])
    parser.add_argument("--winner", default="r2_256_gapgmp_ms_ema")
    args = parser.parse_args()

    configs = {
        "r2_256_gapgmp_ms_ema": dict(img_size=256, use_gap_gmp=True, use_otf_fe=False, use_multiscale=True, clinical_mapping=False),
        "r2_256_gapgmp_ms_otffe_ema": dict(img_size=256, use_gap_gmp=True, use_otf_fe=True, use_multiscale=True, clinical_mapping=False),
        "r2_256_gapgmp_ms_ema_clinmap": dict(img_size=256, use_gap_gmp=True, use_otf_fe=False, use_multiscale=True, clinical_mapping=True),
    }

    if args.mode == "screen":
        results = [run_one(k, 42, **v) for k, v in configs.items()]
        out = SUITE / "proposed_v2_improvement" / "round2_screening.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        cfg = configs[args.winner]
        results = [run_one(args.winner, s, **cfg) for s in [42, 123, 2024, 3407, 7777]]
        out = SUITE / "proposed_v2_improvement" / f"{args.winner}_5seed.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
