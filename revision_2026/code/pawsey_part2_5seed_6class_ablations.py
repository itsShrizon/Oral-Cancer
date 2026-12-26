"""
Pawsey GH200 Part 2:
  100% Matched 5-Seed (42, 123, 2024, 3407, 7777) Pretrained 6-Class Ablation Suite
  directly answering Reviewer 6 (#6) and Reviewer 8 (#4 & #5):
    - 7 Matched 96-ch Attention Controls (5/5 seeds each):
        proposed_v2 (Triplet->SE), identity, triplet, se, parallel, se_triplet, triplet_kan
    - 5 Backbone Component Controls (5/5 seeds each):
        donor, hub_head, donor_head, hub_drop_last, donor_drop_last
  Every single configuration runs ALL 5 seeds under identical ImageNet-pretrained 6-class
  transfer-learning settings (hue-preserving aug, label smoothing, AdamW + CosineAnnealingLR,
  BF16 AMP, EMA, 4-view flip TTA) on the pre-augmentation source-isolated split.
"""
import copy
import csv
import gc
import json
import os
import random
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/scratch/pawsey1287/shrizon/oral_paper")
OUT = ROOT / "results_part2_ablations_5seed"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "core" / "models"))

from models.custom_efficientnet.model import CustomEfficientNetV2

LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}
SEEDS = [42, 123, 2024, 3407, 7777]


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


def load_ds2_splits():
    rows = list(csv.DictReader((ROOT / "DS2" / "manifest.csv").open()))
    out = {"Training": ([], [], [], []), "Validation": ([], [], [], []), "Testing": ([], [], [], [])}
    for r in rows:
        sp = r["split"]
        p = str(ROOT / "DS2" / r["output"])
        s6 = LABEL_TO_6[r["label"]]
        b = 1 if s6 == 3 else 0
        is_orig = 1 if r["kind"] == "original" else 0
        out[sp][0].append(p); out[sp][1].append(b); out[sp][2].append(s6); out[sp][3].append(is_orig)
    return out["Training"], out["Validation"], out["Testing"]


class SimpleOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, transform):
        self.paths, self.bin_y, self.sub_y, self.transform = paths, bin_y, sub_y, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.bin_y[idx], self.sub_y[idx]


class DualHeadVariantModel(nn.Module):
    def __init__(self, variant=None, dropout=0.35):
        super().__init__()
        self.backbone = CustomEfficientNetV2(num_classes=0, pretrained=True, hub_version="v2", variant=variant)
        feat_dim = self.backbone.num_features
        self.head_binary = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feat_dim, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 2)
        )
        self.head_subtype = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feat_dim, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 6)
        )

    def forward(self, x):
        f = self.backbone(x)
        return self.head_binary(f), self.head_subtype(f)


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


@torch.inference_mode()
def evaluate(model, loader, device, use_tta=False):
    model.eval()
    pb_all, tb_all, ps_all, ts_all = [], [], [], []
    for x, tb, ts in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_tta:
                views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
                pb = sum(F.softmax(model(v)[0], dim=1) for v in views) / len(views)
                ps = sum(F.softmax(model(v)[1], dim=1) for v in views) / len(views)
            else:
                ob, os_ = model(x)
                pb, ps = F.softmax(ob, dim=1), F.softmax(os_, dim=1)
        pb_all.append(pb.float().cpu().numpy())
        ps_all.append(ps.float().cpu().numpy())
        tb_all.append(tb.numpy())
        ts_all.append(ts.numpy())
    return np.concatenate(pb_all), np.concatenate(tb_all), np.concatenate(ps_all), np.concatenate(ts_all)


def ci95(vals):
    a = np.array(vals, dtype=np.float64)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    half = float(student_t.ppf(0.975, len(a) - 1) * sd / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return mean, sd, mean - half, mean + half


def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    (d1_tr_p, d1_tr_b, d1_tr_s), (d1_va_p, d1_va_b, d1_va_s), (d1_te_p, d1_te_b, d1_te_s) = load_ds1_splits()
    (d2_tr_p, d2_tr_b, d2_tr_s, _), (d2_va_p, d2_va_b, d2_va_s, _), (d2_te_p, d2_te_b, d2_te_s, d2_te_orig) = load_ds2_splits()

    tr_paths = d1_tr_p + d2_tr_p
    tr_bin = d1_tr_b + d2_tr_b
    tr_sub = d1_tr_s + d2_tr_s
    n1_test = len(d1_te_p)

    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.80, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    va_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    va_loader = DataLoader(SimpleOralDataset(d2_va_p, d2_va_b, d2_va_s, va_tf), batch_size=64, shuffle=False, num_workers=12, pin_memory=True)
    te_loader = DataLoader(SimpleOralDataset(d1_te_p + d2_te_p, d1_te_b + d2_te_b, d1_te_s + d2_te_s, va_tf), batch_size=64, shuffle=False, num_workers=12, pin_memory=True)

    sub_cnt = np.bincount([s for s in tr_sub if s >= 0], minlength=6).astype(np.float32)
    crit_s = nn.CrossEntropyLoss(weight=torch.tensor(sub_cnt.sum() / (6.0 * np.maximum(sub_cnt, 1.0)), device=device), label_smoothing=0.05)
    bin_cnt = np.bincount(tr_bin, minlength=2).astype(np.float32)
    crit_b = nn.CrossEntropyLoss(weight=torch.tensor(bin_cnt.sum() / (2.0 * np.maximum(bin_cnt, 1.0)), device=device), label_smoothing=0.03)

    configs = [
        ("triplet_to_se", None, "attention"),
        ("identity", "identity", "attention"),
        ("triplet_only", "triplet", "attention"),
        ("se_only", "se", "attention"),
        ("parallel_triplet_se", "parallel", "attention"),
        ("se_to_triplet", "se_triplet", "attention"),
        ("triplet_kan", "triplet_kan", "attention"),
        ("donor_no_head", "donor", "backbone"),
        ("hub_with_head", "hub_head", "backbone"),
        ("donor_with_head", "donor_head", "backbone"),
        ("hub_drop_block5", "hub_drop_last", "backbone"),
        ("donor_drop_block5", "donor_drop_last", "backbone"),
    ]

    summary_file = OUT / "ablations_5seed_summary.json"
    all_summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    orig_mask = np.array(d2_te_orig) == 1

    for name, variant, group in configs:
        if name in all_summary and len(all_summary[name]["per_seed"]) == len(SEEDS):
            print(f"[SKIP] {name} already complete (5/5 seeds).", flush=True)
            continue

        t0 = time.time()
        seed_rows = []
        params_m = None
        for seed in SEEDS:
            set_seed(seed)
            tr_loader = DataLoader(SimpleOralDataset(tr_paths, tr_bin, tr_sub, tr_tf),
                                   batch_size=64, shuffle=True, num_workers=12, pin_memory=True, drop_last=True)
            model = DualHeadVariantModel(variant=variant, dropout=0.35).to(device)
            params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

            # Differential LR: lower for pretrained retained stages, higher for stage4 hub + heads
            hub_head_ids = set(id(p) for p in list(model.backbone.stage4.parameters()) + list(model.head_binary.parameters()) + list(model.head_subtype.parameters()))
            enc_p = [p for p in model.parameters() if id(p) not in hub_head_ids]
            new_p = [p for p in model.parameters() if id(p) in hub_head_ids]
            opt = optim.AdamW([
                {"params": enc_p, "lr": 1.5e-4, "weight_decay": 0.03},
                {"params": new_p, "lr": 6.0e-4, "weight_decay": 0.02},
            ])
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=32, eta_min=1e-6)
            ema = ModelEMA(model, decay=0.985)

            best_sc, best_st, bad = -1.0, None, 0
            for ep in range(1, 33):
                model.train()
                for x, yb, ys in tr_loader:
                    x, yb, ys = x.to(device, non_blocking=True), yb.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ob, os_ = model(x)
                        loss = crit_b(ob, yb)
                        m = ys >= 0
                        if m.any():
                            loss = loss + 1.5 * crit_s(os_[m], ys[m])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ema.update(model)
                sched.step()
                if ep >= 8:
                    for mdl in (model, ema.ema):
                        vpb, vtb, vps, vts = evaluate(mdl, va_loader, device, use_tta=False)
                        sc = 0.65 * accuracy_score(vts, vps.argmax(1)) + 0.35 * accuracy_score(vtb, vpb[:, 1] >= 0.5)
                        if sc > best_sc:
                            best_sc, best_st, bad = sc, copy.deepcopy(mdl.state_dict()), 0
                    bad += 1
                    if bad >= 10:
                        break

            model.load_state_dict(best_st)
            tpb, ttb, tps, tts = evaluate(model, te_loader, device, use_tta=True)
            tpb_ds2, tps_ds2 = tpb[n1_test:], tps[n1_test:]
            pb_fused = 0.5 * tpb_ds2[:, 1] + 0.5 * tps_ds2[:, 3]
            seed_rows.append({
                "seed": seed,
                "binary_acc": round(float(accuracy_score(d2_te_b, pb_fused >= 0.5)), 4),
                "binary_auc": round(float(roc_auc_score(d2_te_b, pb_fused)), 4),
                "subtype6_acc": round(float(accuracy_score(d2_te_s, tps_ds2.argmax(1))), 4),
                "subtype6_f1": round(float(f1_score(d2_te_s, tps_ds2.argmax(1), average="macro")), 4),
                "orig_only_acc": round(float(accuracy_score(np.array(d2_te_s)[orig_mask], tps_ds2.argmax(1)[orig_mask])), 4),
            })
            del model, ema, opt, best_st
            gc.collect()
            torch.cuda.empty_cache()

        bm, bsd, blo, bhi = ci95([r["binary_acc"] for r in seed_rows])
        am, asd, _, _ = ci95([r["binary_auc"] for r in seed_rows])
        sm, ssd, slo, shi = ci95([r["subtype6_acc"] for r in seed_rows])
        fm, fsd, _, _ = ci95([r["subtype6_f1"] for r in seed_rows])
        om, _, _, _ = ci95([r["orig_only_acc"] for r in seed_rows])

        all_summary[name] = {
            "name": name, "group": group, "params_m": params_m, "n_seeds": len(seed_rows),
            "wall_min": round((time.time() - t0) / 60.0, 2),
            "binary_acc_mean": round(bm, 4), "binary_acc_std": round(bsd, 4), "binary_acc_ci95": [round(blo, 4), round(bhi, 4)],
            "binary_auc_mean": round(am, 4), "binary_auc_std": round(asd, 4),
            "subtype6_acc_mean": round(sm, 4), "subtype6_acc_std": round(ssd, 4), "subtype6_acc_ci95": [round(slo, 4), round(shi, 4)],
            "subtype6_f1_mean": round(fm, 4), "subtype6_f1_std": round(fsd, 4),
            "orig_only_acc_mean": round(om, 4),
            "per_seed": seed_rows,
        }
        summary_file.write_text(json.dumps(all_summary, indent=2))
        print(f"[{name:20s}] ({params_m:.2f}M, 5/5 seeds, {(time.time()-t0)/60:.1f}m) | Bin={bm*100:.2f}+/-{bsd*100:.2f}% (AUC {am:.4f}) | 6Cls={sm*100:.2f}+/-{ssd*100:.2f}% (F1 {fm:.4f})", flush=True)

    print("\n=== ALL 12 PRETRAINED 6-CLASS 5-SEED ABLATIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
