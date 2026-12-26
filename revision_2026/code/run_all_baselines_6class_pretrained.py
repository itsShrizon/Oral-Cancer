"""
Unified, 100% leak-free 6-class clinical benchmark (MC+OC merged -> Cancer; CaS benign)
for ALL 11 paper baseline models under identical ImageNet-pretrained transfer-learning settings
(hue-preserving aug, label smoothing, AdamW + CosineAnnealingLR, AMP FP16, 4-view flip TTA).

Exact pre-augmentation leak-free split (zero overlap between unique source images):
  - Training:   2,469 DS2 (282 unique source images) + 257 DS1 = 2,726 images
  - Validation:   823 DS2 ( 94 unique source images) +  33 DS1 =   856 images
  - Testing:      823 DS2 ( 94 unseen source images) +  33 DS1 =   856 images
"""
import copy
import csv
import gc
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
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST, IMG_SIZE
from data.dataset import load_dataset1_split, load_dataset2_split, verify_leak_free_ds2
from models.architecture import MultiTaskOralClassifier
from utils.common import get_device, set_seed

CLASSES6 = ["CaS", "CoS", "Gum", "Cancer", "OLP", "OT"]
MAP_7_TO_6 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, -1: -1}


class SimpleOralDataset(Dataset):
    def __init__(self, paths, bin_y, sub_y, transform):
        self.paths, self.bin_y, self.sub_y, self.transform = paths, bin_y, sub_y, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.bin_y[idx], self.sub_y[idx]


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


def get_transforms(img_size=224):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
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


def run_model(name, backbone, hub_version="v1", attention_branches=None, seed=42):
    out_dir = SUITE / "baselines_6class_pretrained" / name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metrics.json").exists():
        print(f"SKIP {name} (already complete)", flush=True)
        return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    verify_leak_free_ds2()
    set_seed(seed)
    device = get_device()

    d1_tr_p, d1_tr_b, d1_tr_s = load_dataset1_split("train")
    d1_va_p, d1_va_b, d1_va_s = load_dataset1_split("val")
    d1_te_p, d1_te_b, d1_te_s = load_dataset1_split("test")

    d2_tr_p, d2_tr_b, d2_tr_s7 = load_dataset2_split("train", clinical_mapping=True)
    d2_va_p, d2_va_b, d2_va_s7 = load_dataset2_split("val", clinical_mapping=True)
    d2_te_p, d2_te_b, d2_te_s7 = load_dataset2_split("test", clinical_mapping=True)

    tr_p = d1_tr_p + d2_tr_p
    tr_b = d1_tr_b + d2_tr_b
    tr_s = d1_tr_s + [MAP_7_TO_6[y] for y in d2_tr_s7]
    va_p = d1_va_p + d2_va_p
    va_b = d1_va_b + d2_va_b
    va_s = d1_va_s + [MAP_7_TO_6[y] for y in d2_va_s7]
    te_p = d1_te_p + d2_te_p
    te_b = d1_te_b + d2_te_b
    te_s = d1_te_s + [MAP_7_TO_6[y] for y in d2_te_s7]
    n1 = len(d1_te_p)

    img_size = 299 if backbone == "inception_v3" else 224
    tr_tfm, va_tfm = get_transforms(img_size)
    bs = 32 if backbone in ("swin_t", "convnext_tiny", "inception_v3") else 64
    dl_kw = dict(batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
    va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
    te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

    model = MultiTaskOralClassifier(
        backbone=backbone, num_subtypes=6, dropout=0.4, pretrained=True,
        attention_branches=attention_branches, hub_version=hub_version,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=0.99)

    bb_p = [p for n, p in model.named_parameters() if n.startswith("backbone.") and not n.startswith("backbone.stage4.")]
    hd_p = [p for n, p in model.named_parameters() if not (n.startswith("backbone.") and not n.startswith("backbone.stage4."))]
    optimizer = optim.AdamW([{"params": bb_p, "lr": 1e-4}, {"params": hd_p, "lr": 4e-4}], weight_decay=1e-2)
    max_epochs = 45
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    crit_b = nn.CrossEntropyLoss(label_smoothing=0.05)
    crit_s = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.10)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_ep = -1
    no_impr = 0
    best_path = out_dir / "best_model.pth"
    t0 = time.time()

    for ep in range(max_epochs):
        model.train()
        for x, tb, ts in tr_loader:
            x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(x)
                lb = crit_b(ob, tb)
                ls = crit_s(os_, ts)
                if torch.isnan(ls):
                    ls = torch.tensor(0.0, device=device)
                loss = 0.6 * lb + 1.0 * ls
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
        scheduler.step()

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
        if no_impr >= 10:
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, True)
    t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, True)

    orig_names = load_orig_test_names()
    is_orig = np.array([os.path.basename(p) in orig_names for p in te_p[n1:]], dtype=bool)

    res = {
        "model": name, "params": params, "params_m": round(params / 1e6, 2),
        "best_epoch": best_ep, "wall_min": round(wall_s / 60, 1),
        "val_binary_acc": round(float(accuracy_score(v_tb, v_pb.argmax(1))), 4),
        "val_subtype6_acc": round(float(accuracy_score(v_ts, v_ps.argmax(1))), 4),
        "test_binary_acc": round(float(accuracy_score(t_tb, t_pb.argmax(1))), 4),
        "test_binary_ds2_acc": round(float(accuracy_score(t_tb[n1:], t_pb[n1:].argmax(1))), 4),
        "test_binary_auc": round(float(roc_auc_score(t_tb, t_pb[:, 1])), 4),
        "test_subtype6_acc": round(float(accuracy_score(t_ts, t_ps.argmax(1))), 4),
        "test_subtype6_macro_f1": round(float(f1_score(t_ts, t_ps.argmax(1), average="macro")), 4),
        "test_subtype6_macro_prec": round(float(precision_score(t_ts, t_ps.argmax(1), average="macro", zero_division=0)), 4),
        "test_subtype6_bal_acc": round(float(balanced_accuracy_score(t_ts, t_ps.argmax(1))), 4),
        "test_subtype6_mcc": round(float(matthews_corrcoef(t_ts, t_ps.argmax(1))), 4),
        "test_orig_only_subtype6_acc": round(float(accuracy_score(t_ts[is_orig], t_ps.argmax(1)[is_orig])), 4),
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    best_path.unlink(missing_ok=True)
    print(
        f"DONE {name:20s} ({res['params_m']:5.2f}M) | VAL b={res['val_binary_acc']*100:.2f}% s6={res['val_subtype6_acc']*100:.2f}% | "
        f"TEST b={res['test_binary_acc']*100:.2f}% (AUC={res['test_binary_auc']:.4f}) | "
        f"s6={res['test_subtype6_acc']*100:.2f}% (F1={res['test_subtype6_macro_f1']:.4f}, orig={res['test_orig_only_subtype6_acc']*100:.2f}%) | {res['wall_min']:.1f}m",
        flush=True,
    )
    del model, ema, optimizer, tr_loader, va_loader, te_loader
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    specs = [
        ("proposed_v2_pretrained", "custom_efficientnet_v2", "v2", None),
        ("hub_v1_full", "custom_efficientnet_v2", "v1", ("bam", "triplet", "kan")),
        ("efficientnet_b0", "efficientnet_b0", "v1", None),
        ("efficientnet_v2b2", "efficientnet_v2b2", "v1", None),
        ("efficientnet_v2b3", "efficientnet_v2b3", "v1", None),
        ("efficientnet_v2s", "efficientnet_v2s", "v1", None),
        ("densenet121", "densenet121", "v1", None),
        ("resnet50", "resnet50", "v1", None),
        ("inception_v3", "inception_v3", "v1", None),
        ("convnext_tiny", "convnext_tiny", "v1", None),
        ("swin_t", "swin_t", "v1", None),
    ]
    rows = []
    for name, bb, hv, abl in specs:
        rows.append(run_model(name, bb, hv, abl, seed=42))

    out_dir = SUITE / "baselines_6class_pretrained"
    (out_dir / "all_baselines_6class_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / "all_baselines_6class_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nALL {len(rows)} BASELINES COMPLETE -> {out_dir / 'all_baselines_6class_table.csv'}", flush=True)


if __name__ == "__main__":
    main()
