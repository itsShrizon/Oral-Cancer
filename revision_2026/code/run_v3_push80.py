"""
Push proposed_v2 toward 80%+ on the strictly leak-free Dataset 2 Augmented 60-20-20 split
without ANY data leakage or test-set tuning:
  1. Residual AttentionHubV2 (preserves 100% of pretrained feature distribution at epoch 0:
     out = donor.blocks[4](x) + gamma * AttentionHubV2(x), gamma initialized to 0.0)
  2. Retain pretrained conv_head + bn2 (preserves 1280-d pretrained semantic projection)
  3. Two-stage training: Stage 1 (5 epochs) trains only AttentionHubV2 + heads with donor frozen;
     Stage 2 unfreezes full network with low backbone LR + CosineAnnealingLR + Model EMA
  4. Compare two pretrained donor scales:
     - v3_res_hub_head_b0   : tf_efficientnetv2_b0 (ImageNet-1k, ~6.7M params)
     - v3_res_hub_head_v2s  : tf_efficientnetv2_s.in21k_ft_in1k (ImageNet-21k -> 1k, ~21M params)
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


class ResidualAttentionHubModel(nn.Module):
    """
    Proposed_v2 upgraded with:
      - Residual AttentionHubV2 around donor.blocks[4]: y = donor_block4(x) + gamma * AttentionHubV2(x)
        so pretrained features entering blocks[5] are 100% intact at epoch 0!
      - Retained pretrained conv_head + bn2 (1280-d semantic projection).
    """
    def __init__(self, donor_name="tf_efficientnetv2_b0", img_size=256, dropout=0.4):
        super().__init__()
        donor = timm.create_model(donor_name, pretrained=True, num_classes=0)
        self.stem = nn.Sequential(donor.conv_stem, donor.bn1)
        self.blocks_pre = nn.Sequential(*[donor.blocks[i] for i in range(4)])
        self.block4_donor = donor.blocks[4]
        self.blocks_post = nn.Sequential(*[donor.blocks[i] for i in range(5, len(donor.blocks))])
        self.conv_head = nn.Sequential(donor.conv_head, donor.bn2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

        # Probe exact channel dims of block4 input/output and final head dim
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            h = self.blocks_pre(self.stem(dummy))
            c_in = h.shape[1]
            h4 = self.block4_donor(h)
            c_out = h4.shape[1]
            h_post = self.conv_head(self.blocks_post(h4))
            feat_dim = h_post.shape[1]

        self.hub_v2 = AttentionHubV2(in_channels=c_in, out_channels=c_out)
        # Zero-init residual scale so epoch 0 starts at exact pretrained ImageNet manifold
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_out, 1, 1))

        self.head_binary = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 2),
        )
        self.head_subtype = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, NUM_SUBTYPES),
        )
        del donor

    def set_donor_frozen(self, frozen: bool):
        for mod in [self.stem, self.blocks_pre, self.block4_donor, self.blocks_post, self.conv_head]:
            for p in mod.parameters():
                p.requires_grad = not frozen

    def forward(self, x):
        h = self.blocks_pre(self.stem(x))
        h4_donor = self.block4_donor(h)
        h4_hub = self.hub_v2(h)
        if h4_hub.shape[-2:] != h4_donor.shape[-2:]:
            h4_hub = F.interpolate(h4_hub, size=h4_donor.shape[-2:], mode="bilinear", align_corners=False)
        h = h4_donor + self.hub_gamma * h4_hub
        h = self.conv_head(self.blocks_post(h))
        feat = self.flatten(self.pool(h))
        return self.head_binary(feat), self.head_subtype(feat)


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


def get_transforms(img_size=256):
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.78, 1.0)),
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


def run_one(name, seed, donor_name, img_size=256, clinical_mapping=False):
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
    bs = 32 if "v2_s" in donor_name else 64
    dl_kw = dict(batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=True)
    tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
    va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
    te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

    model = ResidualAttentionHubModel(donor_name=donor_name, img_size=img_size, dropout=0.4).to(device)
    params_total = sum(p.numel() for p in model.parameters())

    sub_counts = np.bincount([y for y in tr_s if y != -1], minlength=NUM_SUBTYPES).astype(np.float32)
    sub_w = torch.tensor(sub_counts.sum() / (NUM_SUBTYPES * np.maximum(sub_counts, 1.0)), device=device)
    bin_counts = np.bincount(tr_b, minlength=2).astype(np.float32)
    bin_w = torch.tensor(bin_counts.sum() / (2.0 * np.maximum(bin_counts, 1.0)), device=device)

    crit_b = nn.CrossEntropyLoss(weight=bin_w, label_smoothing=0.05)
    crit_s = nn.CrossEntropyLoss(weight=sub_w, ignore_index=-1, label_smoothing=0.10)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    best_score = -1.0
    best_ep = -1
    best_src = "raw"
    best_path = out_dir / "best_model.pth"

    # --- STAGE 1: 5-epoch warmup of hub + heads only (donor frozen) ---
    model.set_donor_frozen(True)
    opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    for ep in range(5):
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
                loss = lb + ls
            scaler.scale(loss).backward()
            scaler.step(opt1)
            scaler.update()
        pb, tb_v, ps, ts_v = evaluate_loader(model, va_loader, device)
        print(f"[{name} s{seed}] Warmup {ep+1}/5 | val_b={accuracy_score(tb_v, pb.argmax(1))*100:.2f}% val_s={accuracy_score(ts_v, ps.argmax(1))*100:.2f}%", flush=True)

    # --- STAGE 2: Unfreeze all with low differential LR + EMA ---
    model.set_donor_frozen(False)
    ema = ModelEMA(model, decay=0.99)
    donor_params, hub_head_params = [], []
    for pname, p in model.named_parameters():
        if pname.startswith(("hub_v2.", "hub_gamma", "head_")):
            hub_head_params.append(p)
        else:
            donor_params.append(p)

    opt2 = optim.AdamW([
        {"params": donor_params, "lr": 6e-5},
        {"params": hub_head_params, "lr": 3e-4},
    ], weight_decay=1e-2)
    max_epochs = 55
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
                loss = lb + ls
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt2)
            scaler.update()
            ema.update(model)
        sched2.step()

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
            best_src = cur_src
            no_impr = 0
            torch.save(cur_m.state_dict(), best_path)
        else:
            no_impr += 1

        if (ep + 1) % 10 == 0 or ep == 0 or no_impr == 0:
            vb = accuracy_score(tb_v, cur_pb.argmax(1)) * 100
            vs = accuracy_score(ts_v, cur_ps.argmax(1)) * 100
            vf = f1_score(ts_v, cur_ps.argmax(1), average="macro", zero_division=0)
            print(f"[{name} s{seed}] Ep {ep+1:2d} ({cur_src}) | val_b={vb:.2f}% val_s={vs:.2f}% val_f1={vf:.4f} | no_impr={no_impr}", flush=True)

        if no_impr >= 15:
            print(f"[{name} s{seed}] Early stop at ep {ep+1} (best ep {best_ep}, {best_src})", flush=True)
            break

    wall_s = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, use_tta=False)
    t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, use_tta=False)
    tt_pb, tt_tb, tt_ps, tt_ts = evaluate_loader(model, te_loader, device, use_tta=True)

    np.savez_compressed(
        out_dir / "test_probs.npz",
        probs_b_notta=t_pb, probs_s_notta=t_ps,
        probs_b_tta4=tt_pb, probs_s_tta4=tt_ps,
        targets_b=t_tb, targets_s=t_ts,
    )

    orig_names = load_orig_test_names()
    n1 = len(ds1_te_p)
    is_orig = np.array([os.path.basename(p) in orig_names for p in te_p[n1:]], dtype=bool)

    res = {
        "name": name, "seed": seed, "donor": donor_name, "params": params_total,
        "best_epoch": best_ep, "best_source": best_src, "wall_time_s": round(wall_s, 1),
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
        f"DONE {name}/s{seed} ({params_total/1e6:.2f}M) | VAL sub={res['val']['subtype_acc']*100:.2f}% | "
        f"TEST sub={res['test_no_tta']['subtype_acc']*100:.2f}% (TTA4={res['test_tta4']['subtype_acc']*100:.2f}%) | "
        f"bin={res['test_no_tta']['binary_acc']*100:.2f}% (TTA4={res['test_tta4']['binary_acc']*100:.2f}%, AUC={res['test_tta4']['binary_auc']:.4f}) | "
        f"orig={res['test_tta4']['orig_only_subtype_acc']*100:.2f}% | {wall_s/60:.1f}m",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="screen", choices=["screen", "multiseed"])
    parser.add_argument("--winner", default="v3_res_hub_head_v2s_in21k")
    args = parser.parse_args()

    configs = {
        "v3_res_hub_head_b0": dict(donor_name="tf_efficientnetv2_b0", img_size=256),
        "v3_res_hub_head_v2s_in21k": dict(donor_name="tf_efficientnetv2_s.in21k_ft_in1k", img_size=256),
    }

    if args.mode == "screen":
        results = [run_one(k, 42, **v) for k, v in configs.items()]
        out = SUITE / "proposed_v2_improvement" / "v3_push80_screening.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        cfg = configs[args.winner]
        results = [run_one(args.winner, s, **cfg) for s in [42, 123, 2024, 3407, 7777]]
        # Also compute 5-seed ensemble accuracy!
        pb_ens, ps_ens = [], []
        for s in [42, 123, 2024, 3407, 7777]:
            d = np.load(SUITE / "proposed_v2_improvement" / args.winner / f"seed_{s}" / "test_probs.npz")
            pb_ens.append(d["probs_b_tta4"])
            ps_ens.append(d["probs_s_tta4"])
            tb, ts = d["targets_b"], d["targets_s"]
        pb_mean = np.mean(pb_ens, axis=0)
        ps_mean = np.mean(ps_ens, axis=0)
        ens = {
            "binary_acc": round(float(accuracy_score(tb, pb_mean.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(tb, pb_mean[:, 1])), 4),
            "subtype_acc": round(float(accuracy_score(ts, ps_mean.argmax(1))), 4),
            "subtype_macro_f1": round(float(f1_score(ts, ps_mean.argmax(1), average="macro", zero_division=0)), 4),
        }
        print(f"\n5-SEED ENSEMBLE {args.winner}: bin={ens['binary_acc']*100:.2f}% (AUC={ens['binary_auc']:.4f}) | sub={ens['subtype_acc']*100:.2f}% (F1={ens['subtype_macro_f1']:.4f})", flush=True)
        out = SUITE / "proposed_v2_improvement" / f"{args.winner}_5seed_and_ensemble.json"
        out.write_text(json.dumps({"per_seed": results, "ensemble_5seed": ens}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
