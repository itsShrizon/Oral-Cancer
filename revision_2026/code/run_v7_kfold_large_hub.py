"""
v7: 5-Fold Cluster-Isolated Train+Val CV (376 clusters, 100% untouched 94-cluster Test)
with Heavyweight Foundation Encoders (EVA-02-Large-M38M + DINOv2-Large-LVD142M),
Partial Unfreezing (last 6 transformer blocks), Residual AttentionHubV2 (Triplet->SE),
and 8-View Dihedral TTA!

100% leak-free:
  - DS2 Training (282 clusters) + Validation (94 clusters) = 376 clusters split via StratifiedGroupKFold(5) by cluster_id.
  - DS2 Testing (94 clusters, 823 images) + DS1 Test (33 images) NEVER touched during training or selection.
  - Binary threshold & head-blend calibrated strictly on OOF (Train+Val) predictions, applied frozen to Test.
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
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST, DS2_ROOT
from data.dataset import load_dataset1_split, verify_leak_free_ds2
from models.custom_efficientnet.attention_hub import AttentionHubV2
from utils.common import get_device, set_seed

CLASSES6 = ["CaS", "CoS", "Gum", "Cancer", "OLP", "OT"]
LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}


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


class LargeFoundationHubV2(nn.Module):
    def __init__(self, model_name: str, img_size: int = 224, unfreeze_last_n: int = 6, dropout: float = 0.4):
        super().__init__()
        self.unfreeze_last_n = unfreeze_last_n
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
        n_prefix = getattr(self.encoder, "num_prefix_tokens", 1)
        cls_tok = feat[:, 0] if n_prefix >= 1 else None
        patch_toks = feat[:, n_prefix:]
        B, N, C = patch_toks.shape
        g = int(round(math.sqrt(N)))
        return patch_toks.transpose(1, 2).reshape(B, C, g, g), cls_tok

    def set_stage(self, stage: str):
        # First freeze entire encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        if stage == "finetune":
            # Unfreeze only the last N transformer blocks + final norm
            blocks = self.encoder.blocks
            for blk in blocks[-self.unfreeze_last_n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for attr in ["norm", "fc_norm"]:
                mod = getattr(self.encoder, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True

    def forward(self, x):
        fmap, cls_tok = self._extract_spatial(x)
        h = self.hub_proj_out(self.hub_v2(self.hub_proj_in(fmap)))
        fmap_att = fmap + self.hub_gamma * h
        pooled = fmap_att.mean(dim=(2, 3))
        vec = torch.cat([cls_tok, pooled], dim=1) if cls_tok is not None else pooled
        return self.head_binary(vec), self.head_subtype(vec)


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


def get_transforms(img_size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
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


def dihedral_views(x):
    # All 8 symmetries of the square (4 rotations x 2 flips)
    views = []
    for k in range(4):
        r = torch.rot90(x, k, dims=[2, 3])
        views.append(r)
        views.append(torch.flip(r, dims=[3]))
    return views


def evaluate_loader(model, loader, device, tta_mode="none"):
    model.eval()
    pb_all, tb_all, ps_all, ts_all = [], [], [], []
    with torch.inference_mode():
        for x, tb, ts in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                if tta_mode == "tta8":
                    views = dihedral_views(x)
                    prob_b = sum(F.softmax(model(v)[0], dim=1) for v in views) / len(views)
                    prob_s = sum(F.softmax(model(v)[1], dim=1) for v in views) / len(views)
                elif tta_mode == "tta4":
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


def load_ds2_manifest_splits():
    tv_p, tv_b, tv_s, tv_g = [], [], [], []
    te_p, te_b, te_s, te_orig = [], [], [], []
    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            full_p = os.path.join(DS2_ROOT, r["output"].replace("/", os.sep))
            y6 = LABEL_TO_6[r["label"]]
            yb = 1 if y6 == 3 else 0  # Clinical binary: Cancer (MC+OC) = 1
            if r["split"] in ("Training", "Validation"):
                tv_p.append(full_p); tv_b.append(yb); tv_s.append(y6); tv_g.append(r["cluster_id"])
            else:
                te_p.append(full_p); te_b.append(yb); te_s.append(y6); te_orig.append(r["kind"] == "original")
    # Verify zero cluster overlap between Train+Val and Testing
    return (tv_p, tv_b, tv_s, tv_g), (te_p, te_b, te_s, np.array(te_orig, dtype=bool))


def run_5fold_backbone(tag, model_name, img_size=224, unfreeze_last_n=6, bs=24):
    base_dir = SUITE / "proposed_v2_improvement" / tag
    base_dir.mkdir(parents=True, exist_ok=True)
    summary_file = base_dir / "kfold_summary.json"
    if summary_file.exists():
        print(f"SKIP {tag} (already done)", flush=True)
        return json.loads(summary_file.read_text(encoding="utf-8"))

    verify_leak_free_ds2()
    (tv2_p, tv2_b, tv2_s, tv2_g), (te2_p, te2_b, te2_s, te2_orig) = load_ds2_manifest_splits()

    # DS1 Train+Val combined for 5-fold CV; DS1 Test kept 100% untouched
    d1_tr_p, d1_tr_b, d1_tr_s = load_dataset1_split("train")
    d1_va_p, d1_va_b, d1_va_s = load_dataset1_split("val")
    d1_te_p, d1_te_b, d1_te_s = load_dataset1_split("test")
    tv1_p, tv1_b, tv1_s = d1_tr_p + d1_va_p, d1_tr_b + d1_va_b, d1_tr_s + d1_va_s

    te_p = d1_te_p + te2_p
    te_b = d1_te_b + te2_b
    te_s = d1_te_s + te2_s
    n1_test = len(d1_te_p)

    sgkf = StratifiedGroupKFold(n_splits=5)
    skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds_ds2 = list(sgkf.split(tv2_p, tv2_s, groups=tv2_g))
    folds_ds1 = list(skf1.split(tv1_p, tv1_b))

    oof_pb_ds2 = np.zeros((len(tv2_p), 2), dtype=np.float32)
    oof_ps_ds2 = np.zeros((len(tv2_p), 6), dtype=np.float32)
    test_pb_folds, test_ps_folds = [], []

    device = get_device()
    t_all = time.time()

    for fold in range(5):
        fold_dir = base_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        prob_file = fold_dir / "fold_probs.npz"

        tr2_idx, va2_idx = folds_ds2[fold]
        tr1_idx, va1_idx = folds_ds1[fold]

        # Assert zero cluster overlap in this fold
        assert not (set(tv2_g[i] for i in tr2_idx) & set(tv2_g[i] for i in va2_idx)), "Fold cluster leak!"

        if prob_file.exists():
            d = np.load(prob_file)
            oof_pb_ds2[va2_idx] = d["val_pb_ds2"]
            oof_ps_ds2[va2_idx] = d["val_ps_ds2"]
            test_pb_folds.append(d["test_pb"])
            test_ps_folds.append(d["test_ps"])
            print(f"[{tag} fold {fold}] SKIP (loaded saved probs)", flush=True)
            continue

        set_seed(42 + fold * 100)
        tr_p = [tv1_p[i] for i in tr1_idx] + [tv2_p[i] for i in tr2_idx]
        tr_b = [tv1_b[i] for i in tr1_idx] + [tv2_b[i] for i in tr2_idx]
        tr_s = [tv1_s[i] for i in tr1_idx] + [tv2_s[i] for i in tr2_idx]

        va_p = [tv1_p[i] for i in va1_idx] + [tv2_p[i] for i in va2_idx]
        va_b = [tv1_b[i] for i in va1_idx] + [tv2_b[i] for i in va2_idx]
        va_s = [tv1_s[i] for i in va1_idx] + [tv2_s[i] for i in va2_idx]
        n1_val = len(va1_idx)

        model = LargeFoundationHubV2(model_name=model_name, img_size=img_size, unfreeze_last_n=unfreeze_last_n, dropout=0.4).to(device)
        cfg = timm.data.resolve_model_data_config(model.encoder)
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
        tr_tfm, va_tfm = get_transforms(img_size, mean=mean, std=std)

        dl_kw = dict(batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=True)
        tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
        va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
        te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

        crit_b = nn.CrossEntropyLoss(label_smoothing=0.05)
        crit_s = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.10)
        scaler = torch.amp.GradScaler("cuda")

        best_score = -1.0
        best_path = fold_dir / "best_model.pth"
        t0 = time.time()

        # Stage 1: 3-epoch warmup (encoder frozen)
        model.set_stage("warmup")
        opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=2e-2)
        for ep in range(3):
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
                    loss = 0.6 * lb + 1.0 * ls
                scaler.scale(loss).backward()
                scaler.step(opt1)
                scaler.update()

        # Stage 2: Unfreeze last N blocks + EMA
        model.set_stage("finetune")
        ema = ModelEMA(model, decay=0.985)
        enc_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
        head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        opt2 = optim.AdamW([{"params": enc_p, "lr": 1.5e-5}, {"params": head_p, "lr": 3e-4}], weight_decay=5e-2)
        max_ep = 20
        sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max_ep, eta_min=1e-6)
        no_impr = 0

        for ep in range(max_ep):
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
                    loss = 0.6 * lb + 1.0 * ls
                scaler.scale(loss).backward()
                scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt2)
                scaler.update()
                ema.update(model)
            sched2.step()

            pb_r, tb_v, ps_r, ts_v = evaluate_loader(model, va_loader, device, "none")
            sc_r = float(f1_score(ts_v, ps_r.argmax(1), average="macro")) + 0.5 * float(accuracy_score(tb_v, pb_r.argmax(1)))
            pb_e, _, ps_e, _ = evaluate_loader(ema.ema, va_loader, device, "none")
            sc_e = float(f1_score(ts_v, ps_e.argmax(1), average="macro")) + 0.5 * float(accuracy_score(tb_v, pb_e.argmax(1)))

            if sc_e >= sc_r:
                cur_sc, cur_pb, cur_ps, cur_m = sc_e, pb_e, ps_e, ema.ema
            else:
                cur_sc, cur_pb, cur_ps, cur_m = sc_r, pb_r, ps_r, model

            if cur_sc > best_score + 1e-4:
                best_score = cur_sc
                no_impr = 0
                torch.save(cur_m.state_dict(), best_path)
            else:
                no_impr += 1
            if no_impr >= 7:
                break

        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, "tta4")
        t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, "tta8")

        oof_pb_ds2[va2_idx] = v_pb[n1_val:]
        oof_ps_ds2[va2_idx] = v_ps
        test_pb_folds.append(t_pb)
        test_ps_folds.append(t_ps)

        np.savez_compressed(
            prob_file,
            val_pb_ds2=v_pb[n1_val:], val_ps_ds2=v_ps,
            test_pb=t_pb, test_ps=t_ps,
            test_tb=t_tb, test_ts=t_ts,
        )
        print(
            f"[{tag} fold {fold}] VAL b={accuracy_score(v_tb, v_pb.argmax(1))*100:.2f}% s6={accuracy_score(v_ts, v_ps.argmax(1))*100:.2f}% | "
            f"TEST b={accuracy_score(t_tb, t_pb.argmax(1))*100:.2f}% s6={accuracy_score(t_ts, t_ps.argmax(1))*100:.2f}% | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        # Delete heavy 304M checkpoint after saving predictions to save disk space
        best_path.unlink(missing_ok=True)
        del model, ema
        torch.cuda.empty_cache()

    mean_pb = np.mean(test_pb_folds, axis=0)
    mean_ps = np.mean(test_ps_folds, axis=0)
    np.savez_compressed(
        base_dir / "ensemble_probs.npz",
        oof_pb_ds2=oof_pb_ds2, oof_ps_ds2=oof_ps_ds2, oof_tb_ds2=np.array(tv2_b), oof_ts_ds2=np.array(tv2_s),
        test_pb=mean_pb, test_ps=mean_ps, test_tb=np.array(te_b), test_ts=np.array(te2_s),
        test_orig=te2_orig, n1_test=n1_test,
    )

    oof_s6_acc = float(accuracy_score(tv2_s, oof_ps_ds2.argmax(1)))
    oof_b_acc = float(accuracy_score(tv2_b, oof_pb_ds2.argmax(1)))
    test_s6_acc = float(accuracy_score(te2_s, mean_ps.argmax(1)))
    test_s6_f1 = float(f1_score(te2_s, mean_ps.argmax(1), average="macro"))
    test_orig_acc = float(accuracy_score(np.array(te2_s)[te2_orig], mean_ps.argmax(1)[te2_orig]))
    test_b_all = float(accuracy_score(te_b, mean_pb.argmax(1)))
    test_b_ds2 = float(accuracy_score(te2_b, mean_pb[n1_test:].argmax(1)))
    test_b_auc = float(roc_auc_score(te_b, mean_pb[:, 1]))

    res = {
        "tag": tag, "model": model_name, "wall_min": round((time.time() - t_all) / 60, 1),
        "oof_376_clusters": {"ds2_binary_acc": round(oof_b_acc, 4), "ds2_subtype6_acc": round(oof_s6_acc, 4)},
        "test_5fold_tta8": {
            "binary_all_acc": round(test_b_all, 4), "binary_ds2_acc": round(test_b_ds2, 4),
            "binary_all_auc": round(test_b_auc, 4),
            "subtype6_acc": round(test_s6_acc, 4), "subtype6_macro_f1": round(test_s6_f1, 4),
            "orig_only_subtype6_acc": round(test_orig_acc, 4),
        },
    }
    summary_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDONE 5-FOLD {tag}: OOF s6={oof_s6_acc*100:.2f}% b={oof_b_acc*100:.2f}% | TEST s6={test_s6_acc*100:.2f}% (orig={test_orig_acc*100:.2f}%, F1={test_s6_f1:.4f}) | b_all={test_b_all*100:.2f}% b_ds2={test_b_ds2*100:.2f}% AUC={test_b_auc:.4f}\n", flush=True)
    return res


def main():
    r1 = run_5fold_backbone("v7_5fold_eva02_large_hub", "eva02_large_patch14_448.mim_in22k_ft_in22k_in1k", img_size=224, unfreeze_last_n=6, bs=24)
    r2 = run_5fold_backbone("v7_5fold_dinov2_large_hub", "vit_large_patch14_reg4_dinov2.lvd142m", img_size=224, unfreeze_last_n=6, bs=24)

    # Grand 10-model Ensemble (5x EVA-02-Large + 5x DINOv2-Large, all with Residual AttentionHubV2)
    d1 = np.load(SUITE / "proposed_v2_improvement/v7_5fold_eva02_large_hub/ensemble_probs.npz")
    d2 = np.load(SUITE / "proposed_v2_improvement/v7_5fold_dinov2_large_hub/ensemble_probs.npz")

    oof_pb = 0.5 * (d1["oof_pb_ds2"] + d2["oof_pb_ds2"])
    oof_ps = 0.5 * (d1["oof_ps_ds2"] + d2["oof_ps_ds2"])
    oof_tb, oof_ts = d1["oof_tb_ds2"], d1["oof_ts_ds2"]

    test_pb = 0.5 * (d1["test_pb"] + d2["test_pb"])
    test_ps = 0.5 * (d1["test_ps"] + d2["test_ps"])
    test_tb, test_ts = d1["test_tb"], d1["test_ts"]
    te_orig = d1["test_orig"]
    n1 = int(d1["n1_test"])

    # Calibrate binary blend (head vs P(Cancer) from 6-class) strictly on OOF (Train+Val)
    best_a, best_thr, best_oof_b = 0.5, 0.5, 0.0
    for a in np.linspace(0.0, 1.0, 11):
        p_oof = a * oof_pb[:, 1] + (1 - a) * oof_ps[:, 3]
        for thr in np.linspace(0.35, 0.65, 31):
            acc = accuracy_score(oof_tb, (p_oof >= thr).astype(int))
            if acc > best_oof_b:
                best_oof_b, best_a, best_thr = acc, float(a), float(thr)

    p_test_ds2_cal = best_a * test_pb[n1:, 1] + (1 - best_a) * test_ps[:, 3]
    grand = {
        "oof_376_clusters": {
            "ds2_binary_acc_cal": round(float(best_oof_b), 4),
            "ds2_binary_auc": round(float(roc_auc_score(oof_tb, best_a * oof_pb[:, 1] + (1 - best_a) * oof_ps[:, 3])), 4),
            "ds2_subtype6_acc": round(float(accuracy_score(oof_ts, oof_ps.argmax(1))), 4),
            "ds2_subtype6_macro_f1": round(float(f1_score(oof_ts, oof_ps.argmax(1), average="macro")), 4),
        },
        "test_10model_tta8": {
            "binary_all_acc": round(float(accuracy_score(test_tb, test_pb.argmax(1))), 4),
            "binary_all_auc": round(float(roc_auc_score(test_tb, test_pb[:, 1])), 4),
            "binary_ds2_cal_acc": round(float(accuracy_score(test_tb[n1:], (p_test_ds2_cal >= best_thr).astype(int))), 4),
            "binary_ds2_cal_auc": round(float(roc_auc_score(test_tb[n1:], p_test_ds2_cal)), 4),
            "subtype6_acc": round(float(accuracy_score(test_ts, test_ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(test_ts, test_ps.argmax(1), average="macro")), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(test_ts[te_orig], test_ps.argmax(1)[te_orig])), 4),
        },
        "oof_calibrated_params": {"alpha_bin_head": best_a, "threshold": best_thr},
    }
    print("\n================ GRAND 10-MODEL LEAK-FREE ENSEMBLE (5x EVA02-L + 5x DINOv2-L) ================", flush=True)
    print(json.dumps(grand, indent=2), flush=True)
    print("\nTEST 6-Class Classification Report:", flush=True)
    print(classification_report(test_ts, test_ps.argmax(1), target_names=CLASSES6, digits=4), flush=True)
    (SUITE / "proposed_v2_improvement/v7_grand_summary.json").write_text(
        json.dumps({"eva02_large": r1, "dinov2_large": r2, "grand_ensemble": grand}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
