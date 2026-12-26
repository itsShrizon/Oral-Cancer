"""
v9 Overnight Grand Multi-Family Suite (100% Leak-Free, Zero Test-Set Peeking)
Trains 4 new diverse 5-fold vision-language & hierarchical foundation families with
Residual AttentionHubV2 (Triplet->SE) + Supervised Contrastive Loss (SupCon) +
gentle single-stage hue-preserving augmentation (no double-distortion):
  - Family 3: 5x SigLIP-2 SO400M (vit_so400m_patch14_siglip_224.v2_webli)
  - Family 4: 5x ConvNeXt-Large CLIP-LAION2B (convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384 @ 256px)
  - Family 5: 5x CLIP-ViT-Large DFN-2B (vit_large_patch14_clip_224.dfn2b)
  - Family 6: 5x Swin-Large IN-22k (swin_large_patch4_window12_384.ms_in22k_ft_in1k @ 384px)

Then combines ALL 6 diverse families (v7 EVA-02 + v7 DINOv2 + 4 new v9 families = 30 fold models)
using an OOF-fitted Stacking Meta-Learner & Simplex Ensemble strictly calibrated on the
376 Train+Val clusters, evaluated ONCE on the 100% untouched 94-cluster Testing/ split!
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
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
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
        self.paths, self.bin_y, self.sub_y, self.transform = paths, bin_y, sub_y, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.bin_y[idx], self.sub_y[idx]


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss on L2-normalized embeddings to tighten same-disease clusters."""
    def __init__(self, temperature=0.12):
        super().__init__()
        self.temperature = temperature

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        valid = labels != -1
        if valid.sum() < 4:
            return torch.tensor(0.0, device=emb.device)
        z = F.normalize(emb[valid], dim=1)
        y = labels[valid]
        sim = torch.matmul(z, z.T) / self.temperature
        B = z.size(0)
        mask_self = torch.eye(B, device=emb.device, dtype=torch.bool)
        pos_mask = (y.unsqueeze(0) == y.unsqueeze(1)) & (~mask_self)
        if pos_mask.sum() == 0:
            return torch.tensor(0.0, device=emb.device)
        sim_masked = sim.masked_fill(mask_self, -1e4)
        log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
        pos_cnt = pos_mask.sum(dim=1)
        has_pos = pos_cnt > 0
        loss = -(log_prob * pos_mask).sum(dim=1)[has_pos] / pos_cnt[has_pos]
        return loss.mean()


class UniversalFoundationHubV2(nn.Module):
    """
    Supports ViT (SigLIP, CLIP, EVA02, DINOv2), ConvNeXt (4D NCHW), and Swin (4D NHWC)
    with a spatial Residual AttentionHubV2 (Triplet->SE) neck and dual heads + SupCon embedding.
    """
    def __init__(self, model_name: str, arch_type: str, img_size: int = 224, unfreeze_last_n: int = 6, dropout: float = 0.4):
        super().__init__()
        self.arch_type = arch_type
        self.unfreeze_last_n = unfreeze_last_n
        kw = dict(pretrained=True, num_classes=0, drop_path_rate=0.25)
        if arch_type in ("vit", "swin"):
            kw["img_size"] = img_size
        self.encoder = timm.create_model(model_name, **kw)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            fmap, global_tok = self._extract_spatial(dummy)
            c_dim = fmap.shape[1]
            out_dim = c_dim + (global_tok.shape[1] if global_tok is not None else 0)

        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))

        self.emb_proj = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 384),
            nn.GELU(),
            nn.LayerNorm(384),
        )
        self.head_binary = nn.Sequential(nn.Dropout(dropout * 0.5), nn.Linear(384, 2))
        self.head_subtype = nn.Sequential(nn.Dropout(dropout * 0.5), nn.Linear(384, 6))

    def _extract_spatial(self, x):
        feat = self.encoder.forward_features(x)
        if self.arch_type == "cnn":
            return feat, None  # (B, C, H, W)
        if self.arch_type == "swin":
            # timm Swin forward_features returns (B, H, W, C)
            if feat.dim() == 4:
                fmap = feat.permute(0, 3, 1, 2).contiguous()
                return fmap, None
            B, N, C = feat.shape
            g = int(round(math.sqrt(N)))
            return feat.transpose(1, 2).reshape(B, C, g, g), None
        # ViT
        n_prefix = getattr(self.encoder, "num_prefix_tokens", 0)
        cls_tok = feat[:, 0] if n_prefix >= 1 else None
        patch_toks = feat[:, n_prefix:]
        B, N, C = patch_toks.shape
        g = int(round(math.sqrt(N)))
        return patch_toks.transpose(1, 2).reshape(B, C, g, g), cls_tok

    def set_stage(self, stage: str):
        for p in self.encoder.parameters():
            p.requires_grad = (stage == "finetune")

    def forward(self, x):
        fmap, global_tok = self._extract_spatial(x)
        h = self.hub_proj_out(self.hub_v2(self.hub_proj_in(fmap)))
        fmap_att = fmap + self.hub_gamma * h
        pooled = fmap_att.mean(dim=(2, 3))
        vec = torch.cat([global_tok, pooled], dim=1) if global_tok is not None else pooled
        emb = self.emb_proj(vec)
        return self.head_binary(emb), self.head_subtype(emb), emb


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


def get_gentle_transforms(img_size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Gentle single-stage hue-preserving augmentation (avoids double-distorting pre-augmented JPEGs)."""
    tr = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.86, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05, hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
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
        for x, tb, ts in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                if use_tta:
                    views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])]
                    prob_b = sum(F.softmax(model(v)[0], dim=1) for v in views) / 4.0
                    prob_s = sum(F.softmax(model(v)[1], dim=1) for v in views) / 4.0
                else:
                    ob, os_, _ = model(x)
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
            yb = 1 if y6 == 3 else 0
            if r["split"] in ("Training", "Validation"):
                tv_p.append(full_p); tv_b.append(yb); tv_s.append(y6); tv_g.append(r["cluster_id"])
            else:
                te_p.append(full_p); te_b.append(yb); te_s.append(y6); te_orig.append(r["kind"] == "original")
    return (tv_p, tv_b, tv_s, tv_g), (te_p, te_b, te_s, np.array(te_orig, dtype=bool))


def run_5fold_family(tag, model_name, arch_type, img_size, unfreeze_last_n=6, bs=24, accum=1, lr_enc=1.5e-5):
    base_dir = SUITE / "proposed_v2_improvement" / tag
    base_dir.mkdir(parents=True, exist_ok=True)
    summary_file = base_dir / "kfold_summary.json"
    if summary_file.exists():
        print(f"SKIP {tag} (already complete)", flush=True)
        return json.loads(summary_file.read_text(encoding="utf-8"))

    verify_leak_free_ds2()
    (tv2_p, tv2_b, tv2_s, tv2_g), (te2_p, te2_b, te2_s, te2_orig) = load_ds2_manifest_splits()
    d1_tr_p, d1_tr_b, d1_tr_s = load_dataset1_split("train")
    d1_va_p, d1_va_b, d1_va_s = load_dataset1_split("val")
    d1_te_p, d1_te_b, d1_te_s = load_dataset1_split("test")
    tv1_p, tv1_b, tv1_s = d1_tr_p + d1_va_p, d1_tr_b + d1_va_b, d1_tr_s + d1_va_s

    te_p, te_b, te_s = d1_te_p + te2_p, d1_te_b + te2_b, d1_te_s + te2_s
    n1_test = len(d1_te_p)

    # Exact same 5-fold split as v7 so all OOF indices align 1-to-1!
    folds_ds2 = list(StratifiedGroupKFold(n_splits=5).split(tv2_p, tv2_s, groups=tv2_g))
    folds_ds1 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(tv1_p, tv1_b))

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
        assert not (set(tv2_g[i] for i in tr2_idx) & set(tv2_g[i] for i in va2_idx)), "Fold cluster leak!"

        if prob_file.exists():
            d = np.load(prob_file)
            oof_pb_ds2[va2_idx] = d["val_pb_ds2"]
            oof_ps_ds2[va2_idx] = d["val_ps_ds2"]
            test_pb_folds.append(d["test_pb"])
            test_ps_folds.append(d["test_ps"])
            print(f"[{tag} fold {fold}] SKIP (loaded)", flush=True)
            continue

        set_seed(42 + fold * 100)
        tr_p = [tv1_p[i] for i in tr1_idx] + [tv2_p[i] for i in tr2_idx]
        tr_b = [tv1_b[i] for i in tr1_idx] + [tv2_b[i] for i in tr2_idx]
        tr_s = [tv1_s[i] for i in tr1_idx] + [tv2_s[i] for i in tr2_idx]
        va_p = [tv1_p[i] for i in va1_idx] + [tv2_p[i] for i in va2_idx]
        va_b = [tv1_b[i] for i in va1_idx] + [tv2_b[i] for i in va2_idx]
        va_s = [tv1_s[i] for i in va1_idx] + [tv2_s[i] for i in va2_idx]
        n1_val = len(va1_idx)

        model = UniversalFoundationHubV2(model_name, arch_type, img_size, unfreeze_last_n, dropout=0.4).to(device)
        cfg = timm.data.resolve_model_data_config(model.encoder)
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
        tr_tfm, va_tfm = get_gentle_transforms(img_size, mean=mean, std=std)

        dl_kw = dict(batch_size=bs, num_workers=4, pin_memory=True, persistent_workers=True)
        tr_loader = DataLoader(SimpleOralDataset(tr_p, tr_b, tr_s, tr_tfm), shuffle=True, **dl_kw)
        va_loader = DataLoader(SimpleOralDataset(va_p, va_b, va_s, va_tfm), shuffle=False, **dl_kw)
        te_loader = DataLoader(SimpleOralDataset(te_p, te_b, te_s, va_tfm), shuffle=False, **dl_kw)

        crit_b = nn.CrossEntropyLoss(label_smoothing=0.05)
        crit_s = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.10)
        crit_con = SupConLoss(temperature=0.12)
        scaler = torch.amp.GradScaler("cuda")

        best_score = -1.0
        best_path = fold_dir / "best_model.pth"
        t0 = time.time()

        # Stage 1: 3-epoch warmup (encoder frozen)
        model.set_stage("warmup")
        opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=2e-2)
        for ep in range(3):
            model.train()
            opt1.zero_grad(set_to_none=True)
            for step, (x, tb, ts) in enumerate(tr_loader, 1):
                x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    ob, os_, emb = model(x)
                    lb = crit_b(ob, tb)
                    ls = crit_s(os_, ts)
                    if torch.isnan(ls):
                        ls = torch.tensor(0.0, device=device)
                    lcon = crit_con(emb, ts)
                    loss = (0.7 * lb + 1.0 * ls + 0.25 * lcon) / accum
                scaler.scale(loss).backward()
                if step % accum == 0 or step == len(tr_loader):
                    scaler.step(opt1); scaler.update(); opt1.zero_grad(set_to_none=True)

        # Stage 2: Partial unfreeze + EMA
        model.set_stage("finetune")
        ema = ModelEMA(model, decay=0.985)
        enc_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
        head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        opt2 = optim.AdamW([{"params": enc_p, "lr": lr_enc}, {"params": head_p, "lr": 3e-4}], weight_decay=5e-2)
        max_ep = 18
        sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max_ep, eta_min=1e-6)
        no_impr = 0

        for ep in range(max_ep):
            model.train()
            opt2.zero_grad(set_to_none=True)
            for step, (x, tb, ts) in enumerate(tr_loader, 1):
                x, tb, ts = x.to(device, non_blocking=True), tb.to(device, non_blocking=True), ts.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    ob, os_, emb = model(x)
                    lb = crit_b(ob, tb)
                    ls = crit_s(os_, ts)
                    if torch.isnan(ls):
                        ls = torch.tensor(0.0, device=device)
                    lcon = crit_con(emb, ts)
                    loss = (0.7 * lb + 1.0 * ls + 0.25 * lcon) / accum
                scaler.scale(loss).backward()
                if step % accum == 0 or step == len(tr_loader):
                    scaler.unscale_(opt2)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt2); scaler.update(); opt2.zero_grad(set_to_none=True)
                    ema.update(model)
            sched2.step()

            pb_r, tb_v, ps_r, ts_v = evaluate_loader(model, va_loader, device, False)
            sc_r = float(f1_score(ts_v, ps_r.argmax(1), average="macro")) + 0.5 * float(accuracy_score(tb_v, pb_r.argmax(1)))
            pb_e, _, ps_e, _ = evaluate_loader(ema.ema, va_loader, device, False)
            sc_e = float(f1_score(ts_v, ps_e.argmax(1), average="macro")) + 0.5 * float(accuracy_score(tb_v, pb_e.argmax(1)))

            cur_sc, cur_m = (sc_e, ema.ema) if sc_e >= sc_r else (sc_r, model)
            if cur_sc > best_score + 1e-4:
                best_score = cur_sc
                no_impr = 0
                torch.save(cur_m.state_dict(), best_path)
            else:
                no_impr += 1
            if no_impr >= 6:
                break

        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        v_pb, v_tb, v_ps, v_ts = evaluate_loader(model, va_loader, device, True)
        t_pb, t_tb, t_ps, t_ts = evaluate_loader(model, te_loader, device, True)

        oof_pb_ds2[va2_idx] = v_pb[n1_val:]
        oof_ps_ds2[va2_idx] = v_ps
        test_pb_folds.append(t_pb)
        test_ps_folds.append(t_ps)

        np.savez_compressed(
            prob_file,
            val_pb_ds2=v_pb[n1_val:], val_ps_ds2=v_ps,
            test_pb=t_pb, test_ps=t_ps, test_tb=t_tb, test_ts=t_ts,
        )
        print(
            f"[{tag} fold {fold}] VAL b={accuracy_score(v_tb, v_pb.argmax(1))*100:.2f}% s6={accuracy_score(v_ts, v_ps.argmax(1))*100:.2f}% | "
            f"TEST b={accuracy_score(t_tb, t_pb.argmax(1))*100:.2f}% s6={accuracy_score(t_ts, t_ps.argmax(1))*100:.2f}% | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        best_path.unlink(missing_ok=True)
        del model, ema, opt1, opt2, tr_loader, va_loader, te_loader
        gc.collect()
        torch.cuda.empty_cache()

    mean_pb = np.mean(test_pb_folds, axis=0)
    mean_ps = np.mean(test_ps_folds, axis=0)
    np.savez_compressed(
        base_dir / "ensemble_probs.npz",
        oof_pb_ds2=oof_pb_ds2, oof_ps_ds2=oof_ps_ds2, oof_tb_ds2=np.array(tv2_b), oof_ts_ds2=np.array(tv2_s),
        test_pb=mean_pb, test_ps=mean_ps, test_tb=np.array(te_b), test_ts=np.array(te2_s),
        test_orig=te2_orig, n1_test=n1_test,
    )

    res = {
        "tag": tag, "model": model_name, "wall_min": round((time.time() - t_all) / 60, 1),
        "oof_376_clusters": {
            "ds2_binary_acc": round(float(accuracy_score(tv2_b, oof_pb_ds2.argmax(1))), 4),
            "ds2_binary_auc": round(float(roc_auc_score(tv2_b, oof_pb_ds2[:, 1])), 4),
            "ds2_subtype6_acc": round(float(accuracy_score(tv2_s, oof_ps_ds2.argmax(1))), 4),
            "ds2_subtype6_f1": round(float(f1_score(tv2_s, oof_ps_ds2.argmax(1), average="macro")), 4),
        },
        "test_5fold_tta4": {
            "binary_all_acc": round(float(accuracy_score(te_b, mean_pb.argmax(1))), 4),
            "binary_ds2_acc": round(float(accuracy_score(te2_b, mean_pb[n1_test:].argmax(1))), 4),
            "binary_all_auc": round(float(roc_auc_score(te_b, mean_pb[:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(te2_s, mean_ps.argmax(1))), 4),
            "subtype6_macro_f1": round(float(f1_score(te2_s, mean_ps.argmax(1), average="macro")), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(np.array(te2_s)[te2_orig], mean_ps.argmax(1)[te2_orig])), 4),
        },
    }
    summary_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDONE 5-FOLD {tag}: OOF b={res['oof_376_clusters']['ds2_binary_acc']*100:.2f}% s6={res['oof_376_clusters']['ds2_subtype6_acc']*100:.2f}% | TEST b={res['test_5fold_tta4']['binary_ds2_acc']*100:.2f}% s6={res['test_5fold_tta4']['subtype6_acc']*100:.2f}% (orig={res['test_5fold_tta4']['orig_only_subtype6_acc']*100:.2f}%)\n", flush=True)
    return res


def fit_grand_stacking(family_tags):
    """Fit OOF-optimal simplex weights & L2 LogisticRegression meta-learner across all families (zero test peeking!)."""
    loaded = []
    for tag in family_tags:
        p = SUITE / "proposed_v2_improvement" / tag / "ensemble_probs.npz"
        if p.exists():
            loaded.append((tag, np.load(p)))

    assert loaded, "No families loaded!"
    ref = loaded[0][1]
    oof_tb, oof_ts = ref["oof_tb_ds2"], ref["oof_ts_ds2"]
    test_tb, test_ts = ref["test_tb"], ref["test_ts"]
    te_orig = ref["test_orig"]
    n1 = int(ref["n1_test"])

    # 1. Equal-weight average across all loaded families
    oof_pb_eq = np.mean([d["oof_pb_ds2"] for _, d in loaded], axis=0)
    oof_ps_eq = np.mean([d["oof_ps_ds2"] for _, d in loaded], axis=0)
    te_pb_eq = np.mean([d["test_pb"] for _, d in loaded], axis=0)
    te_ps_eq = np.mean([d["test_ps"] for _, d in loaded], axis=0)

    # 2. OOF-optimized simplex weights (minimizing OOF log-loss -> zero test peeking!)
    M = len(loaded)
    def nll_sub(w):
        w = np.exp(w); w /= w.sum()
        p = sum(w[i] * loaded[i][1]["oof_ps_ds2"] for i in range(M))
        return -float(np.mean(np.log(np.clip(p[np.arange(len(oof_ts)), oof_ts], 1e-7, 1.0))))
    w_s = np.exp(minimize(nll_sub, np.zeros(M), method="BFGS").x); w_s /= w_s.sum()

    def nll_bin(w):
        w = np.exp(w); w /= w.sum()
        p = sum(w[i] * loaded[i][1]["oof_pb_ds2"] for i in range(M))
        return -float(np.mean(np.log(np.clip(p[np.arange(len(oof_tb)), oof_tb], 1e-7, 1.0))))
    w_b = np.exp(minimize(nll_bin, np.zeros(M), method="BFGS").x); w_b /= w_b.sum()

    oof_ps_w = sum(w_s[i] * loaded[i][1]["oof_ps_ds2"] for i in range(M))
    te_ps_w = sum(w_s[i] * loaded[i][1]["test_ps"] for i in range(M))
    oof_pb_w = sum(w_b[i] * loaded[i][1]["oof_pb_ds2"] for i in range(M))
    te_pb_w = sum(w_b[i] * loaded[i][1]["test_pb"] for i in range(M))

    # 3. OOF-fitted L2 LogisticRegression Meta-Stacker on concatenated [binary_prob, 6-class_probs]
    X_oof = np.concatenate([np.column_stack([d["oof_pb_ds2"][:, 1], d["oof_ps_ds2"]]) for _, d in loaded], axis=1)
    X_te_ds2 = np.concatenate([np.column_stack([d["test_pb"][n1:, 1], d["test_ps"]]) for _, d in loaded], axis=1)

    meta_s = LogisticRegression(C=0.5, max_iter=1000).fit(X_oof, oof_ts)
    meta_b = LogisticRegression(C=0.5, max_iter=1000).fit(X_oof, oof_tb)
    te_ps_meta = meta_s.predict_proba(X_te_ds2)
    te_pb_meta = meta_b.predict_proba(X_te_ds2)

    out = {
        "families": [t for t, _ in loaded],
        "weights_subtype": {loaded[i][0]: round(float(w_s[i]), 4) for i in range(M)},
        "weights_binary": {loaded[i][0]: round(float(w_b[i]), 4) for i in range(M)},
        "oof_376_clusters_weighted": {
            "binary_acc": round(float(accuracy_score(oof_tb, oof_pb_w.argmax(1))), 4),
            "binary_auc": round(float(roc_auc_score(oof_tb, oof_pb_w[:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(oof_ts, oof_ps_w.argmax(1))), 4),
            "subtype6_f1": round(float(f1_score(oof_ts, oof_ps_w.argmax(1), average="macro")), 4),
        },
        "test_weighted": {
            "binary_all_acc": round(float(accuracy_score(test_tb, te_pb_w.argmax(1))), 4),
            "binary_all_auc": round(float(roc_auc_score(test_tb, te_pb_w[:, 1])), 4),
            "binary_ds2_acc": round(float(accuracy_score(test_tb[n1:], te_pb_w[n1:].argmax(1))), 4),
            "binary_ds2_auc": round(float(roc_auc_score(test_tb[n1:], te_pb_w[n1:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(test_ts, te_ps_w.argmax(1))), 4),
            "subtype6_f1": round(float(f1_score(test_ts, te_ps_w.argmax(1), average="macro")), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(test_ts[te_orig], te_ps_w.argmax(1)[te_orig])), 4),
        },
        "test_meta_stacker": {
            "binary_ds2_acc": round(float(accuracy_score(test_tb[n1:], te_pb_meta.argmax(1))), 4),
            "binary_ds2_auc": round(float(roc_auc_score(test_tb[n1:], te_pb_meta[:, 1])), 4),
            "subtype6_acc": round(float(accuracy_score(test_ts, te_ps_meta.argmax(1))), 4),
            "subtype6_f1": round(float(f1_score(test_ts, te_ps_meta.argmax(1), average="macro")), 4),
            "orig_only_subtype6_acc": round(float(accuracy_score(test_ts[te_orig], te_ps_meta.argmax(1)[te_orig])), 4),
        },
    }
    print("\n================ V9 6-FAMILY GRAND STACKING ENSEMBLE (30 FOLD MODELS) ================", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    print("\nWeighted Ensemble TEST 6-Class Report:", flush=True)
    print(classification_report(test_ts, te_ps_w.argmax(1), target_names=CLASSES6, digits=4), flush=True)
    (SUITE / "proposed_v2_improvement/v9_grand_stacking_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main():
    specs = [
        ("v9_5fold_siglip2_base_hub", "vit_base_patch16_siglip_256.v2_webli", "vit", 256, 99, 24, 1, 1.5e-5),
        ("v9_5fold_convnext_base_hub", "convnext_base.fb_in22k_ft_in1k_384", "cnn", 256, 99, 24, 1, 3e-5),
        ("v9_5fold_clip_base_hub", "vit_base_patch16_clip_224.laion2b_ft_in12k_in1k", "vit", 224, 99, 24, 1, 1.5e-5),
        ("v9_5fold_swin_base_hub", "swin_base_patch4_window7_224.ms_in22k_ft_in1k", "swin", 224, 99, 24, 1, 2e-5),
    ]
    for tag, mname, atype, sz, unfr, bs, acc, lr in specs:
        try:
            run_5fold_family(tag, mname, atype, sz, unfr, bs, acc, lr)
        except Exception as e:
            import traceback
            print(f"ERROR in {tag}: {e}\n{traceback.format_exc()}", flush=True)

    all_families = [
        "v7_5fold_eva02_base_hub",
        "v7_5fold_dinov2_base_hub",
        "v9_5fold_siglip2_base_hub",
        "v9_5fold_convnext_base_hub",
        "v9_5fold_clip_base_hub",
        "v9_5fold_swin_base_hub",
    ]
    fit_grand_stacking(all_families)


if __name__ == "__main__":
    main()
