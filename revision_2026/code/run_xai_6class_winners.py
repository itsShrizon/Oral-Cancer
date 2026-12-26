"""
Complete XAI, Faithfulness, Confusion Matrix, Corruption Robustness, and GPU Efficiency Suite
for BOTH new 6-class winners on the 100% leak-free Testing/ split (N=823 DS2 + 33 DS1):
  1. kd_convnext_atto_hub (3.62M params, 13.9 MB — Ultra-Lightweight Edge Tier)
  2. v6_6cls_eva02_hub    (87.09M params, 332 MB — High-Accuracy Clinical Tier)
"""
import collections
import csv
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.flop_counter import FlopCounterMode

SUITE = Path(__file__).resolve().parent.parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from configs.config import DS2_MANIFEST, DS2_ROOT
from data.dataset import load_dataset1_split
from models.custom_efficientnet.attention_hub import AttentionHubV2

CLASSES6 = ["CaS", "CoS", "Gum", "Cancer", "OLP", "OT"]
LABEL_TO_6 = {"CaS": 0, "CoS": 1, "Gum": 2, "MC": 3, "OC": 3, "OLP": 4, "OT": 5}
FRACTIONS = np.linspace(0, 1, 21)
OUT = SUITE / "xai_6class_winners"


# --- Model definitions matching saved checkpoints exactly ---
class TinyBackboneHubStudent(nn.Module):
    def __init__(self, model_name="convnext_atto.d2_in1k", is_vit=False, img_size=224, dropout=0.35):
        super().__init__()
        self.is_vit = is_vit
        self.encoder = timm.create_model(model_name, pretrained=False, num_classes=0, drop_path_rate=0.15)
        with torch.no_grad():
            fmap, cls_tok = self._extract_spatial(torch.zeros(1, 3, img_size, img_size))
            c_dim = fmap.shape[1]
            out_dim = c_dim + (cls_tok.shape[1] if cls_tok is not None else 0)
        hub_ch = min(128, c_dim)
        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, hub_ch, 1, bias=False), nn.BatchNorm2d(hub_ch), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=hub_ch, out_channels=hub_ch)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(hub_ch, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))
        self.head_binary = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 192), nn.GELU(), nn.Linear(192, 2))
        self.head_subtype = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 192), nn.GELU(), nn.Linear(192, 6))
        self.last_fmap = None

    def _extract_spatial(self, x):
        return self.encoder.forward_features(x), None

    def forward(self, x):
        fmap, cls_tok = self._extract_spatial(x)
        h = self.hub_proj_out(self.hub_v2(self.hub_proj_in(fmap)))
        fmap_att = fmap + self.hub_gamma * h
        if fmap_att.requires_grad:
            fmap_att.retain_grad()
        self.last_fmap = fmap_att
        pooled = fmap_att.mean(dim=(2, 3))
        vec = torch.cat([cls_tok, pooled], dim=1) if cls_tok is not None else pooled
        return self.head_binary(vec), self.head_subtype(vec)


class Clinical6ClassHubModel(nn.Module):
    def __init__(self, model_name="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", img_size=224, dropout=0.4):
        super().__init__()
        self.encoder = timm.create_model(model_name, pretrained=False, num_classes=0, drop_path_rate=0.2, img_size=img_size)
        with torch.no_grad():
            fmap, cls_tok = self._extract_spatial(torch.zeros(1, 3, img_size, img_size))
            c_dim = fmap.shape[1]
            out_dim = c_dim * (2 if cls_tok is not None else 1)
        self.hub_proj_in = nn.Sequential(nn.Conv2d(c_dim, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.hub_v2 = AttentionHubV2(in_channels=256, out_channels=256)
        self.hub_proj_out = nn.Sequential(nn.Conv2d(256, c_dim, 1, bias=False), nn.BatchNorm2d(c_dim))
        self.hub_gamma = nn.Parameter(torch.zeros(1, c_dim, 1, 1))
        self.head_binary = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 2))
        self.head_subtype = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, 256), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(256, 6))
        self.last_fmap = None

    def _extract_spatial(self, x):
        feat = self.encoder.forward_features(x)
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
        if fmap_att.requires_grad:
            fmap_att.retain_grad()
        self.last_fmap = fmap_att
        pooled = fmap_att.mean(dim=(2, 3))
        vec = torch.cat([cls_tok, pooled], dim=1) if cls_tok is not None else pooled
        return self.head_binary(vec), self.head_subtype(vec)


def gradcam_pp(model, x, target_idx):
    model.zero_grad(set_to_none=True)
    x_req = x.detach().clone().requires_grad_(True)
    _, out_s = model(x_req)
    score = out_s[0, target_idx]
    score.backward()
    a = model.last_fmap.detach()
    g = model.last_fmap.grad.detach()
    g2 = g * g
    g3 = g2 * g
    alpha = g2 / (2 * g2 + a.sum((2, 3), keepdim=True) * g3 + 1e-6)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    weights = (alpha * torch.relu(g)).sum((2, 3), keepdim=True)
    heat = torch.relu((weights * a).sum(1, keepdim=True))
    heat = heat - heat.amin((2, 3), keepdim=True)
    heat = heat / (heat.amax((2, 3), keepdim=True) + 1e-7)
    heat = F.interpolate(heat, size=(224, 224), mode="bilinear", align_corners=False)
    return heat[0, 0].cpu().numpy()


def overlay_cam(rgb, heat):
    colors = plt.get_cmap("jet")(heat)[..., :3]
    return np.clip((0.5 * rgb + 0.5 * colors) * 255, 0, 255).astype(np.uint8)


def perturbation_curves(model, x, baseline, heat, target, rng):
    cells = heat.reshape(14, 16, 14, 16).mean((1, 3)).ravel()
    orders = [np.argsort(-cells, kind="stable"), rng.permutation(196)]
    imgs = []
    for order in orders:
        for insertion in [True, False]:
            for frac in FRACTIONS:
                mask = np.zeros(196, dtype=np.float32)
                mask[order[: round(frac * 196)]] = 1.0
                mask = torch.from_numpy(mask.reshape(14, 14).repeat(16, 0).repeat(16, 1)).to(x.device)[None]
                if not insertion:
                    mask = 1.0 - mask
                imgs.append(baseline + (x - baseline) * mask)
    with torch.inference_mode():
        scores = []
        for i in range(0, len(imgs), 32):
            with torch.amp.autocast("cuda"):
                _, os_ = model(torch.stack(imgs[i : i + 32]))
            scores.append(F.softmax(os_.float(), dim=1)[:, target].cpu())
        scores = torch.cat(scores).numpy()
    return scores.reshape(4, 21)


def corrupt_img(im, kind, lvl, rng):
    if kind == "clean":
        return im
    if kind == "gaussian_blur":
        return im.filter(ImageFilter.GaussianBlur(radius=[1.0, 2.0, 3.0, 4.0, 5.0][lvl - 1]))
    if kind == "gaussian_noise":
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, [0.03, 0.06, 0.10, 0.15, 0.20][lvl - 1], arr.shape), 0.0, 1.0)
        return Image.fromarray((arr * 255).astype(np.uint8))
    if kind == "jpeg_compression":
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=[60, 40, 25, 15, 8][lvl - 1])
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "illumination":
        return ImageEnhance.Brightness(im).enhance([0.75, 0.60, 0.45, 1.35, 1.60][lvl - 1])
    raise ValueError(kind)


def benchmark_gpu(model, device):
    x1 = torch.randn(1, 3, 224, 224, device=device)
    x32 = torch.randn(32, 3, 224, 224, device=device)
    with torch.inference_mode():
        with FlopCounterMode(display=False) as fc:
            _ = model(x1)
        flops = int(fc.get_total_flops())
        for _ in range(25):
            _ = model(x1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(80):
            _ = model(x1)
        torch.cuda.synchronize()
        lat1 = (time.perf_counter() - t0) / 80 * 1000.0
        mem1 = torch.cuda.max_memory_allocated() / (1024 ** 2)

        for _ in range(15):
            _ = model(x32)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(40):
            _ = model(x32)
        torch.cuda.synchronize()
        lat32 = (time.perf_counter() - t0) / 40 * 1000.0
        mem32 = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return {
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "gmacs": round((flops // 2) / 1e9, 4),
        "latency_b1_ms": round(lat1, 2),
        "latency_b32_ms": round(lat32, 2),
        "throughput_b32_fps": round(32.0 / (lat32 / 1000.0), 1),
        "peak_vram_b32_mb": round(mem32, 1),
    }


def analyze_model(tag, model, ckpt_path, mean, std, raw_ds2, paths_ds2, ys_ds2, yb_ds2, device):
    print(f"\n=== XAI + Corruption + Efficiency: {tag} ===", flush=True)
    dst = OUT / tag
    dst.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)

    # 1. GPU efficiency
    eff = benchmark_gpu(model, device)
    eff["ckpt_mb"] = ckpt_mb
    print(f"  Efficiency: {eff}", flush=True)

    tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    tensors = [tfm(im) for im in raw_ds2]

    # 2. Predictions (clean no-TTA for Grad-CAM consistency)
    probs_b, probs_s = [], []
    with torch.inference_mode():
        for i in range(0, len(tensors), 64):
            batch = torch.stack(tensors[i : i + 64]).to(device)
            with torch.amp.autocast("cuda"):
                ob, os_ = model(batch)
            probs_b.append(F.softmax(ob.float(), dim=1).cpu().numpy())
            probs_s.append(F.softmax(os_.float(), dim=1).cpu().numpy())
    probs_b = np.concatenate(probs_b)
    probs_s = np.concatenate(probs_s)
    preds_b = probs_b.argmax(1)
    preds_s = probs_s.argmax(1)

    # 3. Grad-CAM++ Faithfulness (all 823 DS2 test images) + visual panels
    rng = np.random.default_rng(42)
    all_curves = np.zeros((len(ys_ds2), 4, 21), dtype=np.float32)
    misclassified = []
    correct_by_cls = {c: None for c in range(6)}
    err_panels = []

    for idx, im in enumerate(raw_ds2):
        im224 = im.resize((224, 224))
        x = tensors[idx].unsqueeze(0).to(device)
        base = tfm(im224.filter(ImageFilter.GaussianBlur(radius=12))).to(device)
        rgb = np.asarray(im224, dtype=np.float32) / 255.0
        pred, true = int(preds_s[idx]), int(ys_ds2[idx])
        heat = gradcam_pp(model, x, pred)
        all_curves[idx] = perturbation_curves(model, x[0], base, heat, pred, rng)

        if pred == true and correct_by_cls[true] is None:
            correct_by_cls[true] = (rgb, overlay_cam(rgb, heat), CLASSES6[true], float(probs_s[idx, pred]))
        elif pred != true:
            sp = np.sort(probs_s[idx])[::-1]
            misclassified.append({
                "index": idx, "path": paths_ds2[idx], "true": CLASSES6[true], "pred": CLASSES6[pred],
                "pred_prob": round(float(probs_s[idx, pred]), 4), "true_prob": round(float(probs_s[idx, true]), 4),
                "margin": round(float(sp[0] - sp[1]), 4),
            })
            if len(err_panels) < 6:
                err_panels.append((rgb, overlay_cam(rgb, heat), CLASSES6[true], CLASSES6[pred], float(probs_s[idx, pred])))

    ins_cam = float(np.trapezoid(all_curves[:, 0, :], FRACTIONS, axis=1).mean())
    del_cam = float(np.trapezoid(all_curves[:, 1, :], FRACTIONS, axis=1).mean())
    ins_rnd = float(np.trapezoid(all_curves[:, 2, :], FRACTIONS, axis=1).mean())
    del_rnd = float(np.trapezoid(all_curves[:, 3, :], FRACTIONS, axis=1).mean())
    print(f"  Faithfulness: Ins={ins_cam:.4f} (rnd={ins_rnd:.4f}, +{ins_cam-ins_rnd:.4f}) | Del={del_cam:.4f} (rnd={del_rnd:.4f}, -{del_rnd-del_cam:.4f})", flush=True)

    # Save Faithfulness figure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(FRACTIONS, all_curves[:, 0, :].mean(0), lw=2, label=f"Grad-CAM++ (AUC={ins_cam:.3f})")
    a1.plot(FRACTIONS, all_curves[:, 2, :].mean(0), "--", lw=2, label=f"Random (AUC={ins_rnd:.3f})")
    a1.set_title(f"{tag} — Insertion (Higher=Better)"); a1.set_xlabel("Fraction Revealed"); a1.set_ylabel("Prob"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(FRACTIONS, all_curves[:, 1, :].mean(0), lw=2, label=f"Grad-CAM++ (AUC={del_cam:.3f})")
    a2.plot(FRACTIONS, all_curves[:, 3, :].mean(0), "--", lw=2, label=f"Random (AUC={del_rnd:.3f})")
    a2.set_title(f"{tag} — Deletion (Lower=Better)"); a2.set_xlabel("Fraction Occluded"); a2.set_ylabel("Prob"); a2.legend(); a2.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(dst / "faithfulness_curves.png", dpi=200); plt.close(fig)

    # Save Correct + Error Grad-CAM++ Panel (2 rows x 6 cols)
    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    for i in range(6):
        item = correct_by_cls[i]
        if item:
            axes[0, i].imshow(item[1])
            axes[0, i].set_title(f"OK: {item[2]} ({item[3]:.2f})", fontsize=9, color="green")
        axes[0, i].axis("off")
        if i < len(err_panels):
            e = err_panels[i]
            axes[1, i].imshow(e[1])
            axes[1, i].set_title(f"T:{e[2]} -> P:{e[3]} ({e[4]:.2f})", fontsize=9, color="red")
        axes[1, i].axis("off")
    plt.suptitle(f"{tag} — Grad-CAM++ Overlays (Top: Correct 6 Classes | Bottom: Misclassified)", fontsize=11)
    plt.tight_layout(); fig.savefig(dst / "gradcam_panels.png", dpi=200); plt.close(fig)

    # Save Confusion Matrices (6-class + Binary)
    cm6 = confusion_matrix(ys_ds2, preds_s, labels=list(range(6)))
    cm6_n = cm6 / np.maximum(cm6.sum(1, keepdims=True), 1)
    cmb = confusion_matrix(yb_ds2, preds_b, labels=[0, 1])
    cmb_n = cmb / np.maximum(cmb.sum(1, keepdims=True), 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.imshow(cm6_n, cmap="Blues", vmin=0, vmax=1)
    a1.set_xticks(range(6)); a1.set_xticklabels(CLASSES6, rotation=30)
    a1.set_yticks(range(6)); a1.set_yticklabels(CLASSES6)
    a1.set_title(f"{tag} — 6-Class (Acc={accuracy_score(ys_ds2, preds_s)*100:.2f}%)")
    for r in range(6):
        for c in range(6):
            a1.text(c, r, f"{cm6[r,c]}\n({cm6_n[r,c]*100:.0f}%)", ha="center", va="center", fontsize=7.5, color="white" if cm6_n[r,c]>0.5 else "black")
    a2.imshow(cmb_n, cmap="Greens", vmin=0, vmax=1)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["Benign", "Cancer"])
    a2.set_yticks([0, 1]); a2.set_yticklabels(["Benign", "Cancer"])
    a2.set_title(f"{tag} — Binary DS2 (Acc={accuracy_score(yb_ds2, preds_b)*100:.2f}%)")
    for r in range(2):
        for c in range(2):
            a2.text(c, r, f"{cmb[r,c]}\n({cmb_n[r,c]*100:.1f}%)", ha="center", va="center", fontsize=10, color="white" if cmb_n[r,c]>0.5 else "black")
    plt.tight_layout(); fig.savefig(dst / "confusion_matrices.png", dpi=200); plt.close(fig)

    # Save misclassified CSV & confusion pairs
    with (dst / "misclassified_cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["index", "path", "true", "pred", "pred_prob", "true_prob", "margin"])
        w.writeheader(); w.writerows(misclassified)
    pairs = [{"true": t, "pred": p, "count": cnt} for (t, p), cnt in collections.Counter((m["true"], m["pred"]) for m in misclassified).most_common(10)]
    (dst / "confusion_pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")

    # 4. Controlled Corruption Robustness (clean + 4 corruptions x L3 & L5)
    corr_out = {}
    for kind, lvls in [("clean", [0]), ("gaussian_blur", [1, 3, 5]), ("gaussian_noise", [1, 3, 5]),
                       ("jpeg_compression", [1, 3, 5]), ("illumination", [1, 3, 5])]:
        for lvl in lvls:
            crng = np.random.default_rng(20261213 + lvl * 10)
            ct = [tfm(corrupt_img(im, kind, lvl, crng)) for im in raw_ds2]
            ps_c, pb_c = [], []
            with torch.inference_mode():
                for i in range(0, len(ct), 64):
                    with torch.amp.autocast("cuda"):
                        ob, os_ = model(torch.stack(ct[i : i + 64]).to(device))
                    pb_c.append(ob.argmax(1).cpu().numpy())
                    ps_c.append(os_.argmax(1).cpu().numpy())
            corr_out[f"{kind}_L{lvl}"] = {
                "subtype6_acc": round(float(accuracy_score(ys_ds2, np.concatenate(ps_c))), 4),
                "binary_ds2_acc": round(float(accuracy_score(yb_ds2, np.concatenate(pb_c))), 4),
            }
    print(f"  Corruption L3: blur={corr_out['gaussian_blur_L3']['subtype6_acc']*100:.1f}% noise={corr_out['gaussian_noise_L3']['subtype6_acc']*100:.1f}% jpeg={corr_out['jpeg_compression_L3']['subtype6_acc']*100:.1f}% illum={corr_out['illumination_L3']['subtype6_acc']*100:.1f}%", flush=True)

    return {
        "model": tag,
        "efficiency": eff,
        "clean_no_tta": {
            "ds2_binary_acc": round(float(accuracy_score(yb_ds2, preds_b)), 4),
            "ds2_binary_auc": round(float(roc_auc_score(yb_ds2, probs_b[:, 1])), 4),
            "ds2_subtype6_acc": round(float(accuracy_score(ys_ds2, preds_s)), 4),
            "ds2_subtype6_f1": round(float(f1_score(ys_ds2, preds_s, average="macro")), 4),
            "n_errors": len(misclassified),
        },
        "xai_faithfulness": {
            "insertion_auc_cam": round(ins_cam, 4), "insertion_auc_random": round(ins_rnd, 4), "insertion_gain": round(ins_cam - ins_rnd, 4),
            "deletion_auc_cam": round(del_cam, 4), "deletion_auc_random": round(del_rnd, 4), "deletion_drop": round(del_rnd - del_cam, 4),
            "top_confusion_pairs": pairs[:5],
        },
        "corruption_robustness": corr_out,
    }


def main():
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    raw_ds2, paths_ds2, ys_ds2, yb_ds2 = [], [], [], []
    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "Testing":
                fp = os.path.join(DS2_ROOT, r["output"].replace("/", os.sep))
                paths_ds2.append(fp)
                y6 = LABEL_TO_6[r["label"]]
                ys_ds2.append(y6)
                yb_ds2.append(1 if y6 == 3 else 0)
                with Image.open(fp) as im:
                    raw_ds2.append(im.convert("RGB").copy())
    ys_ds2, yb_ds2 = np.array(ys_ds2), np.array(yb_ds2)

    m1 = TinyBackboneHubStudent("convnext_atto.d2_in1k", False, 224).to(device)
    c1 = timm.data.resolve_model_data_config(m1.encoder)
    r1 = analyze_model(
        "kd_convnext_atto_hub_3.6M", m1,
        SUITE / "proposed_v2_improvement/v10_tiny_kd/kd_convnext_atto_hub/seed_42/best_model.pth",
        c1.get("mean", (0.485, 0.456, 0.406)), c1.get("std", (0.229, 0.224, 0.225)),
        raw_ds2, paths_ds2, ys_ds2, yb_ds2, device,
    )
    del m1; torch.cuda.empty_cache()

    m2 = Clinical6ClassHubModel("eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", 224).to(device)
    c2 = timm.data.resolve_model_data_config(m2.encoder)
    r2 = analyze_model(
        "eva02_hub_87.1M", m2,
        SUITE / "proposed_v2_improvement/v6_6cls_eva02_hub/seed_42/best_model.pth",
        c2.get("mean", (0.485, 0.456, 0.406)), c2.get("std", (0.229, 0.224, 0.225)),
        raw_ds2, paths_ds2, ys_ds2, yb_ds2, device,
    )
    del m2; torch.cuda.empty_cache()

    summary = {"kd_convnext_atto_hub_3.6M": r1, "eva02_hub_87.1M": r2}
    (OUT / "xai_6class_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL XAI & EXPLAINABILITY COMPLETE -> {OUT / 'xai_6class_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
