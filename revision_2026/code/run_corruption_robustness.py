"""
Controlled corruption robustness benchmark (Reviewer 6 Concern 9):
Evaluates frozen 5-seed proposed_v2 checkpoints under controlled severity levels (1-5) of:
  - Gaussian blur (radius 1, 2, 3, 4, 5)
  - Gaussian noise (sigma 0.03, 0.06, 0.10, 0.15, 0.20)
  - JPEG compression (quality 60, 40, 25, 15, 8)
  - Illumination/brightness shift (factor 0.75, 0.60, 0.45, 1.35, 1.60)
on the leak-free Dataset 2 Augmented 60-20-20 test set (823 images).
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score

SUITE = Path(__file__).resolve().parent
CORE = SUITE / "core"
sys.path.insert(0, str(CORE))

from data.transforms import val_transform
from models.architecture import MultiTaskOralClassifier

SEEDS = [42, 123, 2024, 3407, 7777]


def corrupt_image(im: Image.Image, kind: str, level: int, rng: np.random.Generator) -> Image.Image:
    if kind == "clean":
        return im
    if kind == "gaussian_blur":
        radii = [1.0, 2.0, 3.0, 4.0, 5.0]
        return im.filter(ImageFilter.GaussianBlur(radius=radii[level - 1]))
    if kind == "gaussian_noise":
        sigmas = [0.03, 0.06, 0.10, 0.15, 0.20]
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, sigmas[level - 1], arr.shape), 0.0, 1.0)
        return Image.fromarray((arr * 255).astype(np.uint8))
    if kind == "jpeg_compression":
        qualities = [60, 40, 25, 15, 8]
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=qualities[level - 1])
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "illumination":
        factors = [0.75, 0.60, 0.45, 1.35, 1.60]
        return ImageEnhance.Brightness(im).enhance(factors[level - 1])
    raise ValueError(kind)


def eval_batch(model, tensors, device):
    preds_b, preds_s = [], []
    with torch.inference_mode():
        for i in range(0, len(tensors), 64):
            batch = torch.stack(tensors[i : i + 64]).to(device)
            ob, os_ = model(batch)
            preds_b.append(ob.argmax(1).cpu().numpy())
            preds_s.append(os_.argmax(1).cpu().numpy())
    return np.concatenate(preds_b), np.concatenate(preds_s)


def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda")

    # Load paths and labels from seed 42
    ref_dir = SUITE / "runs" / "proposed_v2" / "seed_42"
    paths = json.loads((ref_dir / "test_prediction_paths.json").read_text())
    saved = np.load(ref_dir / "test_predictions.npz")
    ys = saved["targets_subtype"]
    yb_all = saved["targets_binary"]
    n1 = len(yb_all) - len(ys)
    yb = yb_all[n1:]
    ds2_paths = paths[n1:]

    # Preload RGB images once
    raw_images = []
    for p in ds2_paths:
        with Image.open(p) as im:
            raw_images.append(im.convert("RGB").copy())

    models = {}
    for s in SEEDS:
        rdir = SUITE / "runs" / "proposed_v2" / f"seed_{s}"
        if not (rdir / "COMPLETE.json").exists():
            continue
        m = MultiTaskOralClassifier(
            backbone="custom_efficientnet_v2", num_subtypes=7, dropout=0.5,
            pretrained=False, hub_version="v2",
        ).to(device)
        m.load_state_dict(torch.load(rdir / "best_model.pth", map_location=device, weights_only=True))
        m.eval()
        models[s] = m

    conditions = [("clean", 0)]
    for kind in ["gaussian_blur", "gaussian_noise", "jpeg_compression", "illumination"]:
        for lvl in range(1, 6):
            conditions.append((kind, lvl))

    results = []
    for kind, lvl in conditions:
        rng = np.random.default_rng(20261202 + lvl * 100)
        tensors = [val_transform(corrupt_image(im, kind, lvl, rng)) for im in raw_images]
        b_accs, s_accs = [], []
        for s, m in models.items():
            pb, ps = eval_batch(m, tensors, device)
            b_accs.append(float(accuracy_score(yb, pb)))
            s_accs.append(float(accuracy_score(ys, ps)))
        row = {
            "corruption": kind,
            "severity": lvl,
            "n_seeds": len(models),
            "ds2_binary_acc_mean": round(float(np.mean(b_accs)), 4),
            "ds2_binary_acc_sd": round(float(np.std(b_accs, ddof=1)), 4) if len(b_accs) > 1 else 0.0,
            "ds2_subtype_acc_mean": round(float(np.mean(s_accs)), 4),
            "ds2_subtype_acc_sd": round(float(np.std(s_accs, ddof=1)), 4) if len(s_accs) > 1 else 0.0,
        }
        results.append(row)
        print(f"{kind:18s} L{lvl} | bin={row['ds2_binary_acc_mean']*100:5.2f}% | sub={row['ds2_subtype_acc_mean']*100:5.2f}%", flush=True)

    out = SUITE / "corruption_robustness.json"
    out.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
