"""
Unified, leak-free training and evaluation runner for a single (model, seed, task, mapping) job.
Uses the exact baseline paper recipe:
  - AdamW, lr=1e-4, weight_decay=1e-4, batch_size=64, CosineAnnealingLR
  - max_epochs=200, early stopping patience=15, min_delta=1e-4, pretrained=False, dropout=0.5
  - Checkpoint selected by minimum validation loss; frozen test evaluation once, no TTA.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Ensure core/ is on sys.path
CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from configs.config import (
    BATCH_SIZE,
    DROPOUT,
    DS2_CLASSES,
    DS2_MANIFEST,
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    NUM_EPOCHS,
    NUM_SUBTYPES,
    WEIGHT_DECAY,
)
from data.dataset import (
    OralPathologyDataset,
    load_dataset1_split,
    load_dataset2_split,
    verify_leak_free_ds2,
)
from data.transforms import train_transform, val_transform
from engine.trainer import train_one_epoch, validate
from models.architecture import MultiTaskOralClassifier
from models.loss import MultiTaskLoss
from utils.ablation import ABLATIONS, branches_for
from utils.common import get_device, set_seed


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_metrics(y_true, y_pred, probs=None, binary=False):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return {}
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1] if binary else list(range(NUM_SUBTYPES)))
    res = {
        "support": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }
    if binary:
        tn, fp, fn, tp = cm.ravel()
        res["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        res["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        if probs is not None and len(np.unique(y_true)) == 2:
            res["roc_auc"] = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        per_class_recall = {}
        for i, name in enumerate(DS2_CLASSES):
            denom = cm[i].sum()
            per_class_recall[name] = float(cm[i, i] / denom) if denom > 0 else 0.0
        res["per_class_recall"] = per_class_recall
        if probs is not None and len(np.unique(y_true)) == NUM_SUBTYPES:
            try:
                res["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
                )
            except Exception:
                res["roc_auc_ovr_macro"] = None
    return res


def load_original_ds2_test_filenames():
    orig_files = set()
    with open(DS2_MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "Testing" and r["kind"] == "original":
                orig_files.add(os.path.basename(r["output"]))
    return orig_files


def evaluate_full(model, loader, device):
    model.eval()
    probs_b, preds_b, targets_b = [], [], []
    probs_s, preds_s, targets_s = [], [], []
    with torch.inference_mode():
        for images, tb, ts in loader:
            images = images.to(device, non_blocking=True)
            out_b, out_s = model(images)
            pb = torch.softmax(out_b, dim=1).cpu().numpy()
            ps = torch.softmax(out_s, dim=1).cpu().numpy()
            probs_b.append(pb)
            preds_b.append(np.argmax(pb, axis=1))
            targets_b.append(tb.numpy())

            mask = ts.numpy() != -1
            if mask.any():
                probs_s.append(ps[mask])
                preds_s.append(np.argmax(ps[mask], axis=1))
                targets_s.append(ts.numpy()[mask])

    return {
        "probs_binary": np.concatenate(probs_b, axis=0),
        "preds_binary": np.concatenate(preds_b, axis=0),
        "targets_binary": np.concatenate(targets_b, axis=0),
        "probs_subtype": np.concatenate(probs_s, axis=0) if probs_s else np.zeros((0, NUM_SUBTYPES)),
        "preds_subtype": np.concatenate(preds_s, axis=0) if preds_s else np.zeros((0,), dtype=int),
        "targets_subtype": np.concatenate(targets_s, axis=0) if targets_s else np.zeros((0,), dtype=int),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="custom_efficientnet_v2")
    parser.add_argument("--hub-version", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--ablation", type=str, default=None, choices=sorted(ABLATIONS.keys()))
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-mode", type=str, default="multitask",
                        choices=["multitask", "binary_only", "subtype_only"])
    parser.add_argument("--clinical-mapping", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=NUM_EPOCHS)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE.json").exists():
        print(f"Already complete: {out_dir}")
        return

    # 1. Verify leak-free DS2
    ds2_check = verify_leak_free_ds2()

    # 2. Seed and device
    set_seed(args.seed)
    device = get_device()
    torch.set_num_threads(4)

    # 3. Load datasets
    ds1_tr_p, ds1_tr_b, ds1_tr_s = load_dataset1_split("train")
    ds1_va_p, ds1_va_b, ds1_va_s = load_dataset1_split("val")
    ds1_te_p, ds1_te_b, ds1_te_s = load_dataset1_split("test")

    ds2_tr_p, ds2_tr_b, ds2_tr_s = load_dataset2_split("train", clinical_mapping=args.clinical_mapping)
    ds2_va_p, ds2_va_b, ds2_va_s = load_dataset2_split("val", clinical_mapping=args.clinical_mapping)
    ds2_te_p, ds2_te_b, ds2_te_s = load_dataset2_split("test", clinical_mapping=args.clinical_mapping)

    if args.task_mode == "subtype_only":
        tr_p, tr_b, tr_s = ds2_tr_p, ds2_tr_b, ds2_tr_s
        va_p, va_b, va_s = ds2_va_p, ds2_va_b, ds2_va_s
        te_p, te_b, te_s = ds2_te_p, ds2_te_b, ds2_te_s
        n_ds1_test = 0
    else:
        tr_p = ds1_tr_p + ds2_tr_p
        tr_b = ds1_tr_b + ds2_tr_b
        tr_s = ds1_tr_s + ds2_tr_s
        va_p = ds1_va_p + ds2_va_p
        va_b = ds1_va_b + ds2_va_b
        va_s = ds1_va_s + ds2_va_s
        te_p = ds1_te_p + ds2_te_p
        te_b = ds1_te_b + ds2_te_b
        te_s = ds1_te_s + ds2_te_s
        n_ds1_test = len(ds1_te_p)

    train_ds = OralPathologyDataset(tr_p, tr_b, tr_s, transform=train_transform)
    val_ds = OralPathologyDataset(va_p, va_b, va_s, transform=val_transform)
    test_ds = OralPathologyDataset(te_p, te_b, te_s, transform=val_transform)

    dl_kwargs = dict(
        batch_size=BATCH_SIZE,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **dl_kwargs)

    # 4. Initialize model
    attn_branches = branches_for(args.ablation) if args.ablation is not None else None
    model = MultiTaskOralClassifier(
        backbone=args.backbone,
        num_subtypes=NUM_SUBTYPES,
        dropout=DROPOUT,
        pretrained=False,
        attention_branches=attn_branches,
        hub_version=args.hub_version,
        variant=args.variant,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    atomic_json(out_dir / "model_parameters.json", {
        "total": total_params,
        "trainable": trainable_params,
    })

    # 5. Loss, optimizer, scheduler
    if args.task_mode == "binary_only":
        criterion = MultiTaskLoss(weight_binary=1.0, weight_subtype=0.0)
    elif args.task_mode == "subtype_only":
        criterion = MultiTaskLoss(weight_binary=0.0, weight_subtype=1.0)
    else:
        criterion = MultiTaskLoss(weight_binary=1.0, weight_subtype=1.0)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-6)
    accum_steps = 4 if args.backbone == "vgg19" else 1

    best_loss = float("inf")
    best_epoch = -1
    epochs_no_impr = 0
    history = {
        "train_loss": [], "val_loss": [],
        "val_acc_b": [], "val_acc_s": [],
        "lr": [], "epoch_time_s": [],
    }
    best_path = out_dir / "best_model.pth"
    t0 = time.time()

    for epoch in range(args.max_epochs):
        ep_t0 = time.time()
        tr_loss, tr_lb, tr_ls, tr_ab, tr_as = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=None, grad_clip_norm=None, accum_steps=accum_steps,
        )
        val_loss, val_ab, val_as = validate(model, val_loader, criterion, device)
        scheduler.step()
        ep_sec = time.time() - ep_t0

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(val_loss))
        history["val_acc_b"].append(float(val_ab))
        history["val_acc_s"].append(float(val_as))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        history["epoch_time_s"].append(float(ep_sec))

        if val_loss < best_loss - EARLY_STOPPING_MIN_DELTA:
            best_loss = float(val_loss)
            best_epoch = epoch + 1
            epochs_no_impr = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_impr += 1

        if (epoch + 1) % 10 == 0 or epoch == 0 or epochs_no_impr == 0:
            print(
                f"Ep {epoch+1:3d}/{args.max_epochs} | tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
                f"| val_b={val_ab*100:.2f}% val_s={val_as*100:.2f}% | {ep_sec:.1f}s | no_impr={epochs_no_impr}",
                flush=True,
            )

        if epochs_no_impr >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch+1} (best epoch {best_epoch}, val_loss={best_loss:.4f})", flush=True)
            break

    train_wall_s = time.time() - t0
    atomic_json(out_dir / "history.json", history)

    # 6. Frozen test evaluation
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    res = evaluate_full(model, test_loader, device)

    orig_names = load_original_ds2_test_filenames()
    ds2_test_paths = te_p[n_ds1_test:]
    is_ds2_orig = np.array([os.path.basename(p) in orig_names for p in ds2_test_paths], dtype=bool)

    np.savez_compressed(
        out_dir / "test_predictions.npz",
        probs_binary=res["probs_binary"],
        preds_binary=res["preds_binary"],
        targets_binary=res["targets_binary"],
        probs_subtype=res["probs_subtype"],
        preds_subtype=res["preds_subtype"],
        targets_subtype=res["targets_subtype"],
        is_ds2_original=is_ds2_orig,
    )
    atomic_json(out_dir / "test_prediction_paths.json", te_p)

    # Compute rich metrics
    metrics = {
        "config": vars(args),
        "ds2_verification": ds2_check,
        "parameters": {"total": total_params, "trainable": trainable_params},
        "training": {
            "epochs_run": len(history["train_loss"]),
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
            "wall_time_s": train_wall_s,
            "mean_epoch_s": float(np.mean(history["epoch_time_s"])),
        },
        "binary": compute_metrics(res["targets_binary"], res["preds_binary"], res["probs_binary"], binary=True),
        "subtype": compute_metrics(res["targets_subtype"], res["preds_subtype"], res["probs_subtype"], binary=False),
        "ds1_binary": compute_metrics(
            res["targets_binary"][:n_ds1_test],
            res["preds_binary"][:n_ds1_test],
            res["probs_binary"][:n_ds1_test],
            binary=True,
        ) if n_ds1_test > 0 else {},
        "ds2_binary": compute_metrics(
            res["targets_binary"][n_ds1_test:],
            res["preds_binary"][n_ds1_test:],
            res["probs_binary"][n_ds1_test:],
            binary=True,
        ),
        "ds2_orig_binary": compute_metrics(
            res["targets_binary"][n_ds1_test:][is_ds2_orig],
            res["preds_binary"][n_ds1_test:][is_ds2_orig],
            res["probs_binary"][n_ds1_test:][is_ds2_orig],
            binary=True,
        ),
        "ds2_orig_subtype": compute_metrics(
            res["targets_subtype"][is_ds2_orig],
            res["preds_subtype"][is_ds2_orig],
            res["probs_subtype"][is_ds2_orig],
            binary=False,
        ),
    }
    atomic_json(out_dir / "detailed_metrics.json", metrics)
    atomic_json(out_dir / "COMPLETE.json", {
        "state": "complete",
        "binary_acc": metrics["binary"].get("accuracy"),
        "subtype_acc": metrics["subtype"].get("accuracy"),
        "ds2_orig_subtype_acc": metrics["ds2_orig_subtype"].get("accuracy"),
        "wall_time_s": train_wall_s,
    })
    print(
        f"DONE {out_dir.name} | bin={metrics['binary'].get('accuracy', 0)*100:.2f}% "
        f"| sub={metrics['subtype'].get('accuracy', 0)*100:.2f}% "
        f"| orig_sub={metrics['ds2_orig_subtype'].get('accuracy', 0)*100:.2f}% "
        f"| {train_wall_s/60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
