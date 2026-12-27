"""Train a semantic-segmentation model (U-Net or DeepLabV3+) on the prepared fabric-defect dataset.

    python src/train_seg.py --arch unet          --encoder resnet34 --epochs 80
    python src/train_seg.py --arch deeplabv3plus --encoder resnet34 --epochs 80

Both models use the same ImageNet-pretrained ResNet-34 encoder by default, so the comparison is
about the architecture. Uses the same split and masks as YOLO (run prepare_data.py first).

Loss: Cross-Entropy + Dice (Dice weighs every class equally, which helps the tiny needle marks).
Model selection: the epoch with the best validation mIoU over the 4 defect classes (best.pt).
Resume after a disconnect:  --resume runs/seg/<run>/weights/last.pt   (all settings come from it)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES  # noqa: E402
from metrics import SegEvaluator  # noqa: E402
from seg_data import IGNORE, SegDataset  # noqa: E402
from seg_models import build_model, count_params, pick_device, predict_logits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader, device, amp: bool) -> dict:
    model.eval()
    ev = SegEvaluator()
    for x, y, _ in loader:
        x = x.to(device)
        with torch.autocast(device.type, enabled=amp):
            pred = predict_logits(model, x).argmax(1)
        ev.update(y[0].numpy().astype(np.uint8), pred[0].byte().cpu().numpy())
    r = ev.compute()
    return {"val_mIoU": r["pixel"]["mIoU_defects"], "val_mDice": r["pixel"]["mDice_defects"],
            **{f"val_IoU_{n.replace(' ', '_')}": r["pixel"]["per_class"][n]["IoU"] for n in CLASS_NAMES}}


def save_curves(history: list[dict], out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130)
    ax[0].plot(ep, [h["train_loss"] for h in history], color="#257de0", lw=2)
    ax[0].set_title("Training loss (CE + Dice)", loc="left", fontsize=10, fontweight="bold")
    ax[0].set_xlabel("Epoch")
    v = [(h["epoch"], h["val_mIoU"]) for h in history if h.get("val_mIoU") is not None]
    if v:
        ax[1].plot(*zip(*v), color="#f47230", lw=2, marker="o", ms=3)
        b = max(v, key=lambda t: t[1])
        ax[1].annotate(f"best {b[1]:.3f} (epoch {b[0]})", b, xytext=(6, -14), textcoords="offset points",
                       fontsize=8.5, color="#191919")
    ax[1].set_title("Validation mIoU (4 defect classes)", loc="left", fontsize=10, fontweight="bold")
    ax[1].set_xlabel("Epoch")
    for a in ax:
        a.grid(color="#e6e6e6")
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus", "unetplusplus", "fpn"])
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--encoder-weights", default="imagenet", help="'imagenet' or 'none'")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--dice-weight", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=20, help="stop after this many validations without improvement")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--project", default=str(ROOT / "runs" / "seg"))
    ap.add_argument("--name", default=None, help="run name (default: <arch>_<encoder>_<crop>)")
    ap.add_argument("--device", default="auto", help="auto, cpu, 0 (first GPU)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of the TRAIN set (quick tests only)")
    ap.add_argument("--val-limit", type=int, default=0, help="validate on the first N images only (quick tests)")
    ap.add_argument("--resume", default=None, help="path to last.pt of an interrupted run")
    cli = ap.parse_args()

    ckpt = None
    if cli.resume:  # every setting comes from the checkpoint, except where the job runs
        ckpt = torch.load(cli.resume, map_location="cpu", weights_only=False)
        a = argparse.Namespace(**{**ckpt["args"], "device": cli.device, "workers": cli.workers})
        if ckpt.get("finished"):
            print(f"Run in {Path(cli.resume).parents[1]} already finished (best epoch {ckpt['best_epoch']}).")
            return
    else:
        a = cli
    name = a.name or f"{a.arch}_{a.encoder}_{a.crop}"
    a.name = name
    run = Path(a.project).resolve() / name
    (run / "weights").mkdir(parents=True, exist_ok=True)

    seed_all(a.seed)
    device = pick_device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    torch.backends.cudnn.benchmark = device.type == "cuda"

    train_ds = SegDataset(a.data, "train", train=True, crop=a.crop, fraction=a.fraction, seed=a.seed)
    val_ds = SegDataset(a.data, "valid", train=False, limit=a.val_limit)
    g = torch.Generator().manual_seed(a.seed)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=a.workers)

    weights = None if str(a.encoder_weights).lower() in ("none", "") else a.encoder_weights
    model = build_model(a.arch, a.encoder, weights if ckpt is None else None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    lr_at = lambda e: (e + 1) / max(1, a.warmup_epochs) if e < a.warmup_epochs else \
        0.5 * (1 + math.cos(math.pi * (e - a.warmup_epochs) / max(1, a.epochs - a.warmup_epochs)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    import segmentation_models_pytorch as smp
    ce = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE, from_logits=True)

    start, best, best_epoch, bad, history = 0, -1.0, -1, 0, []
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        if amp and ckpt["scaler"]:  # empty when the original run had no mixed precision
            scaler.load_state_dict(ckpt["scaler"])
        start, best, best_epoch, bad, history = (ckpt["epoch"] + 1, ckpt["best_score"], ckpt["best_epoch"],
                                                 ckpt["bad_epochs"], ckpt["history"])
        torch.set_rng_state(ckpt["torch_rng"])
        g.set_state(ckpt["loader_rng"])
        print(f"Resuming {name} from epoch {start + 1}/{a.epochs} (best val mIoU {best:.4f} at epoch {best_epoch})")

    print(f"{name}: {count_params(model):.1f}M params | train {len(train_ds)} images, val {len(val_ds)} | "
          f"device {device}{' + AMP' if amp else ''} | {a.epochs} epochs, batch {a.batch}, crop {a.crop}")
    (run / "args.json").write_text(json.dumps(vars(a), indent=2))
    t0 = time.time() - (ckpt["train_seconds"] if ckpt else 0)
    finished = False

    def save(path, epoch):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best, "best_epoch": best_epoch,
                    "bad_epochs": bad, "history": history, "args": vars(a), "arch": a.arch, "encoder": a.encoder,
                    "torch_rng": torch.get_rng_state(), "loader_rng": g.get_state(), "finished": finished,
                    "train_seconds": time.time() - t0, "class_names": CLASS_NAMES}, path)

    for epoch in range(start, a.epochs):
        model.train()
        train_ds.epoch = epoch
        dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        generator=g, pin_memory=device.type == "cuda")
        tl, n, te = 0.0, 0, time.time()
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                out = model(x)
                loss = ce(out, y) + a.dice_weight * dice(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()
        row = {"epoch": epoch + 1, "train_loss": tl / max(n, 1), "lr": opt.param_groups[0]["lr"],
               "epoch_seconds": round(time.time() - te, 1)}
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            row.update(validate(model, val_dl, device, amp))
            if row["val_mIoU"] > best:
                best, best_epoch, bad = row["val_mIoU"], epoch + 1, 0
                save(run / "weights" / "best.pt", epoch)
            else:
                bad += 1
        history.append(row)
        print(f"epoch {epoch + 1:3d}/{a.epochs}  loss {row['train_loss']:.4f}  "
              + (f"val mIoU {row['val_mIoU']:.4f}  (best {best:.4f} @ {best_epoch})  " if "val_mIoU" in row else "")
              + f"{row['epoch_seconds']}s", flush=True)
        stop = bad >= a.patience
        finished = stop or epoch + 1 == a.epochs
        save(run / "weights" / "last.pt", epoch)
        with open(run / "history.csv", "w", newline="") as f:
            keys = list(dict.fromkeys(k for h in history for k in h))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(history)
        save_curves(history, run / "results.png", f"{name}")
        if stop:
            print(f"Early stop: no improvement for {a.patience} validations.")
            break

    bestrow = next(h for h in history if h["epoch"] == best_epoch)
    summary = {"arch": a.arch, "encoder": a.encoder, "params_millions": round(count_params(model), 2),
               "crop": a.crop, "batch": a.batch, "epochs_requested": a.epochs, "epochs_run": history[-1]["epoch"],
               "best_epoch": best_epoch, "train_minutes": round((time.time() - t0) / 60, 1),
               "best_weights": str(run / "weights" / "best.pt"),
               **{k: v for k, v in bestrow.items() if k.startswith("val_")}}
    (run / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
