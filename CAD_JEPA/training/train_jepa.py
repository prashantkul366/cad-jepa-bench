"""
Stage 1: JEPA Self-Supervised Pretraining
==========================================
Purely self-supervised — text annotations not used.
Data source: Text2CAD pth files (T2C format, [272] flat token stream).

Run from repo root on Colab:
    python CAD_JEPA/training/train_jepa.py \
        --cad_seq_dir  /content/drive/MyDrive/cad-jepa-data/cad_seq \
        --prompt_path  /content/drive/MyDrive/cad-jepa-data/text2cad_raw/text2cad_v1.1/text2cad_v1.1.csv \
        --split_path   /content/drive/MyDrive/cad-jepa-data/text2cad_raw/text2cad_v1.1/train_test_val.json \
        --ckpt_dir     /content/drive/MyDrive/cad-jepa-checkpoints/jepa_v2 \
        --log_dir      /content/drive/MyDrive/cad-jepa-logs \
        --run_name     jepa_stage1_t2c_seed42
"""

import os
import sys
import argparse
import math
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

# ── Repo root on sys.path ─────────────────────────────────────────────────────
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from CAD_JEPA import (
    set_seed, worker_init_fn, get_generator,
    setup_logger, get_logger,
    GLOBAL_SEED,
)
from CAD_JEPA.config.configJEPA      import ConfigJEPA
from CAD_JEPA.models.jepa_encoder    import (
    CADJEPAEncoder, JEPAPredictor,
    block_mask, T2C_FLAG_PAD,
)
from CAD_JEPA.models.ema             import EMATargetEncoder
from CAD_JEPA.utils.schedulers       import WarmupCosineSchedule
from CAD_JEPA.utils.collapse_monitor import CollapseMonitor

from Cad_VLM.dataprep.t2c_dataset   import get_dataloaders


# ══════════════════════════════════════════════════════════════════════════════
# Arguments
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAD-JEPA Stage 1 pretraining")

    # Data
    p.add_argument("--cad_seq_dir", required=True)
    p.add_argument("--prompt_path", required=True)
    p.add_argument("--split_path",  required=True)

    # Output
    p.add_argument("--ckpt_dir",  required=True)
    p.add_argument("--log_dir",   default="logs")
    p.add_argument("--run_name",  default="jepa_stage1")

    # Training overrides
    p.add_argument("--epochs",      type=int,   default=None)
    p.add_argument("--batch_size",  type=int,   default=None)
    p.add_argument("--lr",          type=float, default=None)
    p.add_argument("--seed",        type=int,   default=GLOBAL_SEED)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--resume",      type=str,   default=None)
    p.add_argument("--save_every",  type=int,   default=10)
    p.add_argument("--fp16",        action="store_true")

    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Checkpoint helpers
# ══════════════════════════════════════════════════════════════════════════════

def save_checkpoint(
    path:          str,
    epoch:         int,
    encoder:       CADJEPAEncoder,
    predictor:     JEPAPredictor,
    ema:           EMATargetEncoder,
    optimizer:     torch.optim.Optimizer,
    scheduler:     WarmupCosineSchedule,
    best_val_loss: float,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":           epoch,
        "encoder":         encoder.state_dict(),
        "predictor":       predictor.state_dict(),
        "ema":             ema.state_dict(),
        "optimizer":       optimizer.state_dict(),
        "scheduler_step":  scheduler._step,   # WarmupCosineSchedule has no state_dict
        "best_val_loss":   best_val_loss,
    }, path)


def load_checkpoint(
    path:      str,
    encoder:   CADJEPAEncoder,
    predictor: JEPAPredictor,
    ema:       EMATargetEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineSchedule,
    device:    torch.device,
) -> tuple[int, float]:
    """Returns (start_epoch, best_val_loss)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    encoder.load_state_dict(ckpt["encoder"])
    predictor.load_state_dict(ckpt["predictor"])
    ema.load_state_dict(ckpt["ema"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler._step = ckpt.get("scheduler_step", 0)
    return ckpt["epoch"] + 1, ckpt.get("best_val_loss", float("inf"))


# ══════════════════════════════════════════════════════════════════════════════
# EMA momentum schedule
# ══════════════════════════════════════════════════════════════════════════════

def get_ema_tau(epoch: int, total_epochs: int, tau_base: float = 0.996) -> float:
    """Cosine ramp: starts at tau_base, approaches 1.0 by end of training."""
    return 1.0 - (1.0 - tau_base) * (
        math.cos(math.pi * epoch / total_epochs) + 1.0
    ) / 2.0


# ══════════════════════════════════════════════════════════════════════════════
# One epoch
# ══════════════════════════════════════════════════════════════════════════════

def run_epoch(
    loader,
    encoder:          CADJEPAEncoder,
    predictor:        JEPAPredictor,
    ema:              EMATargetEncoder,
    optimizer:        torch.optim.Optimizer,
    scheduler:        WarmupCosineSchedule,
    scaler:           GradScaler | None,
    device:           torch.device,
    cfg:              ConfigJEPA,
    is_train:         bool,
    collapse_monitor: CollapseMonitor | None = None,
) -> dict:

    encoder.train(is_train)
    predictor.train(is_train)

    total_loss       = 0.0
    total_cos_sim    = 0.0
    total_mask_ratio = 0.0
    n_batches        = 0
    last_rank_frac   = 1.0

    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for batch in loader:
            # ── Unpack ────────────────────────────────────────────────────────
            # Text2CAD_Dataset → (uid_level, cad_vec_dict, prompt, mask_cad_dict)
            _uid, cad_vec_dict, _prompt, _attn = batch

            cad_vec   = cad_vec_dict["cad_vec"].to(device)    # [B, 272]
            flag_vec  = cad_vec_dict["flag_vec"].to(device)   # [B, 272]
            index_vec = cad_vec_dict["index_vec"].to(device)  # [B, 272]

            # key_padding_mask: True = padding, ignored by attention
            key_pad_mask = (flag_vec == T2C_FLAG_PAD)          # [B, 272]

            # ── Block mask ────────────────────────────────────────────────────
            with torch.no_grad():
                mask = block_mask(index_vec, flag_vec)          # [B, 272] bool

            # Loss positions: masked AND not padding
            loss_mask = mask & (~key_pad_mask)                  # [B, 272] bool
            if not loss_mask.any():
                continue

            # ── Forward ───────────────────────────────────────────────────────
            with autocast(enabled=cfg.fp16):

                # Context encoder: masked positions → mask_token
                ctx_latent = encoder(
                    cad_vec,
                    mask=mask,
                    key_padding_mask=key_pad_mask,
                )  # [B, 272, d]

                # Target encoder: EMA, no grad, full input
                with torch.no_grad():
                    tgt_latent = ema(
                        cad_vec,
                        mask=None,
                        key_padding_mask=key_pad_mask,
                    )  # [B, 272, d]

                # Predictor
                pred_latent = predictor(
                    ctx_latent,
                    key_padding_mask=key_pad_mask,
                )  # [B, 272, d]

                # Loss: smooth-L1 at masked non-padding positions only
                pred_sel = pred_latent[loss_mask]            # [N, d]
                tgt_sel  = tgt_latent[loss_mask].detach()    # [N, d]
                loss     = F.smooth_l1_loss(pred_sel, tgt_sel)

            # ── Optimise ──────────────────────────────────────────────────────
            if is_train:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) +
                        list(predictor.parameters()),
                        cfg.grad_clip,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) +
                        list(predictor.parameters()),
                        cfg.grad_clip,
                    )
                    optimizer.step()

                scheduler.step()   # per-batch step
                ema.update(encoder)

                # Collapse monitoring
                if collapse_monitor is not None:
                    last_rank_frac = collapse_monitor.effective_rank(
                        ctx_latent[~key_pad_mask].detach()
                    )

            # ── Metrics ───────────────────────────────────────────────────────
            with torch.no_grad():
                cos_sim = F.cosine_similarity(
                    pred_sel, tgt_sel, dim=-1
                ).mean().item()

            n_valid      = (~key_pad_mask).float().sum()
            mask_ratio   = loss_mask.float().sum() / n_valid.clamp(min=1)

            total_loss       += loss.item()
            total_cos_sim    += cos_sim
            total_mask_ratio += mask_ratio.item()
            n_batches        += 1

    n = max(n_batches, 1)
    return {
        "loss":       total_loss       / n,
        "cos_sim":    total_cos_sim    / n,
        "mask_ratio": total_mask_ratio / n,
        "rank_frac":  last_rank_frac,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    # ── Reproducibility ───────────────────────────────────────────────────────
    set_seed(args.seed)

    # ── Logging ───────────────────────────────────────────────────────────────
    setup_logger(log_dir=args.log_dir, run_name=args.run_name)
    log = get_logger()
    log.info(f"Run     : {args.run_name}")
    log.info(f"Seed    : {args.seed}")

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = ConfigJEPA()
    if args.epochs     is not None: cfg.jepa_epochs     = args.epochs
    if args.batch_size is not None: cfg.jepa_batch_size = args.batch_size
    if args.lr         is not None: cfg.jepa_lr         = args.lr
    cfg.fp16 = args.fp16

    log.info(
        f"Config  : epochs={cfg.jepa_epochs}  bs={cfg.jepa_batch_size}  "
        f"lr={cfg.jepa_lr}  fp16={cfg.fp16}"
    )

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device  : {device}")
    if device.type == "cuda":
        log.info(f"GPU     : {torch.cuda.get_device_name(0)}")
        log.info(
            f"VRAM    : "
            f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )

    # ── Data ──────────────────────────────────────────────────────────────────
    log.info("Loading datasets...")
    train_loader, val_loader = get_dataloaders(
        cad_seq_dir    = args.cad_seq_dir,
        prompt_path    = args.prompt_path,
        split_filepath = args.split_path,
        subsets        = ["train", "validation"],
        batch_size     = cfg.jepa_batch_size,
        shuffle        = True,
        pin_memory     = device.type == "cuda",
        num_workers    = args.num_workers,
        prefetch_factor= 2,
    )
    log.info(
        f"Batches : train={len(train_loader)}  val={len(val_loader)}"
    )

    # ── Models ────────────────────────────────────────────────────────────────
    encoder   = CADJEPAEncoder(cfg).to(device)
    predictor = JEPAPredictor(cfg).to(device)
    ema       = EMATargetEncoder(encoder, tau=cfg.ema_momentum)

    log.info(f"Encoder   params: {encoder.n_params:,}")
    log.info(f"Predictor params: {predictor.n_params:,}")

    # ── Optimiser + Scheduler ─────────────────────────────────────────────────
    params    = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.jepa_lr,
        weight_decay=cfg.weight_decay,
    )

    total_steps  = cfg.jepa_epochs * len(train_loader)
    warmup_steps = cfg.jepa_warmup_ep * len(train_loader)

    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps = warmup_steps,
        start_lr     = cfg.jepa_lr * 0.1,
        ref_lr       = cfg.jepa_lr,
        T_max        = total_steps,
        final_lr     = cfg.jepa_lr * 0.01,
    )

    scaler           = GradScaler() if cfg.fp16 else None
    collapse_monitor = CollapseMonitor(encoder_dim=cfg.d_model)

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch   = 0
    best_val_loss = float("inf")

    if args.resume and os.path.isfile(args.resume):
        start_epoch, best_val_loss = load_checkpoint(
            args.resume, encoder, predictor, ema,
            optimizer, scheduler, device,
        )
        log.info(
            f"Resumed : {args.resume}  (epoch {start_epoch}, "
            f"best_val={best_val_loss:.4f})"
        )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    log.info(f"Ckpts   : {args.ckpt_dir}")

    # ══════════════════════════════════════════════════════════════════════════
    # Training loop
    # ══════════════════════════════════════════════════════════════════════════
    log.info(f"Starting from epoch {start_epoch}/{cfg.jepa_epochs}")

    for epoch in range(start_epoch, cfg.jepa_epochs):

        # Cosine EMA momentum schedule
        tau = get_ema_tau(epoch, cfg.jepa_epochs, cfg.ema_momentum)
        ema.set_tau(tau)

        # ── Train ─────────────────────────────────────────────────────────────
        train_m = run_epoch(
            loader=train_loader,
            encoder=encoder, predictor=predictor, ema=ema,
            optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, device=device, cfg=cfg,
            is_train=True,
            collapse_monitor=collapse_monitor,
        )

        # ── Validate ──────────────────────────────────────────────────────────
        val_m = run_epoch(
            loader=val_loader,
            encoder=encoder, predictor=predictor, ema=ema,
            optimizer=None, scheduler=None,
            scaler=None, device=device, cfg=cfg,
            is_train=False,
        )

        # ── Log ───────────────────────────────────────────────────────────────
        log.info(
            f"Ep {epoch:03d}/{cfg.jepa_epochs} | "
            f"tr_loss={train_m['loss']:.4f}  "
            f"val_loss={val_m['loss']:.4f}  "
            f"val_cos={val_m['cos_sim']:.4f}  "
            f"mask={train_m['mask_ratio']:.3f}  "
            f"rank={train_m['rank_frac']:.3f}  "
            f"tau={tau:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # ── Save best ─────────────────────────────────────────────────────────
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            save_checkpoint(
                path=os.path.join(args.ckpt_dir, "best.pt"),
                epoch=epoch, encoder=encoder, predictor=predictor, ema=ema,
                optimizer=optimizer, scheduler=scheduler,
                best_val_loss=best_val_loss,
            )
            log.info(f"  ✓ best.pt  val_loss={best_val_loss:.4f}")

        # ── Save periodic ─────────────────────────────────────────────────────
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                path=os.path.join(args.ckpt_dir, f"epoch_{epoch:04d}.pt"),
                epoch=epoch, encoder=encoder, predictor=predictor, ema=ema,
                optimizer=optimizer, scheduler=scheduler,
                best_val_loss=best_val_loss,
            )
            log.info(f"  → epoch_{epoch:04d}.pt")

    # ── Final checkpoint ──────────────────────────────────────────────────────
    save_checkpoint(
        path=os.path.join(args.ckpt_dir, "last.pt"),
        epoch=cfg.jepa_epochs - 1,
        encoder=encoder, predictor=predictor, ema=ema,
        optimizer=optimizer, scheduler=scheduler,
        best_val_loss=best_val_loss,
    )
    log.info(f"Done. best_val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()