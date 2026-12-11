"""Normal-only Convolutional Autoencoder trainer, validation calibrator, and evaluator."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data import align_anomaly_map, create_dataloaders
from src.models.autoencoder.architecture import ConvAutoencoder, compute_image_anomaly_score
from src.models.autoencoder.detector import (
    AUTOENCODER_MODEL_NAME,
    AUTOENCODER_SCORING_METHOD,
    AutoencoderDetector,
)
from src.models.base import (
    ModelConfig,
    PreprocessingConfig,
    ThresholdConfig,
    TransformSpec,
    calibrate_threshold_config,
)


@dataclass
class AutoencoderTrainConfig:
    """Documented hyperparameters and protocol settings for ConvAutoencoder."""

    image_size: tuple[int, int] = (256, 256)
    base_channels: int = 32
    latent_channels: int = 64
    dropout: float = 0.1
    batch_size: int = 16
    eval_batch_size: int = 16
    epochs: int = 150
    patience: int = 30
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    l1_weight: float = 0.5
    ssim_weight: float = 0.5
    ssim_window_size: int = 11
    ssim_sigma: float = 1.5
    smooth_kernel_size: int = 15
    smooth_sigma: float = 3.0
    topk_ratio: float = 0.005
    apply_smoothing: bool = True
    target_fpr: float = 0.05
    pixel_target_fpr: float = 0.01
    quantile_method: str = "linear"
    comparison_op: str = ">"
    val_ratio: float = 0.2
    seed: int = 42
    use_amp: bool = False
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    cache_train_in_memory: bool = True
    log_interval: int = 15


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def calibrate_thresholds_on_val(
    model: ConvAutoencoder,
    val_loader: DataLoader,
    category: str,
    cfg: AutoencoderTrainConfig,
    device: torch.device,
) -> ThresholdConfig:
    """Calibrate per-(autoencoder, category) image & pixel thresholds strictly on `val`."""
    model.eval()
    val_image_scores: list[float] = []
    val_aligned_maps: list[np.ndarray] = []

    for batch in val_loader:
        x = batch["image"].to(device, non_blocking=True)
        amaps, _ = model.compute_anomaly_map(
            x,
            l1_weight=cfg.l1_weight,
            ssim_weight=cfg.ssim_weight,
            apply_smoothing=cfg.apply_smoothing,
        )
        aligned = align_anomaly_map(
            amaps.squeeze(1),
            target_size=batch["original_size"],
            return_tensor=False,
        )
        if isinstance(aligned, np.ndarray):
            if aligned.ndim == 2:
                aligned_list = [aligned]
            else:
                aligned_list = [aligned[i] for i in range(aligned.shape[0])]
        else:
            aligned_list = list(aligned)

        for amap in aligned_list:
            val_image_scores.append(
                compute_image_anomaly_score(amap, topk_ratio=cfg.topk_ratio)
            )
            val_aligned_maps.append(amap)

    return calibrate_threshold_config(
        model_name=AUTOENCODER_MODEL_NAME,
        category=category,
        normal_val_image_scores=val_image_scores,
        normal_val_aligned_maps=val_aligned_maps,
        target_fpr=cfg.target_fpr,
        pixel_target_fpr=cfg.pixel_target_fpr,
        quantile_method=cfg.quantile_method,
        comparison_op=cfg.comparison_op,  # type: ignore[arg-type]
        pixel_alignment_resolution="original_size",
    )


def train_autoencoder_category(
    category: str,
    cfg: AutoencoderTrainConfig | None = None,
    dataset_root: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> tuple[AutoencoderDetector, dict[str, Any]]:
    """Train, validate, select best checkpoint, calibrate, and persist ConvAutoencoder.

    Strictly enforces:
    - Training exclusively on normal `train/good` images via shared `create_dataloaders`.
    - `normalization="zero_one"` matching `Sigmoid` output range `[0, 1]`.
    - Epoch-by-epoch monitoring of train & validation reconstruction loss (`L1 + (1 - SSIM)`
      plus diagnostic `MSE`), restoring the best validation checkpoint before calibration.
    - Per-`(autoencoder, category)` threshold calibration strictly on `loaders["val"]`
      (zero test-set leakage).
    """
    cfg = cfg or AutoencoderTrainConfig()
    if cfg.val_ratio <= 0.0:
        raise ValueError(
            "Autoencoder training requires a normal-only validation split (val_ratio > 0.0) "
            "for best-checkpoint selection and threshold calibration. Never use test data."
        )

    _seed_everything(cfg.seed)
    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    loaders = create_dataloaders(
        category=category,
        root=dataset_root,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        image_size=cfg.image_size,
        center_crop=None,
        normalization="zero_one",
        include_original_mask=False,
        num_workers=cfg.num_workers,
        pin_memory=(target_device.type == "cuda"),
        shuffle_train=True,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    assert train_loader is not None and val_loader is not None

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)

    # Optionally cache preprocessed [0, 1] train/val tensors in RAM to avoid repeated PNG decoding
    train_epoch_loader: DataLoader
    val_tensors: list[torch.Tensor] | None = None
    if cfg.cache_train_in_memory:
        cached_train = torch.cat([b["image"] for b in train_loader], dim=0)
        train_gen = torch.Generator().manual_seed(cfg.seed)
        train_epoch_loader = DataLoader(
            TensorDataset(cached_train),
            batch_size=cfg.batch_size,
            shuffle=True,
            generator=train_gen,
            pin_memory=(target_device.type == "cuda"),
        )
        val_tensors = [b["image"] for b in val_loader]
    else:
        train_epoch_loader = train_loader

    model = ConvAutoencoder(
        in_channels=3,
        base_channels=cfg.base_channels,
        latent_channels=cfg.latent_channels,
        dropout=cfg.dropout,
        ssim_window_size=cfg.ssim_window_size,
        ssim_sigma=cfg.ssim_sigma,
        smooth_kernel_size=cfg.smooth_kernel_size,
        smooth_sigma=cfg.smooth_sigma,
    ).to(target_device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(cfg.epochs, 1),
        eta_min=cfg.min_lr,
    )

    use_amp = bool(cfg.use_amp and target_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if target_device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(target_device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    history: list[dict[str, float]] = []
    train_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_total = tr_l1 = tr_mse = tr_ssim = 0.0
        tr_count = 0

        for batch in train_epoch_loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch["image"]
            x = x.to(target_device, non_blocking=True)
            bs = int(x.shape[0])

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                x_hat = model(x)
                losses = model.compute_losses(
                    x,
                    x_hat,
                    l1_weight=cfg.l1_weight,
                    ssim_weight=cfg.ssim_weight,
                )
                loss = losses["loss_total"]

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            if cfg.grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            tr_total += float(losses["loss_total"].detach().item()) * bs
            tr_l1 += float(losses["loss_l1"].detach().item()) * bs
            tr_mse += float(losses["loss_mse"].detach().item()) * bs
            tr_ssim += float(losses["loss_ssim"].detach().item()) * bs
            tr_count += bs

        scheduler.step()

        # Validation pass strictly on normal val split
        model.eval()
        va_total = va_l1 = va_mse = va_ssim = 0.0
        va_count = 0
        with torch.no_grad():
            if val_tensors is not None:
                for vx_cpu in val_tensors:
                    vx = vx_cpu.to(target_device, non_blocking=True)
                    vbs = int(vx.shape[0])
                    vx_hat = model(vx)
                    vlosses = model.compute_losses(
                        vx,
                        vx_hat,
                        l1_weight=cfg.l1_weight,
                        ssim_weight=cfg.ssim_weight,
                    )
                    va_total += float(vlosses["loss_total"].item()) * vbs
                    va_l1 += float(vlosses["loss_l1"].item()) * vbs
                    va_mse += float(vlosses["loss_mse"].item()) * vbs
                    va_ssim += float(vlosses["loss_ssim"].item()) * vbs
                    va_count += vbs
            else:
                for vbatch in val_loader:
                    vx = vbatch["image"].to(target_device, non_blocking=True)
                    vbs = int(vx.shape[0])
                    vx_hat = model(vx)
                    vlosses = model.compute_losses(
                        vx,
                        vx_hat,
                        l1_weight=cfg.l1_weight,
                        ssim_weight=cfg.ssim_weight,
                    )
                    va_total += float(vlosses["loss_total"].item()) * vbs
                    va_l1 += float(vlosses["loss_l1"].item()) * vbs
                    va_mse += float(vlosses["loss_mse"].item()) * vbs
                    va_ssim += float(vlosses["loss_ssim"].item()) * vbs
                    va_count += vbs

        mean_tr_total = tr_total / max(tr_count, 1)
        mean_tr_l1 = tr_l1 / max(tr_count, 1)
        mean_tr_mse = tr_mse / max(tr_count, 1)
        mean_tr_ssim = tr_ssim / max(tr_count, 1)

        mean_va_total = va_total / max(va_count, 1)
        mean_va_l1 = va_l1 / max(va_count, 1)
        mean_va_mse = va_mse / max(va_count, 1)
        mean_va_ssim = va_ssim / max(va_count, 1)

        rec = {
            "epoch": float(epoch),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": mean_tr_total,
            "val_loss": mean_va_total,
            "train_l1": mean_tr_l1,
            "train_mse": mean_tr_mse,
            "train_ssim_loss": mean_tr_ssim,
            "val_l1": mean_va_l1,
            "val_mse": mean_va_mse,
            "val_ssim_loss": mean_va_ssim,
        }
        history.append(rec)

        if mean_va_total < best_val_loss - 1e-6:
            best_val_loss = mean_va_total
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (
            epoch == 1
            or epoch % max(cfg.log_interval, 1) == 0
            or epoch == cfg.epochs
            or epochs_no_improve >= cfg.patience
        ):
            elapsed = time.perf_counter() - train_start
            print(
                f"[{category}] epoch {epoch:3d}/{cfg.epochs} | "
                f"train_loss={mean_tr_total:.4f} (l1={mean_tr_l1:.4f}, ssim={mean_tr_ssim:.4f}) | "
                f"val_loss={mean_va_total:.4f} (best={best_val_loss:.4f} @ ep{best_epoch}) | "
                f"lr={rec['lr']:.1e} | {elapsed:.1f}s",
                flush=True,
            )

        if cfg.patience > 0 and epochs_no_improve >= cfg.patience:
            if verbose:
                print(
                    f"[{category}] Early stopping at epoch {epoch} "
                    f"(best val_loss={best_val_loss:.4f} at epoch {best_epoch}).",
                    flush=True,
                )
            break

    train_duration_s = time.perf_counter() - train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
        if target_device.type == "cuda"
        else 0.0
    )

    # Restore best validation checkpoint strictly before threshold calibration
    if best_state_dict is not None:
        model.load_state_dict(copy.deepcopy(best_state_dict), strict=True)
    model.eval()

    thresholds = calibrate_thresholds_on_val(
        model=model,
        val_loader=val_loader,
        category=category,
        cfg=cfg,
        device=target_device,
    )

    preprocessing = PreprocessingConfig(
        image_size=cfg.image_size,
        center_crop=None,
        normalization="zero_one",
        image_transform_config=[
            TransformSpec(
                transform_name="resize_to_zero_one",
                parameters={"image_size": list(cfg.image_size), "range": [0.0, 1.0]},
            )
        ],
        model_specific_preprocessing={
            "model_variant": "conv_autoencoder",
            "base_channels": cfg.base_channels,
            "latent_channels": cfg.latent_channels,
            "l1_weight": cfg.l1_weight,
            "ssim_weight": cfg.ssim_weight,
            "ssim_window_size": cfg.ssim_window_size,
            "ssim_sigma": cfg.ssim_sigma,
            "smooth_kernel_size": cfg.smooth_kernel_size,
            "smooth_sigma": cfg.smooth_sigma,
            "topk_ratio": cfg.topk_ratio,
            "apply_smoothing": cfg.apply_smoothing,
        },
    )

    model_config = ModelConfig(
        model_name=AUTOENCODER_MODEL_NAME,
        category=category,
        scoring_method=AUTOENCODER_SCORING_METHOD,
        preprocessing=preprocessing,
        thresholds=thresholds,
        hyperparameters={
            **asdict(cfg),
            "image_size": list(cfg.image_size),
            "checkpoint_policy": "best_val_reconstruction_loss",
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "best_val_loss": round(best_val_loss, 6),
            "num_parameters": model.num_parameters,
            "train_samples": n_train,
            "val_samples": n_val,
            "train_duration_s": round(train_duration_s, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
        },
    )

    detector = AutoencoderDetector(
        model=model,
        config=model_config,
        l1_weight=cfg.l1_weight,
        ssim_weight=cfg.ssim_weight,
        topk_ratio=cfg.topk_ratio,
        apply_smoothing=cfg.apply_smoothing,
        device=target_device,
    )

    if artifact_dir is not None:
        detector.save(artifact_dir)

    summary = {
        "category": category,
        "train_samples": n_train,
        "val_samples": n_val,
        "epochs_configured": cfg.epochs,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "final_train_loss": round(history[-1]["train_loss"], 6) if history else None,
        "final_val_loss": round(history[-1]["val_loss"], 6) if history else None,
        "batch_size": cfg.batch_size,
        "use_amp": use_amp,
        "num_parameters": model.num_parameters,
        "train_duration_s": round(train_duration_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "image_threshold": thresholds.image_threshold,
        "pixel_threshold": thresholds.pixel_threshold,
        "history": history,
    }
    return detector, summary


@torch.inference_mode()
def evaluate_autoencoder_category(
    detector: AutoencoderDetector,
    category: str,
    dataset_root: str | Path | None = None,
    eval_batch_size: int = 16,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Evaluate a frozen/reloaded `AutoencoderDetector` on the official MVTec AD test split.

    Computes all 5 required metrics strictly on `loaders["test"]`:
    1. Image AUROC (continuous `anomaly_score`)
    2. Pixel AUROC (continuous `anomaly_map` aligned to `original_size` vs `original_mask`)
    3. Image F1 (+ Precision, Recall using fixed `image_threshold` & `comparison_op`)
    4. Pixel F1 (+ Precision, Recall using fixed `pixel_threshold` & `comparison_op`)
    5. Inference Time (ms/image, batch_size=1, warmed up, GPU-synchronized)
    """
    geom = detector.config.preprocessing.to_geometric_config()
    loaders = create_dataloaders(
        category=category,
        root=dataset_root,
        batch_size=eval_batch_size,
        eval_batch_size=eval_batch_size,
        val_ratio=0.2,
        seed=42,
        geometric=geom,
        normalization=detector.config.preprocessing.normalization,
        include_original_mask=True,
        num_workers=0,
    )
    test_loader = loaders["test"]
    assert test_loader is not None

    image_labels: list[int] = []
    image_scores: list[float] = []
    image_preds: list[int] = []

    pixel_targets: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []

    # Warm up single-image GPU path for fair millisecond latency measurement
    sample_x = next(iter(test_loader))["image"][:1].to(detector.device)
    for _ in range(warmup_runs):
        _ = detector.model.compute_anomaly_map(
            sample_x,
            l1_weight=detector.l1_weight,
            ssim_weight=detector.ssim_weight,
            apply_smoothing=detector.apply_smoothing,
        )
    if detector.device.type == "cuda":
        torch.cuda.synchronize(detector.device)

    latencies_ms: list[float] = []

    for batch in test_loader:
        imgs = batch["image"]
        labels = batch["label"].tolist()
        orig_sizes = batch["original_size"]
        orig_masks = batch["original_mask"]

        b = imgs.shape[0]
        for i in range(b):
            target_hw = (int(orig_sizes[i, 0].item()), int(orig_sizes[i, 1].item()))
            pred = detector.predict(imgs[i], original_size=target_hw)
            latencies_ms.append(pred.inference_time_ms)

            image_labels.append(int(labels[i]))
            image_scores.append(pred.anomaly_score)
            image_preds.append(1 if pred.status == "Anomaly" else 0)

            gt_mask = orig_masks[i].squeeze(0).numpy()
            pixel_targets.append((gt_mask > 0.5).astype(np.uint8).ravel())
            pixel_scores.append(pred.anomaly_map.astype(np.float32).ravel())

    y_img = np.asarray(image_labels, dtype=np.int32)
    s_img = np.asarray(image_scores, dtype=np.float64)
    p_img = np.asarray(image_preds, dtype=np.int32)

    image_auroc = float(roc_auc_score(y_img, s_img))
    img_prec, img_rec, img_f1, _ = precision_recall_fscore_support(
        y_img, p_img, average="binary", zero_division=0
    )

    y_pix = np.concatenate(pixel_targets)
    s_pix = np.concatenate(pixel_scores)
    pixel_auroc = float(roc_auc_score(y_pix, s_pix))

    pix_prec = pix_rec = pix_f1 = None
    if detector.config.thresholds.pixel_threshold is not None:
        if detector.config.thresholds.comparison_op == ">":
            p_pix = (s_pix > detector.config.thresholds.pixel_threshold).astype(np.uint8)
        else:
            p_pix = (s_pix >= detector.config.thresholds.pixel_threshold).astype(np.uint8)
        pp, pr, pf, _ = precision_recall_fscore_support(
            y_pix, p_pix, average="binary", zero_division=0
        )
        pix_prec, pix_rec, pix_f1 = float(pp), float(pr), float(pf)

    return {
        "category": category,
        "test_samples": int(len(y_img)),
        "test_normal": int((y_img == 0).sum()),
        "test_anomalous": int((y_img == 1).sum()),
        "image_auroc": round(image_auroc, 6),
        "pixel_auroc": round(pixel_auroc, 6),
        "image_precision": round(float(img_prec), 6),
        "image_recall": round(float(img_rec), 6),
        "image_f1": round(float(img_f1), 6),
        "pixel_precision": round(pix_prec, 6) if pix_prec is not None else None,
        "pixel_recall": round(pix_rec, 6) if pix_rec is not None else None,
        "pixel_f1": round(pix_f1, 6) if pix_f1 is not None else None,
        "inference_time_ms": round(float(np.mean(latencies_ms)), 3),
        "inference_time_std_ms": round(float(np.std(latencies_ms)), 3),
        "device": str(detector.device),
        "batch_size_eval": 1,
    }
