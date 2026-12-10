"""Official normal-only EfficientAD-M trainer, calibration, and 5-metric evaluator."""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.data import (
    SUPPORTED_IMAGE_EXTENSIONS,
    align_anomaly_map,
    create_dataloaders,
)
from src.models.base import (
    ModelConfig,
    PreprocessingConfig,
    TransformSpec,
    calibrate_threshold_config,
)
from src.models.efficientad.architecture import EfficientADModel
from src.models.efficientad.detector import (
    EFFICIENTAD_MODEL_NAME,
    EFFICIENTAD_SCORING_METHOD,
    EfficientADDetector,
)
from src.models.efficientad.weights import (
    DEFAULT_IMAGENETTE_DIR,
    DEFAULT_TEACHER_WEIGHTS_DIR,
    ensure_imagenette_dataset,
    ensure_teacher_medium_weights,
    load_pretrained_teacher_medium,
)


@dataclass
class EfficientADTrainConfig:
    """Hyperparameters and training settings for Authentic EfficientAD-M."""

    image_size: tuple[int, int] = (256, 256)
    batch_size: int = 1
    eval_batch_size: int = 8
    train_steps: int = 10000
    lr: float = 1e-4
    weight_decay: float = 1e-5
    lr_decay_ratio: float = 0.95
    lr_decay_gamma: float = 0.1
    p_hard: float = 0.999
    q_a: float = 0.9
    q_b: float = 0.995
    target_fpr: float = 0.05
    pixel_target_fpr: float = 0.01
    quantile_method: str = "linear"
    comparison_op: str = ">"
    val_ratio: float = 0.2
    seed: int = 42
    padding: bool = False
    pad_maps: bool = True
    use_amp: bool = True
    num_workers: int = 0
    penalty_num_workers: int = 0
    cache_train_in_memory: bool = True
    val_log_interval: int = 500


class ImagenettePenaltyDataset(Dataset):
    """Auxiliary ImageNet/Imagenette dataset for EfficientAD's Pretraining Penalty Loss.

    Outputs `[0, 1]` RGB tensors (ImageNet normalization is applied ONCE internally
    inside `EfficientADModel`).
    """

    def __init__(
        self,
        imagenette_train_dir: str | Path,
        image_size: tuple[int, int] = (256, 256),
    ) -> None:
        root = Path(imagenette_train_dir)
        self.image_paths = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise FileNotFoundError(
                f"No supported penalty images found under {root}. "
                "Verify imagenette2.tgz was downloaded and extracted."
            )
        h, w = image_size
        self.transform = T.Compose(
            [
                T.Resize([2 * h, 2 * w]),
                T.RandomGrayscale(p=0.3),
                T.CenterCrop([h, w]),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.image_paths[idx]) as raw:
            img = raw.convert("RGB")
        img = self.transform(img)
        return TF.to_tensor(img)


def apply_ae_photometric_augmentation(images: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Apply official EfficientAD non-geometric photometric jitter on `[0, 1]` tensors."""
    choice = rng.randint(0, 2)
    factor = rng.uniform(0.8, 1.2)
    if choice == 0:
        return TF.adjust_brightness(images, factor).clamp(0.0, 1.0)
    if choice == 1:
        return TF.adjust_contrast(images, factor).clamp(0.0, 1.0)
    return TF.adjust_saturation(images, factor).clamp(0.0, 1.0)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def fit_teacher_normalization(
    model: EfficientADModel,
    train_loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel Teacher mean and std strictly on `loaders['train']` (two-pass)."""
    model.eval()
    c = model.teacher_out_channels
    channel_sum = torch.zeros(c, dtype=torch.float64, device=device)
    total_spatial = 0

    for batch in train_loader:
        x = batch["image"].to(device, non_blocking=True)
        x_norm = model.normalize_image(x)
        feat = model.teacher(x_norm).to(dtype=torch.float64)  # (B, C, H, W)
        channel_sum += feat.sum(dim=(0, 2, 3))
        total_spatial += feat.shape[0] * feat.shape[2] * feat.shape[3]

    mean = (channel_sum / max(total_spatial, 1)).view(1, c, 1, 1)

    sq_diff_sum = torch.zeros(c, dtype=torch.float64, device=device)
    for batch in train_loader:
        x = batch["image"].to(device, non_blocking=True)
        x_norm = model.normalize_image(x)
        feat = model.teacher(x_norm).to(dtype=torch.float64)
        sq_diff_sum += ((feat - mean) ** 2).sum(dim=(0, 2, 3))

    std = torch.sqrt(sq_diff_sum / max(total_spatial, 1)).view(1, c, 1, 1)
    mean_f32 = mean.to(dtype=torch.float32)
    std_f32 = std.to(dtype=torch.float32).clamp(min=1e-6)

    model.teacher_mean.copy_(mean_f32)
    model.teacher_std.copy_(std_f32)
    return mean_f32, std_f32


@torch.no_grad()
def fit_quantile_normalization(
    model: EfficientADModel,
    val_loader: DataLoader,
    device: torch.device,
    q_a: float = 0.9,
    q_b: float = 0.995,
) -> dict[str, float]:
    """Fit official Quantile Map Normalization (`q_a=0.9`, `q_b=0.995`) strictly on `val`."""
    model.eval()
    maps_st: list[torch.Tensor] = []
    maps_ae: list[torch.Tensor] = []

    for batch in val_loader:
        x = batch["image"].to(device, non_blocking=True)
        m_st, m_ae = model.compute_raw_maps(x)
        maps_st.append(m_st.detach().cpu().reshape(-1))
        maps_ae.append(m_ae.detach().cpu().reshape(-1))

    all_st = torch.cat(maps_st).to(dtype=torch.float64)
    all_ae = torch.cat(maps_ae).to(dtype=torch.float64)

    q_st_start = float(torch.quantile(all_st, q=q_a).item())
    q_st_end = float(torch.quantile(all_st, q=q_b).item())
    q_ae_start = float(torch.quantile(all_ae, q=q_a).item())
    q_ae_end = float(torch.quantile(all_ae, q=q_b).item())

    model.q_st_start.fill_(q_st_start)
    model.q_st_end.fill_(q_st_end)
    model.q_ae_start.fill_(q_ae_start)
    model.q_ae_end.fill_(q_ae_end)

    return {
        "q_st_start": q_st_start,
        "q_st_end": q_st_end,
        "q_ae_start": q_ae_start,
        "q_ae_end": q_ae_end,
    }


@torch.no_grad()
def calibrate_thresholds_on_val(
    model: EfficientADModel,
    val_loader: DataLoader,
    category: str,
    cfg: EfficientADTrainConfig,
    device: torch.device,
) -> Any:
    """Calibrate per-(efficientad, category) image & pixel thresholds strictly on `val`."""
    model.eval()
    val_image_scores: list[float] = []
    val_aligned_maps: list[np.ndarray] = []

    for batch in val_loader:
        x = batch["image"].to(device, non_blocking=True)
        combined, _, _ = model.compute_combined_map(x)
        aligned = align_anomaly_map(
            combined.squeeze(1),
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
            val_image_scores.append(float(np.max(amap)))
            val_aligned_maps.append(amap)

    return calibrate_threshold_config(
        model_name=EFFICIENTAD_MODEL_NAME,
        category=category,
        normal_val_image_scores=val_image_scores,
        normal_val_aligned_maps=val_aligned_maps,
        target_fpr=cfg.target_fpr,
        pixel_target_fpr=cfg.pixel_target_fpr,
        quantile_method=cfg.quantile_method,
        comparison_op=cfg.comparison_op,  # type: ignore[arg-type]
        pixel_alignment_resolution="original_size",
    )


def train_efficientad_category(
    category: str,
    cfg: EfficientADTrainConfig | None = None,
    dataset_root: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    teacher_weights_path: str | Path | None = None,
    imagenette_train_dir: str | Path | None = None,
    penalty_dataset: Dataset | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> tuple[EfficientADDetector, dict[str, Any]]:
    """Train, calibrate, and persist Authentic EfficientAD-M for one MVTec AD category.

    Strictly enforces:
    - `normalization="zero_one"` in `create_dataloaders` (single internal ImageNet norm).
    - Teacher channel stats fitted strictly on `loaders["train"]`.
    - Official `Adam + StepLR` schedule with `p_hard=0.999` + Pretraining Penalty Loss.
    - Final scheduled checkpoint retained; validation loss logged for stability monitoring.
    - Quantile map normalization (`q_a=0.9`, `q_b=0.995`) & thresholds fitted strictly on `val`.
    """
    cfg = cfg or EfficientADTrainConfig()
    if cfg.val_ratio <= 0.0:
        raise ValueError(
            "EfficientAD-M requires a normal-only validation split (val_ratio > 0.0) for "
            "quantile map normalization and threshold calibration. Never use test data."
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
        normalization="zero_one",  # Single ImageNet normalization happens internally inside model
        include_original_mask=False,  # Train/val masks are all zeros; test evaluation loads original_mask
        num_workers=cfg.num_workers,
        pin_memory=(target_device.type == "cuda"),
        shuffle_train=True,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    assert train_loader is not None and val_loader is not None

    # Build model and load official frozen PDN-Medium Teacher weights (strict=True)
    model = EfficientADModel(
        teacher_out_channels=384,
        padding=cfg.padding,
        pad_maps=cfg.pad_maps,
        img_size=cfg.image_size,
        p_hard=cfg.p_hard,
    )
    resolved_teacher_path = load_pretrained_teacher_medium(
        model.teacher,
        weights_path=teacher_weights_path or ensure_teacher_medium_weights(DEFAULT_TEACHER_WEIGHTS_DIR),
        map_location="cpu",
    )
    model = model.to(target_device)

    # Penalty dataset (official Imagenette2)
    if penalty_dataset is None:
        img_dir = (
            Path(imagenette_train_dir)
            if imagenette_train_dir is not None
            else ensure_imagenette_dataset(DEFAULT_IMAGENETTE_DIR)
        )
        penalty_dataset = ImagenettePenaltyDataset(img_dir, image_size=cfg.image_size)

    pen_gen = torch.Generator()
    pen_gen.manual_seed(cfg.seed + 1000)
    penalty_loader = DataLoader(
        penalty_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        generator=pen_gen,
        num_workers=cfg.penalty_num_workers,
        pin_memory=(target_device.type == "cuda"),
        persistent_workers=(cfg.penalty_num_workers > 0),
    )

    if target_device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Step 1: Fit Teacher channel stats strictly on train/good
    fit_teacher_normalization(model, train_loader, target_device)

    # Optionally cache already-preprocessed train/good tensors in host RAM (~150 MB)
    # to eliminate repeated 1024x1024 PNG disk decoding across thousands of steps.
    cached_train_images: torch.Tensor | None = None
    if cfg.cache_train_in_memory:
        train_chunks = [b["image"] for b in train_loader]
        cached_train_images = torch.cat(train_chunks, dim=0)  # (N_train, 3, H, W)

    # Step 2: Train Student (PDN-M) + AutoEncoder with Adam + StepLR
    optimizer = torch.optim.Adam(
        itertools.chain(model.student.parameters(), model.ae.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    lr_step_size = max(1, int(round(cfg.lr_decay_ratio * cfg.train_steps)))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_step_size, gamma=cfg.lr_decay_gamma
    )
    use_amp = bool(cfg.use_amp and target_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_iter = itertools.cycle(train_loader) if cached_train_images is None else None
    penalty_iter = itertools.cycle(penalty_loader)
    aug_rng = random.Random(cfg.seed)
    idx_rng = random.Random(cfg.seed + 7)

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    train_start = time.perf_counter()
    history: list[dict[str, float]] = []
    running_losses: list[float] = []

    model.train()
    for step in range(1, cfg.train_steps + 1):
        if cached_train_images is not None:
            n_tr = cached_train_images.shape[0]
            batch_indices = [idx_rng.randrange(n_tr) for _ in range(cfg.batch_size)]
            x_clean = cached_train_images[batch_indices].to(target_device, non_blocking=True)
        else:
            assert train_iter is not None
            batch = next(train_iter)
            x_clean = batch["image"].to(target_device, non_blocking=True)
        x_aug = apply_ae_photometric_augmentation(x_clean, aug_rng)

        x_pen = next(penalty_iter).to(target_device, non_blocking=True)
        if x_pen.shape[0] != x_clean.shape[0]:
            x_pen = x_pen[: x_clean.shape[0]]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            losses = model.compute_losses(x_clean, x_aug, x_pen)
            loss_total = losses["loss_total"]

        scaler.scale(loss_total).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_losses.append(float(loss_total.detach().item()))

        if step == 1 or step % cfg.val_log_interval == 0 or step == cfg.train_steps:
            model.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for vbatch in val_loader:
                    vx = vbatch["image"].to(target_device, non_blocking=True)
                    vout = model.compute_validation_loss(vx)
                    val_losses.append(float(vout["loss_val"].item()))
            model.train()

            mean_tr = float(np.mean(running_losses[-min(len(running_losses), cfg.val_log_interval) :]))
            mean_va = float(np.mean(val_losses))
            rec = {
                "step": float(step),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": mean_tr,
                "val_loss": mean_va,
                "loss_hard": float(losses["loss_hard"].detach().item()),
                "loss_penalty": float(losses["loss_penalty"].detach().item()),
                "loss_ae": float(losses["loss_ae"].detach().item()),
                "loss_stae": float(losses["loss_stae"].detach().item()),
            }
            history.append(rec)
            if verbose:
                elapsed = time.perf_counter() - train_start
                print(
                    f"[{category}] step {step:5d}/{cfg.train_steps} | "
                    f"train_loss={mean_tr:.4f} | val_loss={mean_va:.4f} | "
                    f"hard={rec['loss_hard']:.4f} pen={rec['loss_penalty']:.4f} "
                    f"ae={rec['loss_ae']:.4f} stae={rec['loss_stae']:.4f} | "
                    f"lr={rec['lr']:.1e} | {elapsed:.1f}s",
                    flush=True,
                )

    train_duration_s = time.perf_counter() - train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
        if target_device.type == "cuda"
        else 0.0
    )

    # Step 3: Fit Quantile Map Normalization (q_a=0.9, q_b=0.995) strictly on val
    quantiles = fit_quantile_normalization(
        model=model,
        val_loader=val_loader,
        device=target_device,
        q_a=cfg.q_a,
        q_b=cfg.q_b,
    )

    # Step 4: Calibrate per-(efficientad, category) image & pixel thresholds strictly on val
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
            ),
            TransformSpec(
                transform_name="internal_imagenet_normalization",
                parameters={
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                    "applied_inside_model": True,
                },
            ),
        ],
        model_specific_preprocessing={
            "model_variant": "efficientad_m",
            "teacher_out_channels": 384,
            "padding": cfg.padding,
            "pad_maps": cfg.pad_maps,
            "internal_imagenet_normalization": True,
            "quantile_map_normalization": {"q_a": cfg.q_a, "q_b": cfg.q_b, **quantiles},
        },
    )

    model_config = ModelConfig(
        model_name=EFFICIENTAD_MODEL_NAME,
        category=category,
        scoring_method=EFFICIENTAD_SCORING_METHOD,
        preprocessing=preprocessing,
        thresholds=thresholds,
        hyperparameters={
            **asdict(cfg),
            "image_size": list(cfg.image_size),
            "checkpoint_policy": "final_scheduled_step",
            "teacher_weights_file": resolved_teacher_path.name,
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "train_duration_s": round(train_duration_s, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
        },
    )

    detector = EfficientADDetector(model=model, config=model_config, device=target_device)

    if artifact_dir is not None:
        detector.save(artifact_dir)

    summary = {
        "category": category,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "train_steps": cfg.train_steps,
        "batch_size": cfg.batch_size,
        "use_amp": use_amp,
        "train_duration_s": round(train_duration_s, 2),
        "steps_per_sec": round(cfg.train_steps / max(train_duration_s, 1e-6), 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "quantiles": quantiles,
        "image_threshold": thresholds.image_threshold,
        "pixel_threshold": thresholds.pixel_threshold,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "history": history,
    }
    return detector, summary


@torch.inference_mode()
def evaluate_efficientad_category(
    detector: EfficientADDetector,
    category: str,
    dataset_root: str | Path | None = None,
    eval_batch_size: int = 8,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Evaluate a frozen/reloaded `EfficientADDetector` on the official MVTec AD test split.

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
        _ = detector.model.compute_combined_map(sample_x)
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

            gt_mask = orig_masks[i].squeeze(0).numpy() if isinstance(orig_masks, torch.Tensor) else orig_masks[i].squeeze(0).numpy()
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
