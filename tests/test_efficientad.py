"""Unit and checkpoint-reload tests for Authentic EfficientAD-M."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.models import PredictionResult
from src.models.efficientad import (
    AutoEncoder,
    EfficientADDetector,
    EfficientADModel,
    EfficientADTrainConfig,
    PDNMedium,
    ensure_teacher_medium_weights,
    load_pretrained_teacher_medium,
    train_efficientad_category,
)
from src.models.efficientad.weights import DEFAULT_TEACHER_WEIGHTS_DIR, TEACHER_MEDIUM_RELPATH


class _SyntheticPenaltyDataset(Dataset):
    """Fast in-memory synthetic `[0, 1]` penalty dataset for unit testing."""

    def __init__(self, n: int = 8, image_size: tuple[int, int] = (256, 256)) -> None:
        self.n = n
        self.image_size = image_size

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(100 + idx)
        return torch.rand(3, self.image_size[0], self.image_size[1], generator=g)


def _create_mini_mvtec(root: Path) -> Path:
    rng = np.random.default_rng(7)
    for i in range(6):
        arr = rng.integers(100, 140, size=(120, 100, 3), dtype=np.uint8)
        p = root / "bottle" / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)

    for i in range(2):
        arr = rng.integers(100, 140, size=(120, 100, 3), dtype=np.uint8)
        p = root / "bottle" / "test" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)

    for i in range(2):
        arr = rng.integers(100, 140, size=(120, 100, 3), dtype=np.uint8)
        arr[30:70, 25:65, :] = 250
        mask = np.zeros((120, 100), dtype=np.uint8)
        mask[30:70, 25:65] = 255
        p_img = root / "bottle" / "test" / "broken_large" / f"{i:03d}.png"
        p_msk = root / "bottle" / "ground_truth" / "broken_large" / f"{i:03d}_mask.png"
        p_img.parent.mkdir(parents=True, exist_ok=True)
        p_msk.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p_img)
        Image.fromarray(mask, mode="L").save(p_msk)
    return root


def test_pdn_medium_and_autoencoder_exact_shapes() -> None:
    x = torch.rand(2, 3, 256, 256)

    teacher = PDNMedium(out_channels=384, padding=False)
    student = PDNMedium(out_channels=768, padding=False)
    ae = AutoEncoder(out_channels=384, padding=False, img_size=(256, 256))

    assert teacher(x).shape == (2, 384, 56, 56)
    assert student(x).shape == (2, 768, 56, 56)
    assert ae(x).shape == (2, 384, 56, 56)

    # Also verify padding=True spatial alignment
    teacher_pad = PDNMedium(out_channels=384, padding=True)
    ae_pad = AutoEncoder(out_channels=384, padding=True, img_size=(256, 256))
    assert teacher_pad(x).shape == ae_pad(x).shape


def test_official_pretrained_teacher_medium_strict_loading() -> None:
    weights_path = DEFAULT_TEACHER_WEIGHTS_DIR / TEACHER_MEDIUM_RELPATH
    if not weights_path.is_file():
        pytest.skip(f"Pretrained teacher weights not downloaded at {weights_path}")

    model = EfficientADModel(teacher_out_channels=384, padding=False, pad_maps=True)
    loaded = load_pretrained_teacher_medium(model.teacher, weights_path=weights_path)
    assert loaded == weights_path

    # Teacher must stay frozen and in eval mode even after model.train()
    model.train()
    assert not model.teacher.training
    assert all(not p.requires_grad for p in model.teacher.parameters())


def test_single_internal_normalization_and_losses_update_only_student_and_ae() -> None:
    model = EfficientADModel(teacher_out_channels=384, padding=False, pad_maps=True, p_hard=0.999)
    x_zero_one = torch.rand(2, 3, 256, 256)
    x_norm = model.normalize_image(x_zero_one)
    # ImageNet normalization shifts [0, 1] values outside [0, 1]
    assert x_norm.min().item() < 0.0 and x_norm.max().item() > 1.0

    teacher_before = [p.detach().clone() for p in model.teacher.parameters()]
    student_before = [p.detach().clone() for p in model.student.parameters()]
    ae_before = [p.detach().clone() for p in model.ae.parameters()]

    opt = torch.optim.Adam(list(model.student.parameters()) + list(model.ae.parameters()), lr=1e-3)
    losses = model.compute_losses(x_zero_one, x_zero_one, torch.rand_like(x_zero_one))
    losses["loss_total"].backward()
    opt.step()

    # Teacher weights MUST NOT change; Student & AE MUST update
    assert all(torch.equal(a, b) for a, b in zip(teacher_before, model.teacher.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(student_before, model.student.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(ae_before, model.ae.parameters()))

    # Raw valid maps are (56, 56); combined quantile-normalized maps are padded to (64, 64)
    m_st, m_ae = model.compute_raw_maps(x_zero_one)
    assert m_st.shape == (2, 1, 56, 56)
    assert m_ae.shape == (2, 1, 56, 56)
    m_comb, _, _ = model.compute_combined_map(x_zero_one)
    assert m_comb.shape == (2, 1, 64, 64)


def test_end_to_end_train_save_reload_exact_prediction_parity(tmp_path: Path) -> None:
    mini_mvtec = _create_mini_mvtec(tmp_path / "mvtec")
    # Save a deterministic mock teacher state_dict matching exact PDNMedium keys
    mock_teacher_path = tmp_path / "mock_teacher_medium.pth"
    torch.save(PDNMedium(out_channels=384, padding=False).state_dict(), mock_teacher_path)

    cfg = EfficientADTrainConfig(
        image_size=(256, 256),
        batch_size=2,
        eval_batch_size=2,
        train_steps=3,
        val_ratio=0.34,
        seed=42,
        val_log_interval=3,
        use_amp=False,
    )
    ckpt_dir = tmp_path / "ckpt_bottle"
    detector, summary = train_efficientad_category(
        category="bottle",
        cfg=cfg,
        dataset_root=mini_mvtec,
        artifact_dir=ckpt_dir,
        teacher_weights_path=mock_teacher_path,
        penalty_dataset=_SyntheticPenaltyDataset(n=4),
        device="cpu",
        verbose=False,
    )

    assert (ckpt_dir / "checkpoint.pt").is_file()
    assert (ckpt_dir / "config.json").is_file()
    assert detector.config.preprocessing.normalization == "zero_one"
    assert detector.config.thresholds.image_threshold is not None
    assert detector.config.thresholds.pixel_threshold is not None
    assert summary["train_steps"] == 3

    reloaded = EfficientADDetector.load(ckpt_dir, device="cpu")
    assert reloaded.config.to_dict() == detector.config.to_dict()

    sample_path = mini_mvtec / "bottle" / "test" / "broken_large" / "000.png"
    pred_before = detector.predict(sample_path)
    pred_after = reloaded.predict(sample_path)

    assert isinstance(pred_after, PredictionResult)
    assert pred_after.model_name == "efficientad"
    assert pred_after.category == "bottle"
    assert pred_after.anomaly_map.dtype == np.float32
    assert pred_after.anomaly_map.shape == (120, 100)
    assert pred_after.anomaly_map_size == (120, 100)
    assert pred_after.status == pred_before.status
    assert pred_after.anomaly_score == pytest.approx(pred_before.anomaly_score, rel=1e-5, abs=1e-6)
    assert np.allclose(pred_after.anomaly_map, pred_before.anomaly_map, rtol=1e-5, atol=1e-6)
