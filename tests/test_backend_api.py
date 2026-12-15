"""Automated integration tests for the FastAPI anomaly detection backend.

Covers:
1. Health, models, categories, Task 5 evaluation summary/assets, and static charts.
2. Live EfficientAD-M inference & ground-truth verification on real MVTec `bottle` images
   (automatically skipped only if local `artifacts/efficientad/bottle` or `mvtec_anomaly_detection`
   is absent).
3. Synthetic end-to-end integration tests across ALL 4 model classes (`autoencoder`, `padim`,
   `patchcore`, `efficientad`): single prediction, exact non-square `original_size` alignment,
   multi-model comparison (`/api/predict/compare`), and batch QA (`/api/predict/batch`).
4. Complete HTTP error handling (`400` invalid/empty/corrupted upload, `404` missing/traversal
   sample, `422` unsupported model/category/colormap/alpha, `503` missing artifacts).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import REPO_ROOT, BackendSettings
from backend.main import create_app
from src.models.autoencoder.architecture import ConvAutoencoder
from src.models.autoencoder.detector import (
    AUTOENCODER_MODEL_NAME,
    AUTOENCODER_SCORING_METHOD,
    AutoencoderDetector,
)
from src.models.base import ModelConfig, PreprocessingConfig, ThresholdConfig
from src.models.efficientad.architecture import EfficientADModel
from src.models.efficientad.detector import (
    EFFICIENTAD_MODEL_NAME,
    EFFICIENTAD_SCORING_METHOD,
    EfficientADDetector,
)
from src.models.padim.detector import PADIM_MODEL_NAME, PADIM_SCORING_METHOD, PaDiMDetector
from src.models.padim.model import PaDiMModel
from src.models.patchcore.config import PatchCoreConfig
from src.models.patchcore.coreset import CoresetConfig
from src.models.patchcore.detector import PatchCoreDetector
from src.models.patchcore.feature_extractor import PatchCoreFeatureExtractor, PatchFeatureConfig
from src.models.patchcore.memory_bank import MemoryBankMetadata, PatchCoreMemoryBank
from src.models.patchcore.nearest_neighbor import NearestNeighborConfig


def _decode_data_uri(data_uri: str) -> Image.Image:
    assert data_uri.startswith("data:image/png;base64,"), "Expected PNG data URI"
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def _make_png_bytes(width: int = 120, height: int = 80, seed: int = 7, defect: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(90, 140, size=(height, width, 3), dtype=np.uint8)
    if defect:
        arr[20:55, 35:85, :] = 250
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_all_four_synthetic_artifacts(artifacts_root: Path, category: str = "bottle") -> None:
    """Save fast, offline, schema-valid artifacts for all 4 model classes."""
    torch.manual_seed(42)

    # 1. Autoencoder
    ae_model = ConvAutoencoder(
        in_channels=3,
        base_channels=8,
        latent_channels=16,
        dropout=0.0,
        ssim_window_size=5,
        ssim_sigma=1.0,
        smooth_kernel_size=5,
        smooth_sigma=1.0,
    )
    ae_cfg = ModelConfig(
        model_name=AUTOENCODER_MODEL_NAME,
        category=category,
        scoring_method=AUTOENCODER_SCORING_METHOD,
        preprocessing=PreprocessingConfig(image_size=(64, 64), normalization="zero_one"),
        thresholds=ThresholdConfig(
            model_name=AUTOENCODER_MODEL_NAME,
            category=category,
            image_threshold=0.25,
            pixel_threshold=0.15,
            num_val_samples=4,
        ),
    )
    AutoencoderDetector(model=ae_model, config=ae_cfg, device="cpu").save(
        artifacts_root / "autoencoder" / category
    )

    # 2. PaDiM (tiny resnet18, pretrained=False, reduced_dim=16)
    padim_model = PaDiMModel(
        backbone="resnet18",
        layers=("layer1", "layer2", "layer3"),
        reduced_dim=16,
        eps=0.05,
        gaussian_sigma=2.0,
        seed=42,
        pretrained=False,
    )
    padim_model.fit_from_batches([torch.randn(3, 3, 64, 64) * 0.1], device="cpu")
    padim_cfg = ModelConfig(
        model_name=PADIM_MODEL_NAME,
        category=category,
        scoring_method=PADIM_SCORING_METHOD,
        preprocessing=PreprocessingConfig(image_size=(64, 64), normalization="imagenet"),
        thresholds=ThresholdConfig(
            model_name=PADIM_MODEL_NAME,
            category=category,
            image_threshold=10.0,
            pixel_threshold=5.0,
            num_val_samples=4,
        ),
    )
    PaDiMDetector(model=padim_model, config=padim_cfg, device="cpu").save(
        artifacts_root / "padim" / category
    )

    # 3. PatchCore (offline weights_name=None, small dims)
    pc_cfg = PatchCoreConfig(
        image_size=(64, 64),
        center_crop=(64, 64),
        feature_config=PatchFeatureConfig(
            backbone_name="wide_resnet50_2",
            weights_name=None,
            layers=("layer2", "layer3"),
            pretrain_embed_dim=32,
            target_embed_dim=32,
        ),
        coreset_config=CoresetConfig(coreset_ratio=0.5),
        nn_config=NearestNeighborConfig(backend="torch"),
    )
    extractor = PatchCoreFeatureExtractor(config=pc_cfg.feature_config)
    with torch.no_grad():
        patch_out = extractor(torch.randn(2, 3, 64, 64))
    flat_emb = patch_out.flattened_embeddings()
    embeddings = flat_emb[:16].detach().cpu().to(torch.float32)
    metadata = MemoryBankMetadata(
        category=category,
        original_num_patches=int(flat_emb.shape[0]),
        selected_num_patches=int(embeddings.shape[0]),
        coreset_ratio=0.5,
        actual_coreset_ratio=float(embeddings.shape[0]) / float(max(1, flat_emb.shape[0])),
        feature_dim=int(embeddings.shape[1]),
        selection_method="greedy_kcenter",
        random_seed=42,
        projection_dim=None,
        selection_duration_s=0.01,
        memory_bytes=int(embeddings.numel() * embeddings.element_size()),
        memory_mb=0.01,
        original_memory_mb=0.02,
        peak_gpu_memory_mb=0.0,
        num_train_images=2,
        spatial_shape=patch_out.spatial_shape,
    )
    mb = PatchCoreMemoryBank(category=category, embeddings=embeddings, metadata=metadata)
    pc_thr = ThresholdConfig(
        model_name="patchcore",
        category=category,
        image_threshold=1.5,
        pixel_threshold=0.8,
        num_val_samples=4,
    )
    PatchCoreDetector.from_config(
        category=category,
        memory_bank=mb,
        feature_extractor=extractor,
        patchcore_config=pc_cfg,
        thresholds=pc_thr,
        device="cpu",
    ).save(artifacts_root / "patchcore" / category)

    # 4. EfficientAD (tiny 16-channel model; AutoEncoder requires 256x256 spatial size)
    ead_model = EfficientADModel(
        teacher_out_channels=16,
        padding=False,
        pad_maps=True,
        img_size=(256, 256),
        p_hard=0.999,
    )
    ead_model.teacher_mean.zero_()
    ead_model.teacher_std.fill_(1.0)
    ead_model.q_st_start.fill_(0.05)
    ead_model.q_st_end.fill_(0.5)
    ead_model.q_ae_start.fill_(0.05)
    ead_model.q_ae_end.fill_(0.5)
    ead_cfg = ModelConfig(
        model_name=EFFICIENTAD_MODEL_NAME,
        category=category,
        scoring_method=EFFICIENTAD_SCORING_METHOD,
        preprocessing=PreprocessingConfig(image_size=(256, 256), normalization="zero_one"),
        thresholds=ThresholdConfig(
            model_name=EFFICIENTAD_MODEL_NAME,
            category=category,
            image_threshold=0.2,
            pixel_threshold=0.1,
            num_val_samples=4,
        ),
    )
    EfficientADDetector(model=ead_model, config=ead_cfg, device="cpu").save(
        artifacts_root / "efficientad" / category
    )


@pytest.fixture(scope="module")
def synthetic_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    tmp_dir = tmp_path_factory.mktemp("backend_synth")
    artifacts_root = tmp_dir / "artifacts"
    _build_all_four_synthetic_artifacts(artifacts_root, category="bottle")

    settings = BackendSettings(
        artifacts_root=artifacts_root,
        eval_results_dir=REPO_ROOT / "results" / "evaluation",
        eval_summary_md=REPO_ROOT / "docs" / "Evaluation_Comparison_Summary.md",
        mvtec_root=REPO_ROOT / "mvtec_anomaly_detection",
        device="cpu",
        model_cache_size=2,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_models_categories_and_evaluation(synthetic_client: TestClient) -> None:
    resp = synthetic_client.get("/api/health")
    assert resp.status_code == 200
    health = resp.json()
    assert health["status"] == "ok"
    assert health["available_models_count"] == 4
    assert health["evaluation_available"] is True

    models_resp = synthetic_client.get("/api/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    names = [m["name"] for m in models_data["models"]]
    assert set(names) == {"autoencoder", "padim", "patchcore", "efficientad"}
    for m in models_data["models"]:
        assert m["available"] is True
        assert "bottle" in m["available_categories"]

    cat_resp = synthetic_client.get("/api/categories")
    assert cat_resp.status_code == 200
    cats = cat_resp.json()["categories"]
    assert len(cats) == 15
    bottle = next(c for c in cats if c["name"] == "bottle")
    assert set(bottle["available_models"]) == {"autoencoder", "padim", "patchcore", "efficientad"}

    eval_resp = synthetic_client.get("/api/evaluation/summary")
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert eval_data["available"] is True
    assert len(eval_data["macro_summary"]) == 4
    assert len(eval_data["category_metrics"]) == 60
    assert len(eval_data["winners"]) == 15
    assert len(eval_data["advisor_recommendations"]) == 4

    assets_resp = synthetic_client.get("/api/evaluation/assets")
    assert assets_resp.status_code == 200
    assets = assets_resp.json()
    assert assets["available"] is True
    assert len(assets["charts"]) >= 10
    assert len(assets["visuals"]) >= 15

    # Verify static evaluation chart actually serves over HTTP
    first_chart_url = assets["charts"][0]["url"]
    static_resp = synthetic_client.get(first_chart_url)
    assert static_resp.status_code == 200
    assert static_resp.headers["content-type"].startswith("image/")


@pytest.mark.parametrize("model_name", ["autoencoder", "padim", "patchcore", "efficientad"])
def test_predict_all_four_models_exact_original_alignment(
    synthetic_client: TestClient,
    model_name: str,
) -> None:
    # Deliberately non-square 120x80 image to verify (H, W) vs (W, H) alignment!
    png_bytes = _make_png_bytes(width=120, height=80, seed=11, defect=True)
    resp = synthetic_client.post(
        "/api/predict",
        files={"file": ("part_01.png", png_bytes, "image/png")},
        data={
            "model": model_name,
            "category": "bottle",
            "colormap": "inferno",
            "overlay_alpha": "0.5",
            "draw_boxes": "true",
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["model_name"] == model_name
    assert payload["category"] == "bottle"
    assert payload["status"] in ("Normal", "Anomaly")
    assert payload["original_size"] == [80, 120]
    assert payload["anomaly_map_size"] == [80, 120]
    assert payload["inference_time_ms"] >= 0.0

    # Decode every returned PNG and verify exact native PIL size (W=120, H=80)
    for key in ("original_png", "heatmap_png", "overlay_png"):
        decoded = _decode_data_uri(payload[key])
        assert decoded.size == (120, 80), f"{model_name} {key} mismatch: {decoded.size}"


def test_compare_and_batch_endpoints_synthetic(synthetic_client: TestClient) -> None:
    png_bytes = _make_png_bytes(width=100, height=90, seed=21, defect=True)
    cmp_resp = synthetic_client.post(
        "/api/predict/compare",
        files={"file": ("compare_part.png", png_bytes, "image/png")},
        data={"category": "bottle", "models": "patchcore,efficientad,padim,autoencoder"},
    )
    assert cmp_resp.status_code == 200, cmp_resp.text
    cmp_data = cmp_resp.json()
    assert cmp_data["original_size"] == [90, 100]
    assert len(cmp_data["results"]) == 4
    for item in cmp_data["results"]:
        assert item["available"] is True
        assert item["error"] is None
        assert item["prediction"] is not None
        assert item["prediction"]["anomaly_map_size"] == [90, 100]

    # Batch QA with 2 valid images + 1 invalid file to verify graceful partial failure handling
    img1 = _make_png_bytes(width=96, height=96, seed=1, defect=False)
    img2 = _make_png_bytes(width=96, height=96, seed=2, defect=True)
    batch_resp = synthetic_client.post(
        "/api/predict/batch",
        files=[
            ("files", ("good_1.png", img1, "image/png")),
            ("files", ("bad_2.png", img2, "image/png")),
            ("files", ("corrupt.txt", b"not-an-image", "text/plain")),
        ],
        data={"model": "efficientad", "category": "bottle"},
    )
    assert batch_resp.status_code == 200, batch_resp.text
    batch_data = batch_resp.json()
    assert batch_data["total"] == 3
    assert batch_data["passed"] + batch_data["rejected"] == 2
    assert batch_data["failed"] == 1
    assert len(batch_data["items"]) == 3
    assert batch_data["items"][2]["error"] is not None


def test_error_handling_status_codes(synthetic_client: TestClient) -> None:
    valid_png = _make_png_bytes(64, 64)

    # 400: empty file
    r_empty = synthetic_client.post(
        "/api/predict",
        files={"file": ("empty.png", b"", "image/png")},
        data={"model": "efficientad", "category": "bottle"},
    )
    assert r_empty.status_code == 400

    # 400: non-image text
    r_text = synthetic_client.post(
        "/api/predict",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"model": "efficientad", "category": "bottle"},
    )
    assert r_text.status_code == 400

    # 400: corrupted PNG header
    r_corrupt = synthetic_client.post(
        "/api/predict",
        files={"file": ("broken.png", b"\x89PNG\r\n\x1a\nCORRUPT", "image/png")},
        data={"model": "efficientad", "category": "bottle"},
    )
    assert r_corrupt.status_code == 400

    # 422: unsupported model
    r_model = synthetic_client.post(
        "/api/predict",
        files={"file": ("ok.png", valid_png, "image/png")},
        data={"model": "nonexistent_model", "category": "bottle"},
    )
    assert r_model.status_code == 422

    # 422: unsupported category
    r_cat = synthetic_client.post(
        "/api/predict",
        files={"file": ("ok.png", valid_png, "image/png")},
        data={"model": "efficientad", "category": "spaceship"},
    )
    assert r_cat.status_code == 422

    # 422: invalid colormap
    r_cmap = synthetic_client.post(
        "/api/predict",
        files={"file": ("ok.png", valid_png, "image/png")},
        data={"model": "efficientad", "category": "bottle", "colormap": "rainbow_invalid"},
    )
    assert r_cmap.status_code == 422

    # 422: invalid overlay_alpha
    r_alpha = synthetic_client.post(
        "/api/predict",
        files={"file": ("ok.png", valid_png, "image/png")},
        data={"model": "efficientad", "category": "bottle", "overlay_alpha": "1.5"},
    )
    assert r_alpha.status_code == 422

    # 503: valid model + valid category, but missing checkpoint on disk
    r_missing = synthetic_client.post(
        "/api/predict",
        files={"file": ("ok.png", valid_png, "image/png")},
        data={"model": "efficientad", "category": "cable"},
    )
    assert r_missing.status_code == 503
    assert "config.json" in r_missing.json()["detail"]

    # 404: path traversal attempt on sample endpoint
    r_trav = synthetic_client.post(
        "/api/samples/predict",
        json={"sample_id": "bottle/../../README.md", "model": "efficientad"},
    )
    assert r_trav.status_code == 404


def test_live_efficientad_bottle_and_ground_truth() -> None:
    """Real end-to-end test using trained EfficientAD-M checkpoint on real MVTec bottle images."""
    ckpt_dir = REPO_ROOT / "artifacts" / "efficientad" / "bottle"
    good_img = REPO_ROOT / "mvtec_anomaly_detection" / "bottle" / "test" / "good" / "000.png"
    bad_img = REPO_ROOT / "mvtec_anomaly_detection" / "bottle" / "test" / "broken_large" / "000.png"
    if not (ckpt_dir / "checkpoint.pt").is_file() or not good_img.is_file() or not bad_img.is_file():
        pytest.skip("Local EfficientAD bottle checkpoint or MVTec dataset not present.")

    live_client = TestClient(create_app())

    # 1. Test live /api/samples
    samples_resp = live_client.get("/api/samples", params={"category": "bottle"})
    assert samples_resp.status_code == 200
    samples_data = samples_resp.json()
    assert samples_data["mvtec_available"] is True
    assert len(samples_data["samples"]) >= 4

    # 2. Live /api/predict on real Normal bottle (900x900)
    r_good = live_client.post(
        "/api/predict",
        files={"file": ("good_000.png", good_img.read_bytes(), "image/png")},
        data={"model": "efficientad", "category": "bottle", "colormap": "turbo"},
    )
    assert r_good.status_code == 200, r_good.text
    good_data = r_good.json()
    assert good_data["status"] == "Normal"
    assert good_data["original_size"] == [900, 900]
    assert good_data["anomaly_map_size"] == [900, 900]
    assert _decode_data_uri(good_data["overlay_png"]).size == (900, 900)

    # 3. Live /api/samples/predict on real Anomalous bottle with Ground Truth IoU/Dice
    r_bad = live_client.post(
        "/api/samples/predict",
        json={
            "sample_id": "bottle/broken_large/000.png",
            "model": "efficientad",
            "colormap": "turbo",
            "overlay_alpha": 0.5,
            "draw_boxes": True,
            "include_ground_truth": True,
        },
    )
    assert r_bad.status_code == 200, r_bad.text
    bad_data = r_bad.json()
    assert bad_data["status"] == "Anomaly"
    assert bad_data["anomaly_score"] > good_data["anomaly_score"]
    assert bad_data["defect_area_percent"] > 0.0
    assert len(bad_data["bounding_boxes"]) >= 1
    assert bad_data["ground_truth"] is not None
    assert bad_data["ground_truth"]["true_status"] == "Anomaly"
    assert bad_data["ground_truth"]["prediction_correct"] is True
    assert bad_data["ground_truth"]["has_gt_mask"] is True
    assert 0.0 < bad_data["ground_truth"]["pixel_iou"] <= 1.0
    assert 0.0 < bad_data["ground_truth"]["pixel_dice"] <= 1.0
    assert _decode_data_uri(bad_data["ground_truth"]["gt_mask_png"]).size == (900, 900)

    # 4. Live preset test batches (/api/samples/presets + /api/samples/batch)
    p_resp = live_client.get("/api/samples/presets", params={"category": "bottle"})
    assert p_resp.status_code == 200, p_resp.text
    p_data = p_resp.json()
    assert p_data["mvtec_available"] is True
    assert len(p_data["presets"]) == 3

    sb_resp = live_client.post(
        "/api/samples/batch",
        json={
            "category": "bottle",
            "model": "efficientad",
            "preset_id": "balanced_shift",
            "include_ground_truth": True,
        },
    )
    assert sb_resp.status_code == 200, sb_resp.text
    sb_data = sb_resp.json()
    assert sb_data["total"] == 8
    assert sb_data["passed"] >= 1
    assert sb_data["rejected"] >= 1
    assert sb_data["items"][0]["prediction"]["ground_truth"] is not None
