"""Unit tests for PatchCore backbone and feature extraction (Phase 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import Wide_ResNet50_2_Weights

from src.data import create_dataloaders
from src.models import BaseAnomalyDetector, ModelConfig, PredictionResult
from src.models.patchcore import (
    DEFAULT_FEATURE_LAYERS,
    PATCHCORE_ARTIFACT_FORMAT,
    PATCHCORE_FORMAT_VERSION,
    ChunkedExactNearestNeighbor,
    CoresetConfig,
    CoresetSelector,
    MeanMapper,
    MemoryBankMetadata,
    NearestNeighborConfig,
    PatchAggregator,
    PatchBatchOutput,
    PatchCoreAnomalyScorer,
    PatchCoreBackbone,
    PatchCoreConfig,
    PatchCoreDetector,
    PatchCoreFeatureExtractor,
    PatchCoreInferenceOutput,
    PatchCoreMemoryBank,
    PatchCoreMemoryBankBuilder,
    PatchFeatureConfig,
    PatchMaker,
    PatchPreprocessing,
    ScoringConfig,
    calibrate_thresholds_on_val,
    compute_image_anomaly_scores,
    default_artifact_dir,
    generate_anomaly_maps,
    is_faiss_available,
    resolve_backbone_weights,
    train_patchcore_category,
)


def _create_mini_mvtec_bottle(root: Path) -> Path:
    """Create a minimal synthetic MVTec bottle directory for shared-pipeline integration."""
    rng = np.random.default_rng(123)
    for i in range(5):
        arr = rng.integers(80, 160, size=(120, 100, 3), dtype=np.uint8)
        p = root / "bottle" / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)

    for i in range(2):
        arr = rng.integers(80, 160, size=(120, 100, 3), dtype=np.uint8)
        p = root / "bottle" / "test" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)

    arr = rng.integers(80, 160, size=(120, 100, 3), dtype=np.uint8)
    arr[20:60, 20:60, :] = 245
    mask = np.zeros((120, 100), dtype=np.uint8)
    mask[20:60, 20:60] = 255
    p_img = root / "bottle" / "test" / "broken_large" / "000.png"
    p_msk = root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png"
    p_img.parent.mkdir(parents=True, exist_ok=True)
    p_msk.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(p_img)
    Image.fromarray(mask, mode="L").save(p_msk)
    return root


def _reference_patchcore_inspection_embed(
    feat_layer2: torch.Tensor,
    feat_layer3: torch.Tensor,
    patch_size: int = 3,
    stride: int = 1,
    pretrain_embed_dim: int = 1024,
    target_embed_dim: int = 1024,
) -> torch.Tensor:
    """Standalone reference matching `amazon-science/patchcore-inspection` `_embed()`."""
    bsz = feat_layer2.shape[0]
    pad = (patch_size - 1) // 2
    unfolder = nn.Unfold(kernel_size=patch_size, stride=stride, padding=pad, dilation=1)

    def _ref_patchify(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        b, c, h, w = x.shape
        h_out = (h + 2 * pad - (patch_size - 1) - 1) // stride + 1
        w_out = (w + 2 * pad - (patch_size - 1) - 1) // stride + 1
        u = unfolder(x).reshape(b, c, patch_size, patch_size, h_out, w_out)
        u = u.permute(0, 4, 5, 1, 2, 3).reshape(b * h_out * w_out, c, patch_size, patch_size)
        return u, h_out, w_out

    p2, h2, w2 = _ref_patchify(feat_layer2)
    p3, h3, w3 = _ref_patchify(feat_layer3)

    # Align p3 (h3, w3) -> (h2, w2)
    c3 = feat_layer3.shape[1]
    p3_grid = p3.reshape(bsz, h3, w3, c3, patch_size, patch_size)
    p3_grid = p3_grid.permute(0, 3, 4, 5, 1, 2).reshape(bsz, -1, h3, w3)
    p3_interp = F.interpolate(p3_grid, size=(h2, w2), mode="bilinear", align_corners=False)
    p3_aligned = (
        p3_interp.reshape(bsz, c3, patch_size, patch_size, h2, w2)
        .permute(0, 4, 5, 1, 2, 3)
        .reshape(bsz * h2 * w2, c3, patch_size, patch_size)
    )

    # Stage 1: MeanMapper per layer
    m2 = F.adaptive_avg_pool1d(p2.reshape(len(p2), 1, -1), pretrain_embed_dim).squeeze(1)
    m3 = F.adaptive_avg_pool1d(p3_aligned.reshape(len(p3_aligned), 1, -1), pretrain_embed_dim).squeeze(1)
    stacked = torch.stack([m2, m3], dim=1)  # (N, 2, pretrain_embed_dim)

    # Stage 2: Aggregator
    agg = F.adaptive_avg_pool1d(stacked.reshape(len(stacked), 1, -1), target_embed_dim).squeeze(1)
    return agg.reshape(bsz, h2 * w2, target_embed_dim)


def test_backbone_weights_resolution_and_validation() -> None:
    assert resolve_backbone_weights("wide_resnet50_2", "IMAGENET1K_V1") is Wide_ResNet50_2_Weights.IMAGENET1K_V1
    assert resolve_backbone_weights("wide_resnet50_2", "IMAGENET1K_V2") is Wide_ResNet50_2_Weights.IMAGENET1K_V2
    assert resolve_backbone_weights("wide_resnet50_2", None) is None

    with pytest.raises(ValueError, match="Unsupported backbone"):
        PatchCoreBackbone(backbone_name="resnet18", weights_name=None)

    with pytest.raises(ValueError, match="non-empty"):
        PatchCoreBackbone(backbone_name="wide_resnet50_2", weights_name=None, layers=())

    with pytest.raises(ValueError, match="not found"):
        PatchCoreBackbone(backbone_name="wide_resnet50_2", weights_name=None, layers=("layer2", "nonexistent"))

    with pytest.raises(ValueError, match="Unsupported weights"):
        resolve_backbone_weights("wide_resnet50_2", "INVALID_WEIGHTS")


def test_backbone_frozen_and_permanently_eval_mode() -> None:
    extractor = PatchCoreFeatureExtractor(
        PatchFeatureConfig(
            backbone_name="wide_resnet50_2",
            weights_name=None,
            layers=DEFAULT_FEATURE_LAYERS,
        )
    )
    assert all(not p.requires_grad for p in extractor.parameters())
    assert not extractor.training
    assert not extractor.backbone.training

    # Calling .train(True) must never flip BatchNorm or backbone into train mode
    extractor.train(True)
    assert not extractor.training
    assert not extractor.backbone.training
    assert not extractor.backbone.backbone.training
    for mod in extractor.modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert not mod.training


def test_backbone_layer2_and_layer3_output_shapes_and_configurable_layers() -> None:
    torch.manual_seed(0)
    backbone = PatchCoreBackbone(
        backbone_name="wide_resnet50_2",
        weights_name=None,
        layers=("layer2", "layer3"),
    )
    x = torch.randn(2, 3, 224, 224)
    feats = backbone(x)

    assert list(feats.keys()) == ["layer2", "layer3"]
    assert feats["layer2"].shape == (2, 512, 28, 28)
    assert feats["layer3"].shape == (2, 1024, 14, 14)

    # Configurable layer selection including nested hook fallback
    nested_backbone = PatchCoreBackbone(
        backbone_name="wide_resnet50_2",
        weights_name=None,
        layers=("layer1", "layer2.0", "layer3"),
    )
    nested_feats = nested_backbone(x)
    assert list(nested_feats.keys()) == ["layer1", "layer2.0", "layer3"]
    assert nested_feats["layer1"].shape == (2, 256, 56, 56)
    assert nested_feats["layer2.0"].shape == (2, 512, 28, 28)
    assert nested_feats["layer3"].shape == (2, 1024, 14, 14)


def test_patch_maker_neighborhood_construction_and_padding() -> None:
    # Deterministic (1, 2, 4, 4) grid so every 3x3 neighborhood is analytically verifiable
    feat = torch.arange(1, 33, dtype=torch.float32).reshape(1, 2, 4, 4)
    maker = PatchMaker(patch_size=3, stride=1)
    patches, spatial = maker.patchify(feat, return_spatial_info=True)

    assert spatial == (4, 4)
    assert patches.shape == (16, 2, 3, 3)

    # Patch at (row=0, col=0) has zero padding on top and left
    top_left_ch0 = patches[0, 0]
    expected_top_left = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 2.0],
            [0.0, 5.0, 6.0],
        ]
    )
    assert torch.equal(top_left_ch0, expected_top_left)

    # Interior patch at (row=1, col=2) -> index 1*4 + 2 = 6 matches exact 3x3 window
    interior_ch1 = patches[6, 1]
    assert torch.equal(interior_ch1, feat[0, 1, 0:3, 1:4])

    # Stride=2 reduces (4, 4) -> (2, 2)
    maker_s2 = PatchMaker(patch_size=3, stride=2)
    patches_s2, spatial_s2 = maker_s2.patchify(feat, return_spatial_info=True)
    assert spatial_s2 == (2, 2)
    assert patches_s2.shape == (4, 2, 3, 3)


def test_two_stage_projection_dimensions_and_spatial_alignment() -> None:
    torch.manual_seed(42)
    backbone = PatchCoreBackbone(weights_name=None, layers=("layer2", "layer3"))

    # Default authentic PatchCore two-stage config: 1024 per-layer -> 2048 -> 1024
    cfg_patchcore = PatchFeatureConfig(
        weights_name=None,
        patch_size=3,
        pretrain_embed_dim=1024,
        target_embed_dim=1024,
        aggregation_mode="patchcore",
    )
    ext = PatchCoreFeatureExtractor(config=cfg_patchcore, backbone=backbone)

    x_224 = torch.randn(2, 3, 224, 224)
    out = ext(x_224)
    assert isinstance(out, PatchBatchOutput)
    assert out.spatial_shape == (28, 28)
    assert out.layer_shapes == {
        "layer2": (2, 512, 28, 28),
        "layer3": (2, 1024, 14, 14),
    }
    assert out.stage_shapes == {
        "aggregation_mode": "patchcore",
        "patchified": {
            "layer2": (2 * 784, 512, 3, 3),
            "layer3": (2 * 196, 1024, 3, 3),
        },
        "aligned": {
            "layer2": (2 * 784, 512, 3, 3),
            "layer3": (2 * 784, 1024, 3, 3),
        },
        "pretrain_projected": (2 * 784, 2, 1024),
        "aggregated_flat": (2 * 784, 1024),
    }
    assert out.embeddings.shape == (2, 784, 1024)
    assert out.feature_map.shape == (2, 1024, 28, 28)
    assert out.flattened_embeddings().shape == (2 * 784, 1024)

    # Disabling Stage 2 reduction (target_embed_dim=None) preserves 2 * 1024 = 2048 dims
    ext_stage1_only = PatchCoreFeatureExtractor(
        config=PatchFeatureConfig(
            weights_name=None,
            pretrain_embed_dim=1024,
            target_embed_dim=None,
            aggregation_mode="patchcore",
        ),
        backbone=backbone,
    )
    out_stage1 = ext_stage1_only(x_224)
    assert out_stage1.embeddings.shape == (2, 784, 2048)

    # Spatial alignment impulse test: impulse at layer3 (y=3, x=5) in 14x14 must align near (6..7, 10..11) in 28x28
    maker = PatchMaker(patch_size=3, stride=1)
    f2_dummy = torch.zeros(1, 4, 28, 28)
    f3_impulse = torch.zeros(1, 4, 14, 14)
    f3_impulse[0, :, 3, 5] = 10.0

    p2, hw2 = maker.patchify(f2_dummy, return_spatial_info=True)
    p3, hw3 = maker.patchify(f3_impulse, return_spatial_info=True)
    aligned, ref_hw = PatchCoreFeatureExtractor.align_layer_patches([p2, p3], [hw2, hw3], batch_size=1)
    assert ref_hw == (28, 28)

    # Center pixel (1, 1) of aligned 3x3 patches for layer3 on (28, 28) grid
    center_energy = aligned[1][:, :, 1, 1].abs().sum(dim=1).view(28, 28)
    peak_y, peak_x = divmod(int(torch.argmax(center_energy).item()), 28)
    assert peak_y in (6, 7) and peak_x in (10, 11)
    assert center_energy[0, 0].item() == 0.0

    # Verify 256x256 input adapts cleanly to (32, 32) reference grid
    x_256 = torch.randn(1, 3, 256, 256)
    out_256 = ext(x_256)
    assert out_256.spatial_shape == (32, 32)
    assert out_256.embeddings.shape == (1, 1024, 1024)


def test_numerical_consistency_against_reference_and_avgpool_alternative() -> None:
    torch.manual_seed(99)
    f2 = torch.randn(2, 512, 28, 28)
    f3 = torch.randn(2, 1024, 14, 14)

    # Verify stage-by-stage components match standalone reference implementation
    ref_out = _reference_patchcore_inspection_embed(
        f2, f3, patch_size=3, stride=1, pretrain_embed_dim=1024, target_embed_dim=1024
    )

    backbone = PatchCoreBackbone(weights_name=None, layers=("layer2", "layer3"))
    ext_patchcore = PatchCoreFeatureExtractor(
        config=PatchFeatureConfig(
            weights_name=None,
            patch_size=3,
            patch_stride=1,
            pretrain_embed_dim=1024,
            target_embed_dim=1024,
            aggregation_mode="patchcore",
        ),
        backbone=backbone,
    )
    emb_impl, _, ref_hw, _ = ext_patchcore._forward_patchcore(
        {"layer2": f2, "layer3": f3}, batch_size=2
    )
    assert ref_hw == (28, 28)
    assert torch.allclose(emb_impl, ref_out, atol=1e-6, rtol=1e-6)

    # Also verify MeanMapper / PatchPreprocessing / PatchAggregator shapes directly
    mapper = MeanMapper(1024)
    assert mapper(torch.randn(10, 512, 3, 3)).shape == (10, 1024)
    prep = PatchPreprocessing(num_layers=2, output_dim=1024)
    prep_out = prep([torch.randn(10, 512, 3, 3), torch.randn(10, 1024, 3, 3)])
    assert prep_out.shape == (10, 2, 1024)
    agg = PatchAggregator(1024)
    assert agg(prep_out).shape == (10, 1024)

    # Verify configurable memory-efficient alternative runs and is NOT silently identical
    x = torch.randn(2, 3, 224, 224)
    out_official = ext_patchcore(x)

    ext_avgpool = PatchCoreFeatureExtractor(
        config=PatchFeatureConfig(
            weights_name=None,
            patch_size=3,
            target_embed_dim=1024,
            aggregation_mode="avgpool_single_stage",
        ),
        backbone=backbone,
    )
    out_avgpool = ext_avgpool(x)
    assert out_avgpool.embeddings.shape == (2, 784, 1024)
    assert out_avgpool.stage_shapes["concatenated_map"] == (2, 1536, 28, 28)
    assert not torch.allclose(out_official.embeddings, out_avgpool.embeddings)

    # Verify target_embed_dim=None in avgpool_single_stage yields 512 + 1024 = 1536
    ext_avgpool_raw = PatchCoreFeatureExtractor(
        config=PatchFeatureConfig(
            weights_name=None,
            patch_size=3,
            target_embed_dim=None,
            aggregation_mode="avgpool_single_stage",
        ),
        backbone=backbone,
    )
    assert ext_avgpool_raw(x).embeddings.shape == (2, 784, 1536)

    # Verify L2 normalization & config JSON roundtrip
    ext_norm = PatchCoreFeatureExtractor(
        config=PatchFeatureConfig(weights_name=None, target_embed_dim=512, normalize_embeddings=True),
        backbone=backbone,
    )
    norms = torch.linalg.norm(ext_norm(x).embeddings, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    reloaded_cfg = PatchFeatureConfig.from_dict(ext_patchcore.config.to_dict())
    assert reloaded_cfg == ext_patchcore.config


def test_batch_consistency_reproducibility_and_shared_dataloader_integration(
    tmp_path: Path,
) -> None:
    mini_root = _create_mini_mvtec_bottle(tmp_path / "mvtec")
    loaders = create_dataloaders(
        category="bottle",
        root=mini_root,
        batch_size=3,
        eval_batch_size=2,
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        include_original_mask=False,
        shuffle_train=False,
        num_workers=0,
    )

    train_batch = next(iter(loaders["train"]))
    imgs = train_batch["image"]
    assert imgs.shape == (3, 3, 224, 224)

    torch.manual_seed(7)
    extractor = PatchCoreFeatureExtractor(
        PatchFeatureConfig(weights_name=None, layers=("layer2", "layer3"), target_embed_dim=1024)
    )

    out_batch_1 = extractor(imgs)
    out_batch_2 = extractor(imgs)
    assert torch.equal(out_batch_1.embeddings, out_batch_2.embeddings)

    # Single-item batch must match first item of multi-item batch closely
    out_single = extractor(imgs[:1])
    assert torch.allclose(out_single.embeddings[0], out_batch_1.embeddings[0], atol=1e-5, rtol=1e-5)

    flat, hw = extractor.extract_flattened_patches(imgs)
    assert hw == (28, 28)
    assert flat.shape == (3 * 784, 1024)
    assert not flat.requires_grad


def test_cpu_and_optional_cuda_device_compatibility() -> None:
    torch.manual_seed(11)
    extractor = PatchCoreFeatureExtractor(
        PatchFeatureConfig(weights_name=None, target_embed_dim=1024)
    ).to("cpu")

    x_cpu = torch.randn(2, 3, 224, 224, device="cpu")
    out_cpu = extractor(x_cpu)
    assert out_cpu.embeddings.device.type == "cpu"
    assert out_cpu.embeddings.shape == (2, 784, 1024)

    if torch.cuda.is_available():
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            extractor_cuda = extractor.to("cuda")
            x_cuda = x_cpu.to("cuda")
            out_cuda = extractor_cuda(x_cuda)
            assert out_cuda.embeddings.device.type == "cuda"
            assert out_cuda.embeddings.shape == (2, 784, 1024)
            assert torch.allclose(
                out_cpu.embeddings, out_cuda.embeddings.cpu(), atol=1e-4, rtol=1e-4
            )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


# ==============================================================================
# Phase 3 Tests: Coreset Selection & Memory Bank Management
# ==============================================================================


def _naive_reference_greedy_coreset(
    features: torch.Tensor,
    target_count: int,
    seed: int,
) -> list[int]:
    """O(N^2) exact reference greedy k-center without projection or chunking."""
    n = features.shape[0]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    first = int(torch.randint(0, n, (1,), generator=rng).item())
    selected = [first]
    pairwise = torch.cdist(features, features, p=2.0)
    min_dists = pairwise[:, first].clone()
    min_dists[first] = -1.0

    for _ in range(target_count - 1):
        nxt = int(torch.argmax(min_dists).item())
        selected.append(nxt)
        min_dists = torch.minimum(min_dists, pairwise[:, nxt])
        for idx in selected:
            min_dists[idx] = -1.0
    return selected


def test_greedy_coreset_matches_exact_reference_and_preserves_original_dim() -> None:
    torch.manual_seed(123)
    features = torch.randn(120, 1024, dtype=torch.float32)

    # Exact greedy without projection must match O(N^2) reference indices identically
    cfg_exact = CoresetConfig(
        method="greedy",
        coreset_ratio=0.10,
        seed=42,
        projection_dim=None,
        selection_device="cpu",
        chunk_size=19,
    )
    res_exact = CoresetSelector(cfg_exact).select(features)
    ref_indices = _naive_reference_greedy_coreset(features, target_count=12, seed=42)

    assert res_exact.original_count == 120
    assert res_exact.selected_count == 12
    assert res_exact.feature_dim == 1024
    assert res_exact.projection_dim_used is None
    assert res_exact.selected_indices.tolist() == ref_indices
    assert torch.equal(res_exact.selected_embeddings, features[res_exact.selected_indices])

    # With projection_dim=128, selected embeddings MUST still be original 1024-dim vectors!
    cfg_proj = CoresetConfig(
        method="greedy",
        coreset_ratio=0.10,
        seed=42,
        projection_dim=128,
        selection_device="cpu",
        chunk_size=23,
    )
    res_proj = CoresetSelector(cfg_proj).select(features)
    assert res_proj.selected_embeddings.shape == (12, 1024)
    assert res_proj.projection_dim_used == 128
    assert torch.equal(res_proj.selected_embeddings, features[res_proj.selected_indices])


def test_approx_greedy_coreset_determinism_ratios_and_chunk_invariance() -> None:
    torch.manual_seed(77)
    features = torch.randn(200, 1024, dtype=torch.float32)

    for ratio, expected_count in ((0.01, 2), (0.05, 10), (0.10, 20), (0.25, 50), (1.0, 200)):
        cfg = CoresetConfig(
            method="approx_greedy",
            coreset_ratio=ratio,
            seed=42,
            projection_dim=128,
            number_of_starting_points=10,
            selection_device="cpu",
            chunk_size=31,
        )
        res_a = CoresetSelector(cfg).select(features)
        res_b = CoresetSelector(cfg).select(features)

        assert res_a.selected_count == expected_count
        assert res_a.selected_embeddings.shape == (expected_count, 1024)
        assert len(set(res_a.selected_indices.tolist())) == expected_count
        assert torch.equal(res_a.selected_indices, res_b.selected_indices)
        assert torch.equal(res_a.selected_embeddings, features[res_a.selected_indices])

    # Different seed produces a different coreset selection
    res_seed1 = CoresetSelector(
        CoresetConfig(method="approx_greedy", coreset_ratio=0.10, seed=42, selection_device="cpu")
    ).select(features)
    res_seed2 = CoresetSelector(
        CoresetConfig(method="approx_greedy", coreset_ratio=0.10, seed=99, selection_device="cpu")
    ).select(features)
    assert not torch.equal(res_seed1.selected_indices, res_seed2.selected_indices)

    # Chunk size must not change selected indices
    res_chunk_small = CoresetSelector(
        CoresetConfig(
            method="approx_greedy",
            coreset_ratio=0.10,
            seed=42,
            selection_device="cpu",
            chunk_size=17,
        )
    ).select(features)
    res_chunk_large = CoresetSelector(
        CoresetConfig(
            method="approx_greedy",
            coreset_ratio=0.10,
            seed=42,
            selection_device="cpu",
            chunk_size=500,
        )
    ).select(features)
    assert torch.equal(res_chunk_small.selected_indices, res_chunk_large.selected_indices)

    # On structured multi-cluster + rare-mode embeddings, coreset covers rare modes
    # better than uniform random sampling (lower worst-case Hausdorff coverage radius).
    g_clust = torch.Generator().manual_seed(7)
    dense_cluster_1 = torch.randn(150, 1024, generator=g_clust) * 0.1
    dense_cluster_2 = torch.randn(40, 1024, generator=g_clust) * 0.1 + 3.0
    rare_cluster_3 = torch.randn(10, 1024, generator=g_clust) * 0.1 - 5.0
    clustered_features = torch.cat([dense_cluster_1, dense_cluster_2, rare_cluster_3], dim=0)

    res_clust_coreset = CoresetSelector(
        CoresetConfig(
            method="approx_greedy",
            coreset_ratio=0.05,  # 10 vectors
            seed=42,
            projection_dim=128,
            selection_device="cpu",
        )
    ).select(clustered_features)
    all_dists_coreset = (
        torch.cdist(clustered_features, res_clust_coreset.selected_embeddings, p=2.0)
        .min(dim=1)
        .values
    )
    rng = torch.Generator().manual_seed(42)
    rand_idx = torch.randperm(len(clustered_features), generator=rng)[:10]
    all_dists_random = (
        torch.cdist(clustered_features, clustered_features[rand_idx], p=2.0)
        .min(dim=1)
        .values
    )
    assert all_dists_coreset.max().item() < all_dists_random.max().item()


def test_coreset_edge_cases_and_validation() -> None:
    # Invalid ratios and config params
    for bad_ratio in (0.0, -0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="coreset_ratio"):
            CoresetConfig(coreset_ratio=bad_ratio)

    with pytest.raises(ValueError, match="method"):
        CoresetConfig(method="random")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="chunk_size"):
        CoresetConfig(chunk_size=0)

    selector = CoresetSelector(
        CoresetConfig(
            method="approx_greedy",
            coreset_ratio=0.25,
            number_of_starting_points=10,
            selection_device="cpu",
        )
    )

    # Invalid input tensors
    with pytest.raises(ValueError, match="2D"):
        selector.select(torch.randn(10, 8, 4))
    with pytest.raises(ValueError, match="non-empty"):
        selector.select(torch.empty(0, 64))
    with pytest.raises(TypeError, match="floating-point"):
        selector.select(torch.ones((10, 64), dtype=torch.int64))
    bad_nan = torch.ones((10, 64), dtype=torch.float32)
    bad_nan[3, 5] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        selector.select(bad_nan)

    # Identical / duplicate vectors must still select strictly unique indices
    identical = torch.ones((20, 64), dtype=torch.float32) * 3.5
    res_ident = selector.select(identical)
    assert res_ident.selected_count == 5
    assert len(set(res_ident.selected_indices.tolist())) == 5
    assert torch.allclose(res_ident.selected_embeddings, torch.ones((5, 64)) * 3.5)

    # Small feature sets: N=1 and N=3 < number_of_starting_points=10
    res_one = selector.select(torch.randn(1, 32))
    assert res_one.selected_count == 1
    assert res_one.selected_embeddings.shape == (1, 32)

    res_three = selector.select(torch.randn(3, 32))
    assert res_three.selected_count == 1
    assert res_three.selected_embeddings.shape == (1, 32)

    # Config serialization roundtrip
    cfg = CoresetConfig(method="approx_greedy", coreset_ratio=0.10, projection_dim=128)
    assert CoresetConfig.from_dict(cfg.to_dict()) == cfg


def test_category_specific_memory_bank_and_incremental_builder(tmp_path: Path) -> None:
    mini_root = _create_mini_mvtec_bottle(tmp_path / "mvtec")
    loaders = create_dataloaders(
        category="bottle",
        root=mini_root,
        batch_size=2,
        eval_batch_size=2,
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        include_original_mask=False,
        shuffle_train=False,
        num_workers=0,
    )

    extractor = PatchCoreFeatureExtractor(
        PatchFeatureConfig(weights_name=None, layers=("layer2", "layer3"), target_embed_dim=1024)
    )
    coreset_cfg = CoresetConfig(
        method="approx_greedy",
        coreset_ratio=0.10,
        seed=42,
        projection_dim=128,
        selection_device="cpu",
        chunk_size=256,
    )
    builder = PatchCoreMemoryBankBuilder(
        category="bottle",
        feature_extractor=extractor,
        coreset_config=coreset_cfg,
        device="cpu",
    )

    # Reject anomalous samples (label == 1) and mismatched categories
    with pytest.raises(ValueError, match="normal images only"):
        builder.add_batch(
            torch.randn(1, 3, 224, 224),
            labels=torch.tensor([1]),
            categories=["bottle"],
        )
    with pytest.raises(ValueError, match="Cannot mix categories"):
        builder.add_batch(
            torch.randn(1, 3, 224, 224),
            labels=torch.tensor([0]),
            categories=["cable"],
        )

    builder.add_dataloader(loaders["train"])
    bank = builder.build()

    n_train_imgs = len(loaders["train"].dataset)
    expected_orig = n_train_imgs * 784
    expected_sel = max(1, int(round(expected_orig * 0.10)))

    assert isinstance(bank, PatchCoreMemoryBank)
    assert bank.category == "bottle"
    assert bank.shape == (expected_sel, 1024)
    assert bank.tensor.device.type == "cpu"
    assert bank.tensor.dtype == torch.float32
    assert isinstance(bank.numpy(), np.ndarray)
    assert bank.numpy().shape == (expected_sel, 1024)

    meta = bank.metadata
    assert meta.original_num_patches == expected_orig
    assert meta.selected_num_patches == expected_sel
    assert meta.coreset_ratio == 0.10
    assert meta.feature_dim == 1024
    assert meta.selection_method == "approx_greedy"
    assert meta.random_seed == 42
    assert meta.projection_dim == 128
    assert meta.num_train_images == n_train_imgs
    assert meta.spatial_shape == (28, 28)
    assert meta.selection_duration_s >= 0.0
    assert meta.memory_bytes == expected_sel * 1024 * 4
    assert meta.memory_mb == pytest.approx(meta.memory_bytes / (1024**2), rel=1e-4)
    assert MemoryBankMetadata.from_dict(meta.to_dict()) == meta

    # Independent category bank check
    cable_bank = PatchCoreMemoryBank.from_embeddings(
        category="cable",
        embeddings=torch.randn(100, 1024),
        coreset_config=coreset_cfg,
    )
    assert cable_bank.category == "cable"
    assert cable_bank.shape == (10, 1024)


def test_coreset_optional_cuda_and_memory_measurement() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for GPU coreset selection test.")

    torch.manual_seed(55)
    features_cpu = torch.randn(4000, 1024, dtype=torch.float32)

    cfg_cuda = CoresetConfig(
        method="approx_greedy",
        coreset_ratio=0.10,
        seed=42,
        projection_dim=128,
        number_of_starting_points=10,
        selection_device="cuda",
        chunk_size=1024,
    )
    res_cuda = CoresetSelector(cfg_cuda).select(features_cpu)

    assert res_cuda.selection_device.startswith("cuda")
    assert res_cuda.selected_count == 400
    assert res_cuda.selected_embeddings.device.type == "cpu"
    assert res_cuda.selected_embeddings.shape == (400, 1024)
    assert res_cuda.peak_gpu_memory_mb > 0.0
    assert torch.equal(res_cuda.selected_embeddings, features_cpu[res_cuda.selected_indices])


# ==============================================================================
# Phase 4 Tests: Nearest-Neighbor Search, Scoring & Anomaly Map Generation
# ==============================================================================


def test_chunked_exact_nn_matches_bruteforce_and_chunk_invariance() -> None:
    torch.manual_seed(101)
    memory = torch.randn(150, 1024, dtype=torch.float32)
    queries = torch.randn(60, 1024, dtype=torch.float32)
    # Include exact match from memory bank to verify 0.0 self-distance & exact index
    queries[0] = memory[47].clone()
    queries[15] = memory[149].clone()

    # Brute-force exact reference
    brute_dists = torch.cdist(
        queries, memory, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
    )
    ref_d1, ref_i1 = brute_dists.min(dim=1)
    ref_dk, ref_ik = torch.topk(brute_dists, k=5, dim=1, largest=False)

    nn_small_chunks = ChunkedExactNearestNeighbor(
        NearestNeighborConfig(
            backend="torch",
            query_chunk_size=13,
            memory_chunk_size=17,
            device="cpu",
            distance_compute_mode="mm",
            refine_top_distances=True,
        )
    )
    nn_large_chunks = ChunkedExactNearestNeighbor(
        NearestNeighborConfig(
            backend="torch",
            query_chunk_size=500,
            memory_chunk_size=500,
            device="cpu",
            distance_compute_mode="exact",
            refine_top_distances=False,
        )
    )

    res1_s = nn_small_chunks.search(queries, memory, k=1)
    res1_l = nn_large_chunks.search(queries, memory, k=1)

    assert res1_s.distances.shape == (60, 1)
    assert res1_s.indices.shape == (60, 1)
    assert res1_s.distances[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert res1_s.indices[0, 0].item() == 47
    assert res1_s.distances[15, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert res1_s.indices[15, 0].item() == 149
    assert torch.equal(res1_s.indices, res1_l.indices)
    assert torch.allclose(res1_s.distances.squeeze(1), ref_d1, atol=1e-5, rtol=1e-5)
    assert torch.equal(res1_s.indices.squeeze(1), ref_i1)

    # Top-k (k=5) verification
    resk_s = nn_small_chunks.search(queries, memory, k=5)
    resk_l = nn_large_chunks.search(queries, memory, k=5)
    assert resk_s.distances.shape == (60, 5)
    assert torch.allclose(resk_s.distances, ref_dk, atol=1e-5, rtol=1e-5)
    assert torch.equal(resk_s.indices, ref_ik)
    assert torch.equal(resk_s.indices, resk_l.indices)

    # Config roundtrip and FAISS optional guard
    cfg = NearestNeighborConfig(query_chunk_size=64, memory_chunk_size=128)
    assert NearestNeighborConfig.from_dict(cfg.to_dict()) == cfg
    if not is_faiss_available():
        nn_faiss = ChunkedExactNearestNeighbor(NearestNeighborConfig(backend="faiss"))
        with pytest.raises(ImportError, match="FAISS"):
            nn_faiss.search(queries, memory, k=1)


def test_nn_cpu_cuda_consistency_and_cpu_backed_memory_bank() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for GPU NN parity test.")

    torch.manual_seed(202)
    memory_cpu = torch.randn(1200, 1024, dtype=torch.float32)
    queries = torch.randn(784, 1024, dtype=torch.float32)
    queries[10] = memory_cpu[500].clone()

    res_cpu = ChunkedExactNearestNeighbor(
        NearestNeighborConfig(device="cpu", query_chunk_size=256, memory_chunk_size=300)
    ).search(queries, memory_cpu, k=1, measure_memory=False)

    res_cuda_stream = ChunkedExactNearestNeighbor(
        NearestNeighborConfig(
            device="cuda",
            query_chunk_size=256,
            memory_chunk_size=300,
            keep_memory_on_cpu=True,
        )
    ).search(queries, memory_cpu, k=1, measure_memory=True)

    res_cuda_pinned = ChunkedExactNearestNeighbor(
        NearestNeighborConfig(
            device="cuda",
            query_chunk_size=256,
            memory_chunk_size=300,
            keep_memory_on_cpu=False,
        )
    ).search(queries, memory_cpu, k=1, measure_memory=True)

    assert torch.equal(res_cpu.indices, res_cuda_stream.indices)
    assert torch.equal(res_cpu.indices, res_cuda_pinned.indices)
    assert torch.allclose(res_cpu.distances, res_cuda_stream.distances, atol=1e-5, rtol=1e-5)
    assert res_cuda_stream.distances[10, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert res_cuda_stream.peak_gpu_memory_mb > 0.0
    assert res_cuda_pinned.peak_gpu_memory_mb >= res_cuda_stream.peak_gpu_memory_mb * 0.5


def test_image_scoring_reweighting_and_numerical_stability() -> None:
    # Construct simple 2D embeddings where exact reweighting factor is hand-computable
    memory = torch.tensor(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [10.0, 10.0],  # Isolated point
        ],
        dtype=torch.float32,
    )
    # Image 0: test patch [-2.0, 0.0] near dense cluster [0,0] at exact 1-NN distance s*=2.0
    # Image 1: test patch [12.0, 10.0] near isolated point [10,10] at exact 1-NN distance s*=2.0
    batch_emb = torch.tensor(
        [
            [[0.0, 0.0], [-2.0, 0.0]],
            [[0.0, 0.0], [12.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    nn_searcher = ChunkedExactNearestNeighbor(NearestNeighborConfig(device="cpu"))
    dists, inds, _ = nn_searcher.search_batch(batch_emb, memory, k=1)
    dists_2d = dists.squeeze(-1)
    inds_2d = inds.squeeze(-1)

    raw_scores, raw_check = compute_image_anomaly_scores(
        patch_distances=dists_2d,
        nearest_indices=inds_2d,
        batch_embeddings=batch_emb,
        memory_bank=memory,
        scoring_config=ScoringConfig(scoring_method="max_patch_distance"),
        nn_searcher=nn_searcher,
    )
    assert np.allclose(raw_scores, [2.0, 2.0], atol=1e-5)
    assert np.allclose(raw_check, [2.0, 2.0], atol=1e-5)

    reweighted_scores, _ = compute_image_anomaly_scores(
        patch_distances=dists_2d,
        nearest_indices=inds_2d,
        batch_embeddings=batch_emb,
        memory_bank=memory,
        scoring_config=ScoringConfig(scoring_method="reweighted_max_patch_distance", reweight_num_nn=3),
        nn_searcher=nn_searcher,
    )
    # Verify exact hand-computed Eq. 7 softmax reweighting:
    # Dense image 0: m*=[0,0], N_3(m*)={[0,0],[0.1,0],[0,0.1]}, dists from [-2,0] = [2.0, 2.1, sqrt(4.01)]
    d_img0 = torch.tensor([2.0, 2.1, float(np.sqrt(4.01))], dtype=torch.float32)
    exp0 = (1.0 - torch.softmax(d_img0, dim=0)[0].item()) * 2.0
    # Isolated image 1: m*=[10,10], N_3(m*)={[10,10],[0.1,0],[0,0.1]}, dists from [12,10] >> 2.0
    d_img1 = torch.tensor(
        [2.0, float(np.hypot(11.9, 10.0)), float(np.hypot(12.0, 9.9))],
        dtype=torch.float32,
    )
    exp1 = (1.0 - torch.softmax(d_img1, dim=0)[0].item()) * 2.0
    assert reweighted_scores[0] == pytest.approx(exp0, rel=1e-5, abs=1e-6)
    assert reweighted_scores[1] == pytest.approx(exp1, rel=1e-5, abs=1e-6)
    assert reweighted_scores[1] > reweighted_scores[0]  # Isolated match stays near full 2.0

    # Large-distance stability check (naive exp(2000) would overflow to NaN!)
    huge_mem = torch.tensor([[0.0, 0.0], [2000.0, 0.0], [2001.0, 0.0]], dtype=torch.float32)
    huge_q = torch.tensor([[[4000.0, 0.0]]], dtype=torch.float32)
    hd, hi, _ = nn_searcher.search_batch(huge_q, huge_mem, k=1)
    stable_scores, _ = compute_image_anomaly_scores(
        patch_distances=hd.squeeze(-1),
        nearest_indices=hi.squeeze(-1),
        batch_embeddings=huge_q,
        memory_bank=huge_mem,
        scoring_config=ScoringConfig(scoring_method="reweighted_max_patch_distance", reweight_num_nn=3),
        nn_searcher=nn_searcher,
    )
    assert np.all(np.isfinite(stable_scores)) and stable_scores[0] > 0.0


def test_anomaly_map_dimensions_gaussian_smoothing_and_alignment() -> None:
    patch_maps = torch.zeros((2, 28, 28), dtype=torch.float32)
    patch_maps[0, 14, 14] = 10.0  # Single sharp impulse in image 0
    patch_maps[1, 5:8, 5:8] = 5.0  # Localized patch in image 1

    # Zero smoothing vs sigma=4.0 at (224, 224)
    unsmoothed = generate_anomaly_maps(patch_maps, target_size=(224, 224), gaussian_sigma=0.0)
    smoothed = generate_anomaly_maps(patch_maps, target_size=(224, 224), gaussian_sigma=4.0)

    assert isinstance(unsmoothed, np.ndarray) and isinstance(smoothed, np.ndarray)
    assert unsmoothed.shape == (2, 224, 224) and smoothed.shape == (2, 224, 224)
    assert smoothed.dtype == np.float32
    assert np.all(np.isfinite(smoothed))
    # Gaussian filter attenuates sharp peak and spreads signal smoothly
    assert smoothed[0].max() < unsmoothed[0].max()
    assert smoothed[0, 112, 112] > smoothed[0, 0, 0]

    # Native original_size alignment (uniform & heterogeneous)
    aligned_900 = generate_anomaly_maps(
        patch_maps,
        target_size=(900, 900),
        gaussian_sigma=4.0,
        smooth_at_size=(224, 224),
    )
    assert isinstance(aligned_900, np.ndarray)
    assert aligned_900.shape == (2, 900, 900)
    assert aligned_900.dtype == np.float32

    aligned_mixed = generate_anomaly_maps(
        patch_maps,
        target_size=[(900, 900), (700, 700)],
        gaussian_sigma=4.0,
        smooth_at_size=(224, 224),
    )
    assert isinstance(aligned_mixed, list)
    assert aligned_mixed[0].shape == (900, 900) and aligned_mixed[1].shape == (700, 700)


def test_end_to_end_scorer_normal_vs_synthetic_anomalous_images(tmp_path: Path) -> None:
    mini_root = _create_mini_mvtec_bottle(tmp_path / "mvtec")
    loaders = create_dataloaders(
        category="bottle",
        root=mini_root,
        batch_size=3,
        eval_batch_size=3,
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        include_original_mask=True,
        shuffle_train=False,
        num_workers=0,
    )

    torch.manual_seed(303)
    extractor = PatchCoreFeatureExtractor(
        PatchFeatureConfig(weights_name=None, layers=("layer2", "layer3"), target_embed_dim=1024)
    )
    builder = PatchCoreMemoryBankBuilder(
        category="bottle",
        feature_extractor=extractor,
        coreset_config=CoresetConfig(coreset_ratio=0.25, seed=42, selection_device="cpu"),
        device="cpu",
    )
    builder.add_dataloader(loaders["train"])
    bank = builder.build()

    scorer = PatchCoreAnomalyScorer(
        feature_extractor=extractor,
        memory_bank=bank,
        nn_config=NearestNeighborConfig(device="cpu", query_chunk_size=512, memory_chunk_size=512),
        scoring_config=ScoringConfig(
            scoring_method="reweighted_max_patch_distance",
            reweight_num_nn=9,
            gaussian_sigma=4.0,
        ),
        device="cpu",
    )

    test_batch = next(iter(loaders["test"]))
    imgs = test_batch["image"]
    labels = test_batch["label"].tolist()
    orig_sizes = test_batch["original_size"]
    assert 0 in labels and 1 in labels  # Batch contains both normal and defective images

    # Score batch aligned to native original_size (120, 100)
    out = scorer.score_batch(imgs, target_size=orig_sizes, measure_memory=False)
    assert isinstance(out, PatchCoreInferenceOutput)
    assert out.image_scores.shape == (len(imgs),)
    assert out.raw_max_scores.shape == (len(imgs),)
    assert out.patch_distance_maps.shape == (len(imgs), 28, 28)
    assert isinstance(out.anomaly_maps, np.ndarray)
    assert out.anomaly_maps.shape == (len(imgs), 120, 100)
    assert out.anomaly_maps.dtype == np.float32
    assert out.inference_time_ms >= 0.0

    normal_idx = labels.index(0)
    anom_idx = labels.index(1)
    # Synthetic defective image (bright 245 square on 80..160 background) must score higher
    assert out.image_scores[anom_idx] > out.image_scores[normal_idx]
    assert out.raw_max_scores[anom_idx] > out.raw_max_scores[normal_idx]

    # Spatial localization check: mean anomaly inside ground-truth defect mask > outside
    gt_mask = test_batch["original_mask"][anom_idx].squeeze(0).numpy() > 0.5
    anom_map = out.anomaly_maps[anom_idx]
    assert anom_map[gt_mask].mean() > anom_map[~gt_mask].mean()

    assert ScoringConfig.from_dict(scorer.scoring_config.to_dict()) == scorer.scoring_config


# ==============================================================================
# Phase 5 Tests: Detector Integration, Calibration & Artifact Serialization
# ==============================================================================


def test_detector_validation_and_malformed_input_rejection(tmp_path: Path) -> None:
    cfg = PatchCoreConfig(
        feature_config=PatchFeatureConfig(weights_name=None),
        coreset_config=CoresetConfig(coreset_ratio=0.25, selection_device="cpu"),
        nn_config=NearestNeighborConfig(device="cpu"),
    )
    assert PatchCoreConfig.from_dict(cfg.to_dict()) == cfg
    assert default_artifact_dir("bottle") == Path("artifacts") / "patchcore" / "bottle"

    with pytest.raises(ValueError, match="Invalid MVTec AD category"):
        default_artifact_dir("invalid_cat")

    bank = PatchCoreMemoryBank.from_embeddings(
        category="bottle",
        embeddings=torch.randn(40, 1024),
        coreset_config=cfg.coreset_config,
    )
    extractor = PatchCoreFeatureExtractor(cfg.feature_config)
    model_cfg = cfg.build_model_config("bottle")

    # Category mismatch between memory bank and detector/config must fail explicitly
    with pytest.raises(ValueError, match="does not match"):
        PatchCoreDetector(
            category="cable",
            memory_bank=bank,
            feature_extractor=extractor,
            config=cfg.build_model_config("cable"),
            device="cpu",
        )

    detector = PatchCoreDetector(
        category="bottle",
        memory_bank=bank,
        feature_extractor=extractor,
        config=model_cfg,
        device="cpu",
    )
    assert isinstance(detector, BaseAnomalyDetector)

    with pytest.raises(FileNotFoundError):
        detector.predict(tmp_path / "does_not_exist.png")
    with pytest.raises(ValueError, match="empty"):
        detector.predict(np.empty((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="NaN or Inf"):
        detector.predict(np.full((64, 64, 3), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="Tensor image"):
        detector.predict(torch.randn(2, 3, 224, 224))
    with pytest.raises(ValueError, match="NaN or Inf"):
        bad_t = torch.zeros(3, 224, 224)
        bad_t[0, 0, 0] = float("inf")
        detector.predict(bad_t)
    with pytest.raises(TypeError, match="image must be"):
        detector.predict(12345)


def test_detector_train_val_calibration_save_load_cpu_roundtrip(tmp_path: Path) -> None:
    mini_root = _create_mini_mvtec_bottle(tmp_path / "mvtec")
    artifact_dir = tmp_path / "artifacts" / "patchcore" / "bottle"

    cfg = PatchCoreConfig(
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        batch_size=2,
        eval_batch_size=2,
        feature_config=PatchFeatureConfig(weights_name=None, layers=("layer2", "layer3")),
        coreset_config=CoresetConfig(coreset_ratio=0.25, seed=42, selection_device="cpu"),
        nn_config=NearestNeighborConfig(device="cpu", query_chunk_size=256, memory_chunk_size=256),
        scoring_config=ScoringConfig(
            scoring_method="reweighted_max_patch_distance",
            reweight_num_nn=9,
            gaussian_sigma=4.0,
        ),
        target_fpr=0.05,
        pixel_target_fpr=0.01,
    )

    torch.manual_seed(99)
    detector, summary = train_patchcore_category(
        category="bottle",
        cfg=cfg,
        dataset_root=mini_root,
        artifact_dir=artifact_dir,
        device="cpu",
        verbose=False,
    )

    assert (artifact_dir / "config.json").is_file()
    assert (artifact_dir / "memory_bank.pt").is_file()
    assert summary["num_train_images"] == 4
    assert summary["num_val_images"] == 1
    assert summary["image_threshold"] is not None
    assert summary["pixel_threshold"] is not None
    assert detector.memory_bank.selected_indices is not None

    # Validate non-normal sample rejection in calibration
    bad_val_batch = {
        "image": torch.randn(1, 3, 224, 224),
        "label": torch.tensor([1]),
        "category": ["bottle"],
        "original_size": torch.tensor([[120, 100]]),
    }
    with pytest.raises(ValueError, match="normal validation images only"):
        calibrate_thresholds_on_val(detector, [bad_val_batch])  # type: ignore[arg-type]

    # Validate val_ratio=0.0 disables threshold calibration without touching test
    with pytest.raises(ValueError, match="non-empty normal validation"):
        calibrate_thresholds_on_val(detector, None)

    reloaded = PatchCoreDetector.load(artifact_dir, device="cpu", map_location="cpu")
    assert reloaded.config.to_dict() == detector.config.to_dict()
    assert reloaded.memory_bank.metadata.to_dict() == detector.memory_bank.metadata.to_dict()
    assert torch.equal(reloaded.memory_bank.tensor, detector.memory_bank.tensor)

    # Prediction parity across Path, PIL, and numpy inputs at native (120, 100) resolution
    anom_path = mini_root / "bottle" / "test" / "broken_large" / "000.png"
    normal_path = mini_root / "bottle" / "test" / "good" / "000.png"

    pred_before = detector.predict(anom_path)
    pred_after = reloaded.predict(anom_path)
    pred_normal = reloaded.predict(normal_path)

    assert isinstance(pred_after, PredictionResult)
    assert pred_after.model_name == "patchcore"
    assert pred_after.category == "bottle"
    assert pred_after.anomaly_map.dtype == np.float32
    assert pred_after.anomaly_map.shape == (120, 100)
    assert pred_after.anomaly_map_size == (120, 100)
    assert pred_after.inference_time_ms >= 0.0
    assert pred_after.status == pred_before.status
    assert pred_after.anomaly_score == pytest.approx(pred_before.anomaly_score, rel=1e-5, abs=1e-6)
    assert np.allclose(pred_after.anomaly_map, pred_before.anomaly_map, rtol=1e-5, atol=1e-6)
    assert pred_after.anomaly_score > pred_normal.anomaly_score

    # Verify PIL Image and numpy ndarray inputs also match Path prediction
    with Image.open(anom_path) as pil_img:
        rgb_pil = pil_img.convert("RGB")
        pred_pil = reloaded.predict(rgb_pil)
        pred_np = reloaded.predict(np.asarray(rgb_pil))
    assert pred_pil.anomaly_score == pytest.approx(pred_after.anomaly_score, rel=1e-5, abs=1e-6)
    assert pred_np.anomaly_score == pytest.approx(pred_after.anomaly_score, rel=1e-5, abs=1e-6)


def test_corrupted_and_missing_artifact_rejection(tmp_path: Path) -> None:
    mini_root = _create_mini_mvtec_bottle(tmp_path / "mvtec")
    artifact_dir = tmp_path / "artifacts" / "bottle"

    cfg = PatchCoreConfig(
        feature_config=PatchFeatureConfig(weights_name=None),
        coreset_config=CoresetConfig(coreset_ratio=0.25, selection_device="cpu"),
        nn_config=NearestNeighborConfig(device="cpu"),
    )
    train_patchcore_category(
        category="bottle",
        cfg=cfg,
        dataset_root=mini_root,
        artifact_dir=artifact_dir,
        device="cpu",
        verbose=False,
    )

    # 1. Missing directory / files
    with pytest.raises(FileNotFoundError, match="config"):
        PatchCoreDetector.load(tmp_path / "missing_dir")

    # 2. Incompatible format/version
    ckpt = torch.load(artifact_dir / "memory_bank.pt", map_location="cpu", weights_only=True)
    bad_ver_dir = tmp_path / "bad_ver"
    bad_ver_dir.mkdir()
    (bad_ver_dir / "config.json").write_text(
        (artifact_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    bad_ckpt = dict(ckpt)
    bad_ckpt["format_version"] = PATCHCORE_FORMAT_VERSION + 99
    torch.save(bad_ckpt, bad_ver_dir / "memory_bank.pt")
    with pytest.raises(ValueError, match="Incompatible artifact format/version"):
        PatchCoreDetector.load(bad_ver_dir)

    # 3. Category mismatch between config.json and memory_bank.pt
    bad_cat_dir = tmp_path / "bad_cat"
    bad_cat_dir.mkdir()
    (bad_cat_dir / "config.json").write_text(
        (artifact_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    bad_cat = dict(ckpt)
    bad_cat["category"] = "cable"
    torch.save(bad_cat, bad_cat_dir / "memory_bank.pt")
    with pytest.raises(ValueError, match="Category mismatch"):
        PatchCoreDetector.load(bad_cat_dir)

    # 4. Non-finite corrupted memory_bank tensor
    bad_nan_dir = tmp_path / "bad_nan"
    bad_nan_dir.mkdir()
    (bad_nan_dir / "config.json").write_text(
        (artifact_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    bad_nan = dict(ckpt)
    corrupted_tensor = ckpt["memory_bank"].clone()
    corrupted_tensor[0, 0] = float("nan")
    bad_nan["memory_bank"] = corrupted_tensor
    torch.save(bad_nan, bad_nan_dir / "memory_bank.pt")
    with pytest.raises(ValueError, match="NaN or Inf"):
        PatchCoreDetector.load(bad_nan_dir)

    # 5. Missing memory_bank.pt
    missing_pt_dir = tmp_path / "missing_pt"
    missing_pt_dir.mkdir()
    (missing_pt_dir / "config.json").write_text(
        (artifact_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="memory_bank"):
        PatchCoreDetector.load(missing_pt_dir)


def test_detector_optional_cuda_cross_device_save_load(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for cross-device save/load test.")

    mini_root = _create_mini_mvtec_bottle(tmp_path / "mvtec")
    artifact_dir = tmp_path / "artifacts" / "bottle_cuda"

    cfg = PatchCoreConfig(
        feature_config=PatchFeatureConfig(weights_name=None),
        coreset_config=CoresetConfig(coreset_ratio=0.25, seed=42, selection_device="cuda"),
        nn_config=NearestNeighborConfig(device="cuda", keep_memory_on_cpu=True),
    )
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        detector_cuda, _ = train_patchcore_category(
            category="bottle",
            cfg=cfg,
            dataset_root=mini_root,
            artifact_dir=artifact_dir,
            device="cuda",
            verbose=False,
        )

        reloaded_cpu = PatchCoreDetector.load(artifact_dir, device="cpu", map_location="cpu")
        reloaded_cuda = PatchCoreDetector.load(artifact_dir, device="cuda", map_location="cpu")

        anom_path = mini_root / "bottle" / "test" / "broken_large" / "000.png"
        p_orig = detector_cuda.predict(anom_path)
        p_cpu = reloaded_cpu.predict(anom_path)
        p_cuda = reloaded_cuda.predict(anom_path)

        assert p_cuda.anomaly_score == pytest.approx(p_orig.anomaly_score, rel=1e-4, abs=1e-5)
        assert p_cpu.anomaly_score == pytest.approx(p_orig.anomaly_score, rel=1e-4, abs=1e-5)
        assert np.allclose(p_cuda.anomaly_map, p_cpu.anomaly_map, rtol=1e-4, atol=1e-5)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

