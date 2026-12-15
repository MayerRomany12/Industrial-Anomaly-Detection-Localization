#!/usr/bin/env python
"""Build comparison tables, charts, visual examples and a written summary from evaluate_models.py output.

    python scripts/make_report.py --results-dir /content/eval_results --repo-root /content/repo

Outputs (under <results-dir>/report/):
    tables/*.csv              per-category + macro tables, pivots, confusion matrices, failure cases
    charts/*.png              comparison charts
    visuals/*.png             original / GT mask / anomaly map / overlay examples + failure cases
    comparison_summary.md     data-driven written summary (no winner is assumed in advance)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

MODEL_ORDER = ["autoencoder", "padim", "patchcore", "efficientad"]
CORE = ["autoencoder", "padim", "patchcore"]
LABEL = {"autoencoder": "Autoencoder", "padim": "PaDiM", "patchcore": "PatchCore",
         "efficientad": "EfficientAD-M (extension)"}
SHORT = {"autoencoder": "Autoencoder", "padim": "PaDiM", "patchcore": "PatchCore", "efficientad": "EfficientAD-M*"}
# validated categorical slots 1-4 (see dataviz palette), fixed order = fixed entity colour
COLOR = {"autoencoder": "#257de0", "padim": "#f47230", "patchcore": "#00b894", "efficientad": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight",
})

METRIC_NAMES = {
    "image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "image_f1": "Image F1",
    "image_precision": "Image precision", "image_recall": "Image recall", "pixel_f1": "Pixel F1",
    "pixel_precision": "Pixel precision", "pixel_recall": "Pixel recall",
    "latency_wall_ms_mean": "Latency (ms / image)", "gpu_mem_peak_mb": "Peak GPU memory (MB)",
}
MACRO_KEYS = ["image_auroc", "pixel_auroc", "image_precision", "image_recall", "image_f1",
              "pixel_precision", "pixel_recall", "pixel_f1", "latency_wall_ms_mean",
              "latency_wall_ms_median", "latency_internal_ms_mean", "gpu_mem_loaded_mb",
              "gpu_mem_peak_mb", "cpu_rss_loaded_mb", "artifact_size_mb"]


# ----------------------------------------------------------------------------------- loading
def load_results(results_dir: Path):
    rows, per_img, run_info = [], [], {}
    for m in MODEL_ORDER:
        for f in sorted((results_dir / m / "category_json").glob("*.json")) if (results_dir / m).is_dir() else []:
            rows.append(json.loads(f.read_text()))
        for f in sorted((results_dir / m / "per_image").glob("*.csv")) if (results_dir / m).is_dir() else []:
            per_img.append(pd.read_csv(f))
        if (results_dir / m / "run_info.json").is_file():
            run_info[m] = json.loads((results_dir / m / "run_info.json").read_text())
    if not rows:
        raise SystemExit(f"No results found in {results_dir}. Run scripts/evaluate_models.py first.")
    df = pd.DataFrame(rows)
    df["category"] = pd.Categorical(df["category"], CATS, ordered=True)
    df["model"] = pd.Categorical(df["model"], MODEL_ORDER, ordered=True)
    return df.sort_values(["model", "category"]).reset_index(drop=True), pd.concat(per_img, ignore_index=True), run_info


def models_in(df) -> list[str]:
    return [m for m in MODEL_ORDER if m in set(df["model"].astype(str))]


def pct(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def md_table(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------------- tables
def build_tables(df, out: Path):
    t = out / "tables"; t.mkdir(parents=True, exist_ok=True)
    mods = models_in(df)
    keep = ["model", "category", "n_normal", "n_anomalous", *MACRO_KEYS, "tn", "fp", "fn", "tp",
            "image_threshold", "pixel_threshold", "threshold_source", "thr_recomputed_from_val", "thr_rel_diff",
            "scoring_method", "latency_wall_ms_p95"]
    df[[c for c in keep if c in df.columns]].to_csv(t / "category_metrics_all.csv", index=False)

    macro = df.groupby("model", observed=True)[MACRO_KEYS].mean().reindex(mods)
    macro["artifact_total_mb_15cat"] = df.groupby("model", observed=True)["artifact_size_mb"].sum().reindex(mods)
    macro["n_categories"] = df.groupby("model", observed=True)["category"].nunique().reindex(mods)
    macro.insert(0, "scope", ["core" if m in CORE else "extension" for m in mods])
    macro.to_csv(t / "macro_summary.csv")

    pivots = {}
    for k in ["image_auroc", "pixel_auroc", "image_precision", "image_recall", "image_f1", "pixel_f1",
              "latency_wall_ms_mean", "gpu_mem_peak_mb"]:
        pv = df.pivot(index="category", columns="model", values=k)[mods]
        pv.loc["MACRO AVG"] = pv.mean()
        pv.to_csv(t / f"pivot_{k}.csv"); pivots[k] = pv

    cm = df[["model", "category", "tn", "fp", "fn", "tp"]]
    cm.to_csv(t / "confusion_per_category.csv", index=False)
    cm.groupby("model", observed=True)[["tn", "fp", "fn", "tp"]].sum().reindex(mods).to_csv(
        t / "confusion_overall_pooled_counts.csv")

    win = []
    for c in CATS:
        sub = df[df["category"] == c]
        if sub.empty: continue
        r = {"category": c}
        for k in ["image_auroc", "pixel_auroc", "image_f1"]:
            r[f"best_{k}"] = str(sub.loc[sub[k].idxmax(), "model"])
        r["fastest"] = str(sub.loc[sub["latency_wall_ms_mean"].idxmin(), "model"])
        win.append(r)
    pd.DataFrame(win).to_csv(t / "winners_per_category.csv", index=False)
    return macro, pivots


def build_failure_table(df, per_img, out: Path):
    rows = []
    for (m, c), g in per_img.groupby(["model", "category"], observed=True):
        fn = g[(g.label == 1) & (g.pred == 0)]
        fp = g[(g.label == 0) & (g.pred == 1)]
        r = {"model": m, "category": c, "FN": len(fn), "FP": len(fp), "n_anom": int((g.label == 1).sum()),
             "n_norm": int((g.label == 0).sum())}
        if len(fn):
            r["FN_defect_types"] = ";".join(f"{k}:{v}" for k, v in fn["defect_type"].value_counts().items())
            w = fn.loc[fn["score"].idxmin()]; r["worst_FN_image"] = w["image_path"]; r["worst_FN_score"] = w["score"]
        if len(fp):
            w = fp.loc[fp["score"].idxmax()]; r["worst_FP_image"] = w["image_path"]; r["worst_FP_score"] = w["score"]
        rows.append(r)
    ft = pd.DataFrame(rows)
    ft.to_csv(out / "tables" / "failure_cases.csv", index=False)

    # per defect-type recall (image level) -> which defect types are missed
    dd = per_img[per_img.label == 1].groupby(["model", "category", "defect_type"], observed=True).agg(
        n=("pred", "size"), detected=("pred", "sum")).reset_index()
    dd["recall"] = dd["detected"] / dd["n"]
    dd.to_csv(out / "tables" / "recall_per_defect_type.csv", index=False)
    return ft, dd


# ----------------------------------------------------------------------------------- charts
def _label_bars(ax, bars, fmt, size=6.5, rot=90):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom",
                        fontsize=size, color=INK2, xytext=(0, 1.5), textcoords="offset points", rotation=rot)


def chart_macro(macro, out: Path):
    mods = list(macro.index)
    panels = [("image_auroc", "Image AUROC (macro, 15 cat.)", "{:.3f}", (0, 1.08)),
              ("pixel_auroc", "Pixel AUROC (macro)", "{:.3f}", (0, 1.08)),
              ("image_f1", "Image F1 @ val threshold (macro)", "{:.3f}", (0, 1.08)),
              ("pixel_f1", "Pixel F1 @ val threshold (macro)", "{:.3f}", (0, 1.08)),
              ("latency_wall_ms_mean", "Latency, ms / image (batch 1)", "{:.1f}", None),
              ("gpu_mem_peak_mb", "Peak GPU memory, MB", "{:.0f}", None)]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    for ax, (k, title, fmt, ylim) in zip(axes.ravel(), panels):
        bars = ax.bar(range(len(mods)), macro[k].values, color=[COLOR[m] for m in mods], width=0.62,
                      edgecolor="white", linewidth=1.5)
        _label_bars(ax, bars, fmt, 8, 0)
        ax.set_xticks(range(len(mods))); ax.set_xticklabels([SHORT[m] for m in mods], rotation=15, ha="right")
        ax.set_title(title, loc="left", fontsize=10, color=INK); ax.grid(axis="x", visible=False)
        if ylim: ax.set_ylim(*ylim)
        else: ax.set_ylim(0, max(np.nanmax(macro[k].values) * 1.18, 1.0))
    fig.suptitle("Overall comparison - macro average over the 15 MVTec AD categories (official test split)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "charts" / "01_macro_summary.png"); plt.close(fig)


def chart_grouped(pv, key, out: Path, fname, logy=False, ylim=(0, 1.1), fmt="{:.2f}"):
    mods = list(pv.columns)
    idx = [c for c in pv.index if c != "MACRO AVG"] + ["MACRO AVG"]
    x = np.arange(len(idx)); w = 0.8 / len(mods)
    fig, ax = plt.subplots(figsize=(14, 4.6))
    for i, m in enumerate(mods):
        bars = ax.bar(x + (i - (len(mods) - 1) / 2) * w, pv.loc[idx, m].values, w * 0.92, color=COLOR[m],
                      label=SHORT[m], edgecolor="white", linewidth=0.8)
        _label_bars(ax, bars, fmt, 5.5, 90)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("_", " ") for c in idx], rotation=30, ha="right")
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.axvline(len(idx) - 1.5, color=GRID, lw=1)
    if logy: ax.set_yscale("log")
    elif ylim: ax.set_ylim(*ylim)
    ax.set_ylabel(METRIC_NAMES.get(key, key)); ax.grid(axis="x", visible=False)
    ax.set_title(f"{METRIC_NAMES.get(key, key)} per category", loc="left", fontsize=11)
    ax.legend(ncol=len(mods), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout(); fig.savefig(out / "charts" / fname); plt.close(fig)


def chart_tradeoff(macro, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k, ttl in zip(axes, ["image_auroc", "pixel_auroc"], ["Image AUROC", "Pixel AUROC"]):
        for m in macro.index:
            ax.scatter(macro.loc[m, "latency_wall_ms_mean"], macro.loc[m, k], s=90, color=COLOR[m],
                       edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(SHORT[m], (macro.loc[m, "latency_wall_ms_mean"], macro.loc[m, k]), xytext=(7, 5),
                        textcoords="offset points", fontsize=9, color=INK)
        ax.set_xscale("log"); ax.set_xlabel("Latency, ms / image (log scale, batch 1)"); ax.set_ylabel(ttl + " (macro)")
        ax.set_title(f"{ttl} vs. inference time", loc="left", fontsize=10)
        lo = np.nanmin(macro[k]); ax.set_ylim(max(0, lo - 0.08), min(1.02, np.nanmax(macro[k]) + 0.06))
    fig.tight_layout(); fig.savefig(out / "charts" / "06_accuracy_vs_latency.png"); plt.close(fig)


def chart_heatmap(pv, key, out: Path, fname):
    data = pv.drop(index="MACRO AVG").T
    fig, ax = plt.subplots(figsize=(13, 2.2 + 0.45 * len(data)))
    im = ax.imshow(data.values.astype(float), cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(data.shape[1])); ax.set_xticklabels([c.replace("_", " ") for c in data.columns], rotation=30, ha="right")
    ax.set_yticks(range(data.shape[0])); ax.set_yticklabels([SHORT[m] for m in data.index]); ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.78 else INK)
    ax.set_title(f"{METRIC_NAMES[key]} - model x category (darker = better, scale 0.4-1.0)", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); fig.tight_layout()
    fig.savefig(out / "charts" / fname); plt.close(fig)


def _cm_ax(ax, tn, fp, fn, tp, title):
    mat = np.array([[tn, fp], [fn, tp]])
    ax.imshow(mat / max(mat.sum(1, keepdims=True).max(), 1) * 0 + (mat / np.maximum(mat.sum(1, keepdims=True), 1)),
              cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = mat[i, j] / max(mat[i].sum(), 1)
            ax.text(j, i, f"{mat[i, j]}", ha="center", va="center", fontsize=10,
                    color="white" if frac > 0.5 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Anomaly"], fontsize=7)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Anomaly"], fontsize=7)
    ax.set_xlabel("Predicted", fontsize=7); ax.set_ylabel("True", fontsize=7)
    ax.set_title(title, fontsize=8, loc="left"); ax.grid(False)


def chart_confusion(df, out: Path):
    mods = models_in(df)
    fig, axes = plt.subplots(1, len(mods), figsize=(3.6 * len(mods), 3.6))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, mods):
        s = df[df["model"] == m][["tn", "fp", "fn", "tp"]].sum()
        _cm_ax(ax, int(s.tn), int(s.fp), int(s.fn), int(s.tp), SHORT[m])
    fig.suptitle("Image-level confusion matrices at the validation-selected threshold "
                 "(counts pooled over 15 categories; colour = row-normalised)", x=0.01, y=0.995, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / "charts" / "07_confusion_overall.png"); plt.close(fig)
    for m in mods:
        sub = df[df["model"] == m].set_index("category")
        fig, axes = plt.subplots(3, 5, figsize=(13, 8.2))
        for ax, c in zip(axes.ravel(), CATS):
            if c in sub.index:
                r = sub.loc[c]; _cm_ax(ax, int(r.tn), int(r.fp), int(r.fn), int(r.tp), c.replace("_", " "))
            else: ax.axis("off")
        fig.suptitle(f"{LABEL[m]} - image-level confusion matrix per category", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(); fig.savefig(out / "charts" / f"08_confusion_{m}_per_category.png"); plt.close(fig)


# ----------------------------------------------------------------------------------- visuals
def _load_rgb(path, size=256):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))


def _load_mask(path, size=256):
    if not isinstance(path, str) or not path:
        return np.zeros((size, size), bool)
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.NEAREST)) > 0


def _overlay(img, amap, vmin, vmax, alpha=0.5):
    norm = np.clip((amap.astype(np.float32) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    heat = (plt.get_cmap("magma")(norm)[..., :3] * 255).astype(np.uint8)
    return ((1 - alpha) * img + alpha * heat).astype(np.uint8), norm


def _map_range(npz):
    allv = np.concatenate([npz[k].astype(np.float32).ravel() for k in npz.files])
    return float(np.percentile(allv, 1)), float(np.percentile(allv, 99.7))


def _sample_row(per_img, model, cat, tag):
    g = per_img[(per_img.model == model) & (per_img.category == cat)]
    g = g[g["sample_tag"].fillna("").astype(str).apply(lambda s: tag in s.split(";"))]
    return None if g.empty else g.iloc[0]


def visuals_compare(results_dir, df, per_img, out: Path):
    vd = out / "visuals"; vd.mkdir(parents=True, exist_ok=True)
    mods = models_in(df)
    tags = ["normal_0", "anomaly_0", "anomaly_1"]
    for cat in CATS:
        npzs = {m: np.load(results_dir / m / "samples" / f"{cat}.npz") for m in mods
                if (results_dir / m / "samples" / f"{cat}.npz").is_file()}
        if not npzs: continue
        rngs = {m: _map_range(z) for m, z in npzs.items()}
        ms = list(npzs)
        fig, axes = plt.subplots(len(tags), 2 + 2 * len(ms), figsize=(1.9 * (2 + 2 * len(ms)), 2.1 * len(tags) + 0.6))
        for r, tag in enumerate(tags):
            ref = _sample_row(per_img, ms[0], cat, tag)
            if ref is None or tag not in npzs[ms[0]].files:
                for a in axes[r]: a.axis("off")
                continue
            img = _load_rgb(ref["image_path"]); gt = _load_mask(ref["mask_path"])
            axes[r, 0].imshow(img); axes[r, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            if r == 0:
                axes[r, 0].set_title("Original", fontsize=8); axes[r, 1].set_title("Ground truth", fontsize=8)
            axes[r, 0].set_ylabel(f"{tag.replace('_', ' ')}\n{ref['defect_type']}", fontsize=7)
            for j, m in enumerate(ms):
                amap = npzs[m][tag].astype(np.float32); vmin, vmax = rngs[m]
                ov, norm = _overlay(img, amap, vmin, vmax)
                srow = _sample_row(per_img, m, cat, tag)
                axes[r, 2 + 2 * j].imshow(norm, cmap="magma", vmin=0, vmax=1); axes[r, 3 + 2 * j].imshow(ov)
                if r == 0:
                    axes[r, 2 + 2 * j].set_title(f"{SHORT[m]}\nanomaly map", fontsize=8)
                    axes[r, 3 + 2 * j].set_title(f"{SHORT[m]}\noverlay", fontsize=8)
                if srow is not None:
                    axes[r, 3 + 2 * j].set_xlabel(f"score {srow['score']:.3g} -> {'Anomaly' if srow['pred'] else 'Normal'}", fontsize=6.5)
        for a in axes.ravel():
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values(): s.set_visible(False)
        fig.suptitle(f"{cat} - same test images for every model (map colour scale fixed per model & category)",
                     x=0.01, y=0.995, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(vd / f"compare_{cat}.png"); plt.close(fig)


def visuals_failures(results_dir, df, per_img, out: Path, n_cats=4):
    vd = out / "visuals"; vd.mkdir(parents=True, exist_ok=True)
    for m in models_in(df):
        worst = df[df.model == m].nsmallest(n_cats, "image_auroc")["category"].astype(str).tolist()
        rows = []
        for c in worst:
            for tag, nm in [("worst_FN", "missed defect (lowest-scored anomaly)"), ("worst_FP", "false alarm (highest-scored normal)")]:
                row = _sample_row(per_img, m, c, tag)
                if row is not None: rows.append((c, tag, nm, row))
        if not rows: continue
        fig, axes = plt.subplots(len(rows), 4, figsize=(8.4, 2.1 * len(rows) + 0.5))
        axes = np.atleast_2d(axes)
        for i, (c, tag, nm, row) in enumerate(rows):
            z = np.load(results_dir / m / "samples" / f"{c}.npz"); vmin, vmax = _map_range(z)
            img = _load_rgb(row["image_path"]); gt = _load_mask(row["mask_path"]); amap = z[tag].astype(np.float32)
            ov, norm = _overlay(img, amap, vmin, vmax)
            for a, im, kw in zip(axes[i], [img, gt, norm, ov], [{}, dict(cmap="gray"), dict(cmap="magma", vmin=0, vmax=1), {}]):
                a.imshow(im, **kw); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            axes[i, 0].set_ylabel(f"{c}\n{row['defect_type']}", fontsize=7)
            axes[i, 3].set_xlabel(f"{nm}\nscore {row['score']:.3g} | threshold {df[(df.model==m)&(df.category==c)]['image_threshold'].iloc[0]:.3g}", fontsize=6.5)
        for j, t in enumerate(["Original", "Ground truth", "Anomaly map", "Overlay"]):
            axes[0, j].set_title(t, fontsize=8)
        fig.suptitle(f"{LABEL[m]} - failure cases in its {n_cats} weakest categories (by image AUROC)", x=0.01, y=0.995, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(vd / f"failures_{m}.png"); plt.close(fig)


# ----------------------------------------------------------------------------------- sanity
def sanity_vs_team(repo_root: Path, df, out: Path):
    rows = []
    for m in models_in(df):
        f = repo_root / "results" / m / "metrics_summary.csv"
        if not f.is_file(): continue
        ref = pd.read_csv(f)
        cols = {c.lower().replace(" ", "_"): c for c in ref.columns}
        cc = next((cols[k] for k in cols if k in ("category",)), None)
        for key in ["image_auroc", "pixel_auroc"]:
            col = next((cols[k] for k in cols if k.startswith(key)), None)
            if cc is None or col is None: continue
            r = ref[[cc, col]].rename(columns={cc: "category", col: "team"})
            r["category"] = r["category"].astype(str)
            r = r[r["category"].isin(CATS)]
            r["team"] = pd.to_numeric(r["team"], errors="coerce")
            if r["team"].max() > 1.5: r["team"] = r["team"] / 100
            mine = df[df.model == m][["category", key]].copy(); mine["category"] = mine["category"].astype(str)
            mg = r.merge(mine, on="category")
            if mg.empty: continue
            rows.append({"model": m, "metric": key, "team_macro": mg["team"].mean(), "ours_macro": mg[key].mean(),
                         "macro_abs_diff": abs(mg["team"].mean() - mg[key].mean()),
                         "max_category_abs_diff": (mg["team"] - mg[key]).abs().max()})
    res = pd.DataFrame(rows)
    res.to_csv(out / "tables" / "sanity_vs_team_results.csv", index=False)
    return res


# ----------------------------------------------------------------------------------- summary
def write_summary(df, macro, pivots, ft, dd, sanity, run_info, out: Path):
    mods = list(macro.index); core = [m for m in mods if m in CORE]
    hw = next(iter(run_info.values()), {})
    first = df[df.model == mods[0]]
    n_norm, n_anom = int(first.n_normal.sum()), int(first.n_anomalous.sum())
    L = []
    L.append("# Evaluation & Comparison Summary\n")
    L.append("## 1. Protocol\n")
    L.append(f"- Models: {', '.join(LABEL[m] for m in mods)}. All 15 MVTec AD categories, official `test` split "
             f"({n_norm:,} normal + {n_anom:,} anomalous test images), one model per (model, category).")
    L.append("- Every model is reloaded from its saved artifacts via the shared `BaseAnomalyDetector.load()/predict()` "
             "contract and scored by the **same** evaluation code (`src/evaluation/metrics.py`).")
    L.append("- **Image AUROC**: scalar `anomaly_score` vs. image label. **Pixel AUROC**: anomaly map aligned to the native "
             "ground-truth resolution vs. GT mask, over all test pixels of a category (histogram-based, 131k bins; "
             "verified against scikit-learn). Overall numbers are the **macro average** (unweighted mean of the 15 categories).")
    L.append("- **Thresholds**: operating thresholds come from each model's normal-only validation calibration "
             "(`T = Q_(1-target_fpr)` of normal validation scores; image `target_fpr=0.05`, pixel `target_fpr=0.01`), "
             "frozen before testing. The image threshold was re-computed from fresh validation predictions as a cross-check "
             f"(max relative difference to stored: {df['thr_rel_diff'].max():.2e}). The test set was never used to select a threshold.")
    L.append("- Precision / Recall / F1 / confusion matrices are image-level at that fixed threshold; pixel P/R/F1 use the pixel threshold.")
    if hw:
        L.append(f"- Timing hardware: `{hw.get('gpu_name') or hw.get('device')}`, torch {hw.get('torch')}, batch size 1, "
                 f"{hw.get('warmup_images')} warm-up images excluded. Latency = wall-clock of `predict(image_path)` "
                 "(decode + preprocessing + forward + map alignment + host copy). Memory: see `run_info.json` for the exact method.\n")
    L.append("\n## 2. Overall results (macro average over 15 categories)\n")
    show = macro[["image_auroc", "pixel_auroc", "image_precision", "image_recall", "image_f1", "pixel_f1",
                  "latency_wall_ms_mean", "gpu_mem_peak_mb", "artifact_total_mb_15cat"]].copy()
    show.index = [LABEL[m] for m in show.index]
    show.columns = ["Image AUROC", "Pixel AUROC", "Image P", "Image R", "Image F1", "Pixel F1",
                    "Latency ms", "Peak GPU MB", "Artifacts MB (15 cat.)"]
    L.append(md_table(show.reset_index().rename(columns={"index": "Model"}), "{:.3f}") + "\n")
    L.append("`*` EfficientAD-M is an optional extension and not part of the three required models.\n")

    def best(metric, among, higher=True):
        s = macro.loc[among, metric]; m = s.idxmax() if higher else s.idxmin(); return m, s[m]

    L.append("\n## 3. Best model by measured result\n")
    for scope_name, among in [("Required models (Autoencoder, PaDiM, PatchCore)", core), ("All models incl. extension", mods)]:
        if scope_name.startswith("All") and set(among) == set(core): continue
        L.append(f"**{scope_name}**\n")
        for k, hi in [("image_auroc", True), ("pixel_auroc", True), ("image_f1", True), ("pixel_f1", True),
                      ("latency_wall_ms_mean", False), ("gpu_mem_peak_mb", False)]:
            m, v = best(k, among, hi)
            unit = "" if "auroc" in k or "f1" in k else (" ms" if "latency" in k else " MB")
            L.append(f"- {METRIC_NAMES[k]}: **{LABEL[m]}** ({v:.3f}{unit})")
        L.append("")
    L.append("Per-category wins among all evaluated models (exact ties are credited to the first-listed model):\n")
    wins = pd.read_csv(out / "tables" / "winners_per_category.csv")
    wc = pd.DataFrame({"Image AUROC wins": wins["best_image_auroc"].value_counts(),
                       "Pixel AUROC wins": wins["best_pixel_auroc"].value_counts(),
                       "Image F1 wins": wins["best_image_f1"].value_counts()}).fillna(0).astype(int)
    wc = wc.reindex(mods).fillna(0).astype(int); wc.index = [LABEL[m] for m in wc.index]
    L.append(md_table(wc.reset_index().rename(columns={"index": "Model"})) + "\n")

    L.append("\n## 4. Category-level strengths, weaknesses and failure cases\n")
    for m in mods:
        sub = df[df.model == m].sort_values("image_auroc")
        w3 = ", ".join(f"{c} ({v:.3f})" for c, v in zip(sub.category.head(3), sub.image_auroc.head(3)))
        b3 = ", ".join(f"{c} ({v:.3f})" for c, v in zip(sub.category.tail(3)[::-1], sub.image_auroc.tail(3)[::-1]))
        sp = df[df.model == m].sort_values("pixel_auroc")
        wp = ", ".join(f"{c} ({v:.3f})" for c, v in zip(sp.category.head(3), sp.pixel_auroc.head(3)))
        f = ft[ft.model == m]
        L.append(f"**{LABEL[m]}**\n- Strongest (image AUROC): {b3}\n- Weakest (image AUROC): {w3}\n"
                 f"- Weakest pixel localisation (pixel AUROC): {wp}\n"
                 f"- At the operating threshold: {int(f.FN.sum())} missed anomalies (FN) and {int(f.FP.sum())} false alarms (FP) "
                 f"out of {int(f.n_anom.sum())} anomalous / {int(f.n_norm.sum())} normal test images.")
        ddm = dd[dd.model == m].sort_values("recall").head(3)
        if len(ddm):
            L.append("- Hardest defect types (lowest image recall): " + ", ".join(
                f"{r.category}/{r.defect_type} ({r.recall:.0%}, n={r.n})" for r in ddm.itertuples()))
        L.append("")
    L.append("See `visuals/failures_<model>.png` and `tables/failure_cases.csv` for concrete missed defects / false alarms.\n")

    L.append("\n## 5. Performance trade-offs\n")
    for m in mods:
        r = macro.loc[m]
        L.append(f"- **{LABEL[m]}**: Image AUROC {r.image_auroc:.3f}, Pixel AUROC {r.pixel_auroc:.3f}; "
                 f"{r.latency_wall_ms_mean:.1f} ms/image; peak GPU {r.gpu_mem_peak_mb:.0f} MB; "
                 f"artifact size {r.artifact_total_mb_15cat:.0f} MB for 15 categories.")
    fast = macro["latency_wall_ms_mean"].idxmin(); slow = macro["latency_wall_ms_mean"].idxmax()
    L.append(f"\n{LABEL[slow]} is {macro.loc[slow, 'latency_wall_ms_mean'] / macro.loc[fast, 'latency_wall_ms_mean']:.1f}x slower "
             f"than {LABEL[fast]} in this setup. Compare accuracy gains against this cost (`charts/06_accuracy_vs_latency.png`).\n")
    L.append("\n## 6. Caveats\n")
    L.append("- Pixel precision / recall / F1 use a pixel threshold calibrated on **normal-only** validation maps (controls false "
             "positives on normal pixels; it does not optimise defect separation), so pixel precision is typically low and recall high. "
             "Pixel AUROC is the threshold-free localisation metric.")
    L.append("- Image thresholds likewise target a nominal 5% false-positive rate on normal validation images; "
             "with few validation images (60-391 train images split 80/20) the realised FPR on test can differ.")
    L.append("- Latency / memory depend on the hardware and implementation; all models were timed here on the same device with the same protocol, "
             "so they are comparable with each other but not with the (different-GPU) numbers in the model READMEs. "
             "PatchCore keeps its memory bank on CPU and streams it to the GPU, which affects both its latency and GPU-memory figures.")
    if sanity is not None and len(sanity):
        L.append("\n## 7. Consistency check against the teammates' reported results\n")
        L.append(md_table(sanity.round(4)) + "\n")
    (out / "comparison_summary.md").write_text("\n".join(L))


# ----------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--repo-root", default=None, help="repo root (for the consistency check vs results/*/metrics_summary.csv)")
    a = ap.parse_args(argv)
    rd = Path(a.results_dir); out = rd / "report"
    for d in ("tables", "charts", "visuals"): (out / d).mkdir(parents=True, exist_ok=True)

    df, per_img, run_info = load_results(rd)
    macro, pivots = build_tables(df, out)
    ft, dd = build_failure_table(df, per_img, out)

    chart_macro(macro, out)
    chart_grouped(pivots["image_auroc"], "image_auroc", out, "02_per_category_image_auroc.png")
    chart_grouped(pivots["pixel_auroc"], "pixel_auroc", out, "03_per_category_pixel_auroc.png")
    chart_grouped(pivots["image_f1"], "image_f1", out, "04_per_category_image_f1.png")
    chart_grouped(pivots["latency_wall_ms_mean"], "latency_wall_ms_mean", out, "05_per_category_latency.png",
                  logy=True, fmt="{:.0f}")
    chart_tradeoff(macro, out)
    chart_heatmap(pivots["image_auroc"], "image_auroc", out, "09_heatmap_image_auroc.png")
    chart_heatmap(pivots["pixel_auroc"], "pixel_auroc", out, "10_heatmap_pixel_auroc.png")
    chart_confusion(df, out)
    visuals_compare(rd, df, per_img, out)
    visuals_failures(rd, df, per_img, out)
    sanity = sanity_vs_team(Path(a.repo_root), df, out) if a.repo_root else None
    write_summary(df, macro, pivots, ft, dd, sanity, run_info, out)

    pd.set_option("display.width", 200)
    print(macro[["image_auroc", "pixel_auroc", "image_f1", "pixel_f1", "latency_wall_ms_mean", "gpu_mem_peak_mb"]].round(4))
    if sanity is not None and len(sanity): print("\nconsistency vs team results:\n", sanity.round(4))
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
