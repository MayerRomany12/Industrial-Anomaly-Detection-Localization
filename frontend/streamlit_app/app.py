"""Clean Industrial QA Streamlit Client for Industrial Anomaly Detection & Localization.

Pure HTTP client talking exclusively to the FastAPI backend (zero PyTorch or model imports).
Run with:
    streamlit run frontend/streamlit_app/app.py
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

def _resolve_default_api_url() -> str:
    env_url = os.environ.get("API_BASE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    try:
        sec_url = str(st.secrets.get("API_BASE_URL", "")).strip()
        if sec_url:
            return sec_url.rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:8000"


DEFAULT_API_URL = _resolve_default_api_url()

st.set_page_config(
    page_title="Qualora · Industrial Optical QC",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Clean Dark Midnight Industrial QC Styling (Sentinex-inspired, zero clutter)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @keyframes pulseDot {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.45; }
    }
    .stApp {
        background-color: #111214;
        color: #eceef1;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    .qa-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 0 1.25rem 0;
        border-bottom: 1px solid #282c32;
        margin-bottom: 1.25rem;
    }
    .qa-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #eceef1;
        letter-spacing: 0.02em;
        margin: 0;
    }
    .qa-subtitle {
        font-size: 0.88rem;
        color: #9aa1ab;
        margin: 0.15rem 0 0 0;
    }
    .qa-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.32rem 0.75rem;
        border-radius: 5px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #373c44;
        background: #181a1e;
        color: #9aa1ab;
    }
    .qa-pill-online {
        background: rgba(34, 160, 107, 0.13);
        border-color: rgba(34, 160, 107, 0.36);
        color: #36b37e;
    }
    .qa-pill-offline {
        background: rgba(222, 53, 11, 0.14);
        border-color: rgba(222, 53, 11, 0.36);
        color: #f0522c;
    }
    .qa-card {
        background: #181a1e;
        border: 1px solid #282c32;
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .verdict-pass {
        background: rgba(34, 160, 107, 0.12);
        border: 1px solid rgba(34, 160, 107, 0.35);
        border-left: 4px solid #22a06b;
        border-radius: 7px;
        padding: 0.95rem 1.2rem;
        color: #6ee7b7;
        margin-bottom: 1rem;
    }
    .verdict-reject {
        background: rgba(222, 53, 11, 0.14);
        border: 1px solid rgba(222, 53, 11, 0.36);
        border-left: 4px solid #de350b;
        border-radius: 7px;
        padding: 0.95rem 1.2rem;
        color: #f5927c;
        margin-bottom: 1rem;
    }
    .verdict-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #eceef1;
        margin: 0;
    }
    .verdict-meta {
        font-size: 0.84rem;
        color: #9aa1ab;
        margin-top: 0.2rem;
    }
    .advisor-card {
        background: #181a1e;
        border: 1px solid #282c32;
        border-top: 2px solid #3b82f6;
        border-radius: 8px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .advisor-usecase {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #60a5fa;
        margin-bottom: 0.35rem;
    }
    .advisor-model {
        font-size: 1.1rem;
        font-weight: 700;
        color: #eceef1;
        margin-bottom: 0.3rem;
    }
    .advisor-metric {
        font-size: 0.78rem;
        font-weight: 600;
        color: #36b37e;
        background: rgba(34, 160, 107, 0.12);
        border: 1px solid rgba(34, 160, 107, 0.3);
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 0.55rem;
    }
    .advisor-desc {
        font-size: 0.82rem;
        color: #9aa1ab;
        line-height: 1.48;
    }
    div[data-testid="stMetric"] {
        background: #181a1e;
        border: 1px solid #282c32;
        border-radius: 8px;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API Helper Functions (Zero ML / PyTorch Imports)
# ---------------------------------------------------------------------------
def api_url(path: str) -> str:
    base = st.session_state.get("api_base_url", DEFAULT_API_URL).rstrip("/")
    return f"{base}{path}"


@st.cache_data(ttl=15, show_spinner=False)
def fetch_json(url: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code != 200:
            detail = _extract_error(resp)
            return None, f"HTTP {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def _extract_error(resp: requests.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict) and "detail" in body:
            return str(body["detail"])
    except ValueError:
        pass
    return resp.text[:300] or resp.reason


def decode_data_uri_bytes(data_uri: str) -> bytes:
    if "," in data_uri:
        return base64.b64decode(data_uri.split(",", 1)[1])
    return base64.b64decode(data_uri)


def render_score_gauge(score: float, threshold: float | None, status: str) -> go.Figure:
    """Clean, minimal horizontal bar comparing anomaly score against operating threshold."""
    thr = threshold if (threshold is not None and threshold > 0) else max(score * 1.2, 1.0)
    upper = max(score * 1.25, thr * 1.8, 1e-3)
    bar_color = "#dc2626" if status == "Anomaly" else "#059669"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[score],
            y=["Score"],
            orientation="h",
            marker=dict(color=bar_color, line=dict(width=0)),
            width=0.45,
            hovertemplate=f"Anomaly Score: {score:.4f}<extra></extra>",
        )
    )
    if threshold is not None:
        fig.add_vline(
            x=threshold,
            line_width=2.5,
            line_dash="dash",
            line_color="#f8fafc",
            annotation_text=f"Threshold ({threshold:.4f})",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#e2e8f0"),
        )
    fig.update_layout(
        height=92,
        margin=dict(l=8, r=16, t=26, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0b1120",
        font=dict(color="#94a3b8"),
        xaxis=dict(range=[0, upper], showgrid=True, gridcolor="rgba(148,163,184,0.14)", zeroline=False),
        yaxis=dict(showticklabels=False),
        showlegend=False,
    )
    return fig


def push_history(result: dict[str, Any]) -> None:
    history = st.session_state.setdefault("inspection_history", [])
    history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "filename": result.get("filename", "image"),
            "category": result.get("category", "-"),
            "model": result.get("model_display_name", result.get("model_name", "-")),
            "status": result.get("status", "-"),
            "score": result.get("anomaly_score"),
            "threshold": result.get("image_threshold"),
            "defect_area_pct": result.get("defect_area_percent", 0.0),
            "latency_ms": result.get("inference_time_ms"),
        },
    )
    st.session_state["inspection_history"] = history[:25]


# ---------------------------------------------------------------------------
# Sidebar (Collapsed by default — only API connection settings)
# ---------------------------------------------------------------------------
if "api_base_url" not in st.session_state:
    st.session_state["api_base_url"] = DEFAULT_API_URL

with st.sidebar:
    st.subheader("Backend Connection")
    new_url = st.text_input("FastAPI Base URL", value=st.session_state["api_base_url"])
    if new_url.strip() != st.session_state["api_base_url"]:
        st.session_state["api_base_url"] = new_url.strip().rstrip("/")
        fetch_json.clear()
        st.rerun()
    if st.button("Refresh Backend Status", use_container_width=True):
        fetch_json.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Fetch System Metadata
# ---------------------------------------------------------------------------
health_data, health_err = fetch_json(api_url("/api/health"))
models_data, _ = fetch_json(api_url("/api/models")) if health_data else (None, None)
cats_data, _ = fetch_json(api_url("/api/categories")) if health_data else (None, None)

# Header Bar
if health_data:
    device_label = health_data.get("gpu_name") or str(health_data.get("device", "cpu")).upper()
    pill_html = (
        f'<span class="qa-pill qa-pill-online">● API Online · {device_label} · '
        f'{health_data.get("available_models_count", 0)}/4 Models Ready</span>'
    )
else:
    pill_html = '<span class="qa-pill qa-pill-offline">● Backend Offline</span>'

st.markdown(
    f"""
    <div class="qa-header">
        <div>
            <div class="qa-title">Qualora · Visual Quality Inspection</div>
            <div class="qa-subtitle">Built by Team Qualora: Mayer · Menna · Sedeq · Galal · Areej · Magy</div>
        </div>
        <div>{pill_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not health_data:
    st.error(
        f"Cannot connect to the FastAPI backend at `{st.session_state['api_base_url']}` "
        f"(`{health_err}`)."
    )
    c_in, c_btn = st.columns([3, 1])
    with c_in:
        inline_url = st.text_input(
            "Paste your running FastAPI or Cloudflare Tunnel HTTPS URL",
            value=st.session_state["api_base_url"],
            placeholder="https://xxxx.trycloudflare.com",
        )
    with c_btn:
        st.write("")
        st.write("")
        if st.button("Connect", type="primary", use_container_width=True):
            st.session_state["api_base_url"] = inline_url.strip().rstrip("/")
            fetch_json.clear()
            st.rerun()
    st.stop()

models_list: list[dict[str, Any]] = (models_data or {}).get("models", [])
categories_list: list[dict[str, Any]] = (cats_data or {}).get("categories", [])
model_by_name = {m["name"]: m for m in models_list}
cat_names = [c["name"] for c in categories_list] or ["bottle"]
default_model = (models_data or {}).get("default_model", "efficientad")
model_names = [m["name"] for m in models_list] or ["efficientad"]

tab_inspect, tab_batch, tab_compare, tab_benchmark = st.tabs(
    ["Inspect", "Batch QA", "Compare Models", "Benchmark & Advisor"]
)


# ===========================================================================
# TAB 1: SINGLE IMAGE INSPECTOR
# ===========================================================================
with tab_inspect:
    col_ctrl, col_main = st.columns([1.0, 2.35], gap="large")

    with col_ctrl:
        st.markdown("#### Inspection Setup")
        selected_cat = st.selectbox(
            "Product Category",
            options=cat_names,
            format_func=lambda c: c.replace("_", " ").title(),
            key="inspect_cat",
        )
        selected_model = st.selectbox(
            "Detection Model",
            options=model_names,
            index=model_names.index(default_model) if default_model in model_names else 0,
            format_func=lambda m: (
                f"{model_by_name[m]['display_name']} "
                f"({'Ready' if selected_cat in model_by_name[m]['available_categories'] else 'Weights Needed'})"
            ),
            key="inspect_model",
        )

        m_info = model_by_name.get(selected_model, {})
        cat_ready = selected_cat in m_info.get("available_categories", [])
        if not cat_ready:
            st.warning(
                f"No local checkpoint for **{m_info.get('display_name', selected_model)}** on "
                f"**{selected_cat}**. Place `config.json` + `{m_info.get('artifact_file', 'checkpoint.pt')}` "
                f"in `artifacts/{selected_model}/{selected_cat}/`."
            )

        input_source = st.radio(
            "Image Source",
            options=["Upload Image", "Quick Test Sample"],
            horizontal=True,
            key="inspect_source",
        )

        uploaded_file = None
        selected_sample_id: str | None = None
        include_gt = True

        if input_source == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload product image (PNG, JPG, BMP, TIFF)",
                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
                key="inspect_upload",
            )
            if uploaded_file is not None:
                st.image(uploaded_file, caption=uploaded_file.name, use_container_width=True)
        else:
            samples_resp, samples_err = fetch_json(
                api_url(f"/api/samples?category={selected_cat}&max_per_defect=2")
            )
            samples = (samples_resp or {}).get("samples", [])
            if samples_err:
                st.warning(f"Could not load demo samples: {samples_err}")
            elif not samples:
                st.info("Local MVTec test images not found (`MVTEC_ROOT`). Use Upload Image instead.")
            else:
                sample_labels = {
                    s["sample_id"]: (
                        f"{'🟢 Normal' if not s['is_anomalous'] else '🔴 ' + s['defect_type'].replace('_', ' ').title()} · {s['filename']}"
                    )
                    for s in samples
                }
                selected_sample_id = st.selectbox(
                    "Unseen Official Test Image",
                    options=[s["sample_id"] for s in samples],
                    format_func=lambda sid: sample_labels[sid],
                    key="inspect_sample_select",
                )
                chosen_sample = next((s for s in samples if s["sample_id"] == selected_sample_id), None)
                if chosen_sample:
                    st.image(
                        decode_data_uri_bytes(chosen_sample["thumbnail_png"]),
                        caption=f"Unseen test sample ({chosen_sample['defect_type']})",
                        width=180,
                    )
                include_gt = st.toggle(
                    "Show Ground Truth verification",
                    value=True,
                    help="Compare prediction against the official MVTec test label & ground-truth mask.",
                )

        with st.expander("Display Settings", expanded=False):
            colormap = st.selectbox("Heatmap Colormap", ["turbo", "jet", "inferno", "magma"], index=0)
            overlay_alpha = st.slider("Overlay Opacity", 0.0, 1.0, 0.48, 0.04)
            draw_boxes = st.checkbox("Draw Defect Bounding Boxes", value=True)

        can_run = (input_source == "Upload Image" and uploaded_file is not None) or (
            input_source == "Quick Test Sample" and selected_sample_id is not None
        )
        run_clicked = st.button(
            "Run Inspection",
            type="primary",
            use_container_width=True,
            disabled=not can_run,
        )

        if run_clicked:
            with st.spinner("Running anomaly detection..."):
                try:
                    if input_source == "Upload Image" and uploaded_file is not None:
                        resp = requests.post(
                            api_url("/api/predict"),
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type or "application/octet-stream",
                                )
                            },
                            data={
                                "model": selected_model,
                                "category": selected_cat,
                                "colormap": colormap,
                                "overlay_alpha": str(overlay_alpha),
                                "draw_boxes": str(draw_boxes).lower(),
                            },
                            timeout=60,
                        )
                    else:
                        resp = requests.post(
                            api_url("/api/samples/predict"),
                            json={
                                "sample_id": selected_sample_id,
                                "model": selected_model,
                                "colormap": colormap,
                                "overlay_alpha": overlay_alpha,
                                "draw_boxes": draw_boxes,
                                "include_ground_truth": include_gt,
                            },
                            timeout=60,
                        )

                    if resp.status_code == 200:
                        res_data = resp.json()
                        st.session_state["last_prediction"] = res_data
                        st.session_state["last_error"] = None
                        push_history(res_data)
                    else:
                        st.session_state["last_error"] = f"HTTP {resp.status_code}: {_extract_error(resp)}"
                except requests.RequestException as exc:
                    st.session_state["last_error"] = f"Request failed: {exc}"

    with col_main:
        if st.session_state.get("last_error"):
            st.error(st.session_state["last_error"])

        pred = st.session_state.get("last_prediction")
        if not pred:
            st.markdown(
                """
                <div class="qa-card" style="text-align:center; padding: 3.5rem 2rem;">
                    <div style="font-size: 1.15rem; font-weight: 600; color: #f8fafc;">Ready for Inspection</div>
                    <div style="font-size: 0.92rem; color: #94a3b8; margin-top: 0.4rem;">
                        Choose a product category and either upload an image or pick an unseen MVTec test sample on the left.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            is_anom = pred["status"] == "Anomaly"
            verdict_cls = "verdict-reject" if is_anom else "verdict-pass"
            verdict_label = "DEFECT DETECTED — REJECT" if is_anom else "PASS — NORMAL PART"
            ratio_txt = f" · {pred['score_ratio']:.2f}× threshold" if pred.get("score_ratio") is not None else ""
            st.markdown(
                f"""
                <div class="{verdict_cls}">
                    <div class="verdict-title">{verdict_label}</div>
                    <div class="verdict-meta">
                        {pred['model_display_name']} · {pred['category'].replace('_', ' ').title()} ·
                        {pred['filename']} · Native {pred['original_size'][1]}×{pred['original_size'][0]} px{ratio_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Anomaly Score", f"{pred['anomaly_score']:.4f}")
            m2.metric(
                "Threshold",
                f"{pred['image_threshold']:.4f}" if pred.get("image_threshold") is not None else "N/A",
            )
            m3.metric("Defect Area", f"{pred.get('defect_area_percent', 0.0):.2f}%")
            m4.metric("Latency", f"{pred['inference_time_ms']:.1f} ms")

            st.plotly_chart(
                render_score_gauge(pred["anomaly_score"], pred.get("image_threshold"), pred["status"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            v1, v2, v3 = st.columns(3)
            with v1:
                st.image(decode_data_uri_bytes(pred["original_png"]), caption="Original Image", use_container_width=True)
            with v2:
                st.image(
                    decode_data_uri_bytes(pred["heatmap_png"]),
                    caption=f"Anomaly Map ({pred['colormap']})",
                    use_container_width=True,
                )
            with v3:
                st.image(
                    decode_data_uri_bytes(pred["overlay_png"]),
                    caption=f"Localized Overlay ({len(pred.get('bounding_boxes', []))} region(s))",
                    use_container_width=True,
                )

            dl_col1, dl_col2 = st.columns([1, 2])
            with dl_col1:
                st.download_button(
                    "Download Overlay PNG",
                    data=decode_data_uri_bytes(pred["overlay_png"]),
                    file_name=f"overlay_{pred['model_name']}_{pred['category']}.png",
                    mime="image/png",
                    use_container_width=True,
                )

            gt = pred.get("ground_truth")
            if gt:
                st.markdown("##### Ground Truth Verification (Unseen Test Sample)")
                gt_c1, gt_c2 = st.columns([1.4, 1.0])
                with gt_c1:
                    match_badge = "✅ Correct Prediction" if gt["prediction_correct"] else "❌ Mismatch"
                    st.write(
                        f"**Result:** {match_badge} &nbsp;|&nbsp; "
                        f"**True Status:** `{gt['true_status']}` &nbsp;|&nbsp; "
                        f"**Defect Type:** `{gt['defect_type']}`"
                    )
                    if gt["has_gt_mask"]:
                        g1, g2, g3 = st.columns(3)
                        g1.metric("Pixel IoU", f"{gt['pixel_iou']:.3f}" if gt["pixel_iou"] is not None else "N/A")
                        g2.metric("Pixel Dice", f"{gt['pixel_dice']:.3f}" if gt["pixel_dice"] is not None else "N/A")
                        g3.metric("GT Defect Area", f"{gt['gt_area_percent']:.2f}%")
                with gt_c2:
                    if gt.get("gt_mask_png"):
                        st.image(
                            decode_data_uri_bytes(gt["gt_mask_png"]),
                            caption="Official Ground Truth Mask",
                            use_container_width=True,
                        )

        history = st.session_state.get("inspection_history", [])
        if history:
            with st.expander(f"Session History ({len(history)} inspections)", expanded=False):
                st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
                if st.button("Clear History"):
                    st.session_state["inspection_history"] = []
                    st.rerun()


# ===========================================================================
# TAB 2: BATCH FACTORY-LINE QA
# ===========================================================================
with tab_batch:
    st.markdown("#### Batch Factory-Line Inspection")
    st.caption("Run ready-made official MVTec test batches in one click, or upload your own images.")

    b_c1, b_c2, b_c3 = st.columns([1, 1, 1])
    with b_c1:
        batch_cat = st.selectbox(
            "Product Category",
            options=cat_names,
            format_func=lambda c: c.replace("_", " ").title(),
            key="batch_cat",
        )
    with b_c2:
        batch_model = st.selectbox(
            "Detection Model",
            options=model_names,
            index=model_names.index(default_model) if default_model in model_names else 0,
            format_func=lambda m: model_by_name[m]["display_name"],
            key="batch_model",
        )
    with b_c3:
        batch_cmap = st.selectbox("Colormap", ["turbo", "jet", "inferno", "magma"], key="batch_cmap")

    batch_mode = st.radio(
        "Batch Source",
        options=["Ready Test Batches", "Upload Files"],
        horizontal=True,
        key="batch_mode_radio",
    )

    if batch_mode == "Ready Test Batches":
        presets_resp, presets_err = fetch_json(api_url(f"/api/samples/presets?category={batch_cat}"))
        presets_list = (presets_resp or {}).get("presets", [])
        if presets_err or not presets_list:
            st.info("No local MVTec test batches available on backend. Switch to Upload Files.")
        else:
            preset_by_id = {p["preset_id"]: p for p in presets_list}
            chosen_preset_id = st.selectbox(
                "Select Official Unseen Test Batch",
                options=list(preset_by_id.keys()),
                format_func=lambda pid: (
                    f"{preset_by_id[pid]['title']} — {preset_by_id[pid]['total_count']} parts "
                    f"({preset_by_id[pid]['normal_count']} Normal · {preset_by_id[pid]['anomalous_count']} Defect)"
                ),
                key="batch_preset_select",
            )
            st.caption(preset_by_id[chosen_preset_id]["description"])
            if st.button("Run Preset Test Batch", type="primary"):
                with st.spinner("Running preset test batch..."):
                    try:
                        resp = requests.post(
                            api_url("/api/samples/batch"),
                            json={
                                "category": batch_cat,
                                "model": batch_model,
                                "preset_id": chosen_preset_id,
                                "colormap": batch_cmap,
                                "include_ground_truth": True,
                            },
                            timeout=180,
                        )
                        if resp.status_code == 200:
                            st.session_state["last_batch"] = resp.json()
                            st.session_state["last_batch_error"] = None
                        else:
                            st.session_state["last_batch_error"] = (
                                f"HTTP {resp.status_code}: {_extract_error(resp)}"
                            )
                    except requests.RequestException as exc:
                        st.session_state["last_batch_error"] = f"Request failed: {exc}"
    else:
        batch_files = st.file_uploader(
            "Upload multiple product images (up to 32)",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            accept_multiple_files=True,
            key="batch_uploader",
        )

        if st.button("Run Batch QA", type="primary", disabled=not batch_files):
            with st.spinner(f"Inspecting {len(batch_files)} images..."):
                multipart = [
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    for f in batch_files
                ]
                try:
                    resp = requests.post(
                        api_url("/api/predict/batch"),
                        files=multipart,
                        data={"model": batch_model, "category": batch_cat, "colormap": batch_cmap},
                        timeout=180,
                    )
                    if resp.status_code == 200:
                        st.session_state["last_batch"] = resp.json()
                        st.session_state["last_batch_error"] = None
                    else:
                        st.session_state["last_batch_error"] = (
                            f"HTTP {resp.status_code}: {_extract_error(resp)}"
                        )
                except requests.RequestException as exc:
                    st.session_state["last_batch_error"] = f"Request failed: {exc}"

    if st.session_state.get("last_batch_error"):
        st.error(st.session_state["last_batch_error"])

    batch_res = st.session_state.get("last_batch")
    if batch_res:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Inspected", batch_res["total"])
        k2.metric("Passed (Normal)", batch_res["passed"])
        k3.metric("Rejected (Anomaly)", batch_res["rejected"])
        k4.metric("Pass Rate", f"{batch_res['pass_rate_percent']:.1f}%")

        rows = [
            {
                "File": it["filename"],
                "Status": it["status"] or "Error",
                "Score": it["anomaly_score"],
                "Threshold": it["image_threshold"],
                "Defect Area %": it["defect_area_percent"],
                "Regions": it["num_defect_regions"],
                "Latency (ms)": it["inference_time_ms"],
                "Error": it["error"] or "",
            }
            for it in batch_res["items"]
        ]
        df_batch = pd.DataFrame(rows)
        st.dataframe(df_batch, use_container_width=True, hide_index=True)

        # CSV / JSON export buttons
        exp1, exp2, _ = st.columns([1, 1, 2])
        csv_buf = io.StringIO()
        df_batch.to_csv(csv_buf, index=False)
        exp1.download_button(
            "Export CSV Report",
            data=csv_buf.getvalue(),
            file_name=f"batch_qa_{batch_res['model_name']}_{batch_res['category']}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        json_report = {k: v for k, v in batch_res.items() if k != "items"}
        json_report["items"] = [
            {k: v for k, v in it.items() if k != "prediction"} for it in batch_res["items"]
        ]
        exp2.download_button(
            "Export JSON Report",
            data=json.dumps(json_report, indent=2),
            file_name=f"batch_qa_{batch_res['model_name']}_{batch_res['category']}.json",
            mime="application/json",
            use_container_width=True,
        )

        valid_items = [it for it in batch_res["items"] if it.get("prediction")]
        if valid_items:
            st.markdown("##### Inspect Individual Batch Item")
            chosen_idx = st.selectbox(
                "Select inspected file",
                options=range(len(valid_items)),
                format_func=lambda i: (
                    f"{'🔴' if valid_items[i]['status'] == 'Anomaly' else '🟢'} "
                    f"{valid_items[i]['filename']} (score {valid_items[i]['anomaly_score']:.4f})"
                ),
            )
            chosen_pred = valid_items[chosen_idx]["prediction"]
            p1, p2, p3 = st.columns(3)
            p1.image(decode_data_uri_bytes(chosen_pred["original_png"]), caption="Original", use_container_width=True)
            p2.image(decode_data_uri_bytes(chosen_pred["heatmap_png"]), caption="Heatmap", use_container_width=True)
            p3.image(decode_data_uri_bytes(chosen_pred["overlay_png"]), caption="Overlay", use_container_width=True)


# ===========================================================================
# TAB 3: MULTI-MODEL COMPARISON
# ===========================================================================
with tab_compare:
    st.markdown("#### Side-by-Side Model Comparison")
    st.caption("Run multiple anomaly detectors on the exact same image to compare localization sharpness, verdict, and latency.")

    cc1, cc2 = st.columns([1, 2])
    with cc1:
        cmp_cat = st.selectbox(
            "Product Category",
            options=cat_names,
            format_func=lambda c: c.replace("_", " ").title(),
            key="cmp_cat",
        )
    with cc2:
        cmp_models = st.multiselect(
            "Models to Compare",
            options=model_names,
            default=model_names,
            format_func=lambda m: model_by_name[m]["display_name"],
            key="cmp_models",
        )

    cmp_source = st.radio("Source", ["Upload Image", "Quick Test Sample"], horizontal=True, key="cmp_source")
    cmp_upload = None
    cmp_sample_id = None
    if cmp_source == "Upload Image":
        cmp_upload = st.file_uploader(
            "Upload 1 image to compare across models",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            key="cmp_upload",
        )
    else:
        s_resp, _ = fetch_json(api_url(f"/api/samples?category={cmp_cat}&max_per_defect=2"))
        s_list = (s_resp or {}).get("samples", [])
        if s_list:
            cmp_sample_id = st.selectbox(
                "Pick unseen test sample",
                options=[s["sample_id"] for s in s_list],
                format_func=lambda sid: sid.split("/", 1)[1],
                key="cmp_sample",
            )
        else:
            st.info("No local MVTec demo samples found. Switch to Upload Image.")

    can_cmp = bool(cmp_models) and (
        (cmp_source == "Upload Image" and cmp_upload is not None)
        or (cmp_source == "Quick Test Sample" and cmp_sample_id is not None)
    )
    if st.button("Compare Selected Models", type="primary", disabled=not can_cmp):
        with st.spinner("Running selected models..."):
            try:
                if cmp_source == "Upload Image" and cmp_upload is not None:
                    resp = requests.post(
                        api_url("/api/predict/compare"),
                        files={"file": (cmp_upload.name, cmp_upload.getvalue(), cmp_upload.type or "application/octet-stream")},
                        data={"category": cmp_cat, "models": ",".join(cmp_models)},
                        timeout=120,
                    )
                else:
                    resp = requests.post(
                        api_url("/api/samples/compare"),
                        json={"sample_id": cmp_sample_id, "models": cmp_models, "include_ground_truth": True},
                        timeout=120,
                    )
                if resp.status_code == 200:
                    st.session_state["last_compare"] = resp.json()
                    st.session_state["last_compare_err"] = None
                else:
                    st.session_state["last_compare_err"] = f"HTTP {resp.status_code}: {_extract_error(resp)}"
            except requests.RequestException as exc:
                st.session_state["last_compare_err"] = f"Request failed: {exc}"

    if st.session_state.get("last_compare_err"):
        st.error(st.session_state["last_compare_err"])

    cmp_res = st.session_state.get("last_compare")
    if cmp_res:
        cols = st.columns(min(4, max(1, len(cmp_res["results"]))))
        for col, item in zip(cols, cmp_res["results"]):
            with col:
                st.markdown(f"**{item['model_display_name']}** `{item['scope']}`")
                if not item["available"] or not item.get("prediction"):
                    st.info(item.get("error") or "Checkpoint not available locally.")
                    continue
                p = item["prediction"]
                badge = "🔴 Anomaly" if p["status"] == "Anomaly" else "🟢 Normal"
                st.markdown(f"**{badge}** · `{p['inference_time_ms']:.1f} ms`")
                st.image(decode_data_uri_bytes(p["overlay_png"]), use_container_width=True)
                st.caption(
                    f"Score: `{p['anomaly_score']:.4f}` · "
                    f"Thr: `{p['image_threshold']:.4f}` · "
                    f"Area: `{p['defect_area_percent']:.2f}%`"
                )


# ===========================================================================
# TAB 4: TASK 5 BENCHMARK & FACTORY ADVISOR
# ===========================================================================
with tab_benchmark:
    eval_summary, eval_err = fetch_json(api_url("/api/evaluation/summary"))
    eval_assets, _ = fetch_json(api_url("/api/evaluation/assets"))

    if eval_err or not eval_summary or not eval_summary.get("available"):
        st.warning("Task 5 evaluation results were not found on the backend (`results/evaluation/`).")
    else:
        st.markdown("#### Factory Deployment Advisor")
        st.caption("Model recommendations grounded in verified Task 5 macro metrics across all 15 MVTec AD categories.")
        recs = eval_summary.get("advisor_recommendations", [])
        if recs:
            rec_cols = st.columns(len(recs))
            for col, rec in zip(rec_cols, recs):
                with col:
                    st.markdown(
                        f"""
                        <div class="advisor-card">
                            <div class="advisor-usecase">{rec['use_case']}</div>
                            <div class="advisor-model">{rec['model_display_name']}</div>
                            <div class="advisor-metric">{rec['highlight_metric']}</div>
                            <div class="advisor-desc">{rec['rationale']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("#### 15-Category Macro Performance")
        macro_df = pd.DataFrame(eval_summary["macro_summary"])
        ch1, ch2 = st.columns([1.3, 1.0])

        with ch1:
            melted = macro_df.melt(
                id_vars=["display_name"],
                value_vars=["image_auroc", "pixel_auroc", "image_f1", "pixel_f1"],
                var_name="Metric",
                value_name="Score",
            )
            metric_labels = {
                "image_auroc": "Image AUROC",
                "pixel_auroc": "Pixel AUROC",
                "image_f1": "Image F1",
                "pixel_f1": "Pixel F1",
            }
            melted["Metric"] = melted["Metric"].map(metric_labels)
            fig_bar = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="display_name",
                barmode="group",
                range_y=[0, 1.05],
                color_discrete_sequence=["#3b82f6", "#10b981", "#f59e0b", "#94a3b8"],
                labels={"display_name": "Model"},
            )
            fig_bar.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="#181a1e",
                plot_bgcolor="#121417",
                font=dict(color="#eceef1"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with ch2:
            fig_scatter = px.scatter(
                macro_df,
                x="latency_internal_ms_mean",
                y="image_auroc",
                size="gpu_mem_peak_mb",
                color="display_name",
                text="display_name",
                labels={
                    "latency_internal_ms_mean": "Internal GPU Latency (ms)",
                    "image_auroc": "Image AUROC",
                    "display_name": "Model",
                },
                color_discrete_sequence=["#3b82f6", "#10b981", "#f59e0b", "#94a3b8"],
            )
            fig_scatter.update_traces(textposition="top center")
            fig_scatter.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="#181a1e",
                plot_bgcolor="#121417",
                font=dict(color="#eceef1"),
                showlegend=False,
                yaxis=dict(range=[0.7, 1.03]),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Clean formatted macro table
        display_cols = [
            "display_name",
            "scope",
            "image_auroc",
            "pixel_auroc",
            "image_f1",
            "pixel_f1",
            "latency_internal_ms_mean",
            "gpu_mem_peak_mb",
            "artifact_total_mb_15cat",
        ]
        present_cols = [c for c in display_cols if c in macro_df.columns]
        st.dataframe(
            macro_df[present_cols].rename(
                columns={
                    "display_name": "Model",
                    "scope": "Scope",
                    "image_auroc": "Img AUROC",
                    "pixel_auroc": "Pix AUROC",
                    "image_f1": "Img F1",
                    "pixel_f1": "Pix F1",
                    "latency_internal_ms_mean": "Internal ms",
                    "gpu_mem_peak_mb": "Peak VRAM (MB)",
                    "artifact_total_mb_15cat": "15-Cat Disk (MB)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Per-Category Explorer")
        exp_cat = st.selectbox(
            "Explore category breakdown",
            options=cat_names,
            format_func=lambda c: c.replace("_", " ").title(),
            key="bench_cat",
        )
        cat_df = pd.DataFrame(eval_summary["category_metrics"])
        sub_df = cat_df[cat_df["category"] == exp_cat][
            ["model", "image_auroc", "pixel_auroc", "image_f1", "pixel_f1", "tn", "fp", "fn", "tp", "latency_internal_ms_mean"]
        ]
        ec1, ec2 = st.columns([1.2, 1.0])
        with ec1:
            st.dataframe(sub_df, use_container_width=True, hide_index=True)
        with ec2:
            if eval_assets and eval_assets.get("visuals"):
                target_vis = next(
                    (v for v in eval_assets["visuals"] if v["name"] == f"compare_{exp_cat}.jpg"),
                    None,
                )
                if target_vis:
                    st.image(
                        api_url(target_vis["url"]),
                        caption=f"Task 5 4-Model Visual Comparison · {exp_cat.replace('_', ' ').title()}",
                        use_container_width=True,
                    )

        if eval_assets and eval_assets.get("charts"):
            with st.expander("Task 5 Benchmark Charts Gallery", expanded=False):
                chart_choice = st.selectbox(
                    "Select Chart",
                    options=eval_assets["charts"],
                    format_func=lambda item: item["label"],
                )
                if chart_choice:
                    st.image(api_url(chart_choice["url"]), caption=chart_choice["label"], use_container_width=True)
