"""PneumoVision Streamlit dashboard.

Run with:  streamlit run app.py

Uploaded images are processed in memory on this machine only; they are never
written to disk or sent to an external service.
"""

from __future__ import annotations

import io
from pathlib import Path

import streamlit as st

from src.utils import DISCLAIMER, PROJECT_ROOT, load_config, load_json, resolve_path

st.set_page_config(page_title="PneumoVision", page_icon="🫁", layout="wide", initial_sidebar_state="expanded")

CFG = load_config()
MODELS_DIR = resolve_path(CFG["paths"]["models_dir"])
REPORTS_DIR = resolve_path(CFG["paths"]["reports_dir"])
SAMPLES_DIR = PROJECT_ROOT / "samples"
SAMPLES = {
    label: SAMPLES_DIR / fname
    for label, fname in [
        ("Normal X-ray (classified correctly)", "normal_IM-0009-0001.jpeg"),
        ("Pneumonia X-ray (classified correctly)", "pneumonia_person100_bacteria_477.jpeg"),
        ("Normal X-ray the model gets wrong (false positive)", "normal_misclassified_IM-0001-0001.jpeg"),
    ]
    if (SAMPLES_DIR / fname).exists()
}
BLUE, TEAL, SLATE = "#1d4ed8", "#0f766e", "#475569"

st.markdown(
    f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  h1, h2, h3 {{ color: #0f172a; letter-spacing: -0.01em; }}
  .pv-hero {{ background: linear-gradient(120deg, #eff6ff 0%, #f0fdfa 100%); border: 1px solid #e2e8f0;
             border-radius: 16px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem; }}
  .pv-hero h1 {{ margin: 0 0 .3rem 0; font-size: 2.1rem; }}
  .pv-hero p {{ color: {SLATE}; margin: 0; font-size: 1.05rem; }}
  .pv-card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.1rem 1.2rem;
             height: 100%; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
  .pv-card h4 {{ margin: 0 0 .4rem 0; color: {BLUE}; font-size: 1rem; }}
  .pv-card p, .pv-card li {{ color: {SLATE}; font-size: .93rem; margin-bottom: .2rem; }}
  .pv-disclaimer {{ background: #fff7ed; border: 1px solid #fed7aa; border-left: 4px solid #f97316;
                   border-radius: 10px; padding: .8rem 1rem; color: #7c2d12; font-size: .92rem; }}
  .pv-result {{ border-radius: 12px; padding: 1rem 1.2rem; border: 1px solid #e2e8f0; }}
  .pv-label {{ font-size: 1.7rem; font-weight: 700; margin: .1rem 0; }}
  .pv-muted {{ color: #64748b; font-size: .85rem; }}
  .pv-bar {{ background: #f1f5f9; border-radius: 6px; height: 12px; overflow: hidden; margin: .2rem 0 .7rem 0; }}
  .pv-bar > div {{ height: 100%; border-radius: 6px; }}
  .pv-metric {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: .7rem .9rem; }}
  .pv-metric .v {{ font-size: 1.5rem; font-weight: 700; color: #0f172a; }}
  .pv-metric .k {{ font-size: .8rem; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def card(title: str, body: str) -> None:
    st.markdown(f'<div class="pv-card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(f'<div class="pv-disclaimer"><b>Educational use only.</b> {DISCLAIMER}</div>',
                unsafe_allow_html=True)


def available_checkpoints() -> list[Path]:
    return sorted(MODELS_DIR.glob("*.keras")) if MODELS_DIR.exists() else []


@st.cache_resource(show_spinner="Loading model...")
def get_predictor(path: str, mtime: float):  # mtime busts the cache when the file changes
    from src.predict import Predictor

    return Predictor.from_checkpoint(path)


def score_bar(name: str, value: float, color: str) -> str:
    return (f'<div style="display:flex;justify-content:space-between"><span>{name}</span>'
            f'<b>{value:.3f}</b></div><div class="pv-bar"><div style="width:{value * 100:.1f}%;'
            f'background:{color}"></div></div>')


def metric_tile(label: str, value) -> str:
    shown = "n/a" if value is None else f"{value:.3f}"
    return f'<div class="pv-metric"><div class="k">{label}</div><div class="v">{shown}</div></div>'


def no_model_message() -> None:
    st.warning("No trained model checkpoint was found, so predictions are disabled. "
               "PneumoVision never produces predictions from an untrained model.")
    st.markdown("Train a model locally (requires the dataset, see the README):")
    st.code("python -m src.data_loader --validate\npython -m src.train --model efficientnet --epochs 10\n"
            "python -m src.evaluate --model-path models/efficientnet_best.keras", language="bash")
    st.caption(f"Expected checkpoint location: `{MODELS_DIR.relative_to(PROJECT_ROOT)}/*.keras` "
               "or set PNEUMOVISION_MODEL_PATH.")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🫁 PneumoVision")
    st.caption("Explainable pneumonia detection — research demo")
    page = st.radio("Navigate", ["Home", "X-ray Analysis", "Model Performance", "About"], label_visibility="collapsed")
    st.divider()
    checkpoints = available_checkpoints()
    default = resolve_path(CFG["paths"]["default_model"])
    if default.exists() and default not in checkpoints:
        checkpoints.insert(0, default)
    selected_ckpt = None
    if checkpoints:
        idx = checkpoints.index(default) if default in checkpoints else 0
        selected_ckpt = st.selectbox("Model checkpoint", checkpoints, index=idx, format_func=lambda p: p.name)
    else:
        st.info("No trained checkpoint found.")
    st.divider()
    st.caption("Images are processed locally in memory and are not stored.")


def selected_metadata() -> dict:
    if not selected_ckpt:
        return {}
    from src.predict import metadata_path_for

    meta = metadata_path_for(selected_ckpt)
    return load_json(meta) if meta.exists() else {}


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home() -> None:
    st.markdown('<div class="pv-hero"><h1>PneumoVision</h1><p>Explainable pneumonia detection from chest '
                'X-rays using EfficientNetB0 transfer learning and Grad-CAM.</p></div>', unsafe_allow_html=True)
    disclaimer()
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("What it does", "<p>Classifies a frontal chest X-ray as <b>NORMAL</b> or <b>PNEUMONIA</b> and "
             "shows a Grad-CAM heatmap of the regions that most influenced the model's score.</p>")
    with c2:
        card("The model", "<p>EfficientNetB0 pretrained on ImageNet, with a frozen backbone and a small "
             "classification head, optionally fine-tuned. A from-scratch CNN serves as a baseline.</p>")
    with c3:
        card("The data", "<p>Chest X-Ray Images (Pneumonia), Kermany et al. (2018): pediatric "
             "anterior-posterior X-rays from Guangzhou Women and Children's Medical Center.</p>")
    st.write("")
    st.subheader("Current status")
    meta = selected_metadata()
    s1, s2, s3 = st.columns(3)
    with s1:
        if selected_ckpt:
            card("Checkpoint", f"<p><b>{selected_ckpt.name}</b><br>type: {meta.get('model_type', 'unknown')}<br>"
                 f"trained: {meta.get('trained_at', 'unknown')}</p>")
        else:
            card("Checkpoint", "<p>No trained model yet. See <i>X-ray Analysis</i> for training commands.</p>")
    with s2:
        n_reports = len(list(REPORTS_DIR.glob("*/metrics.json"))) if REPORTS_DIR.exists() else 0
        card("Evaluation reports", f"<p>{n_reports} test-set report(s) found in <code>reports/</code>.</p>")
    with s3:
        if meta.get("smoke_test"):
            card("Note", "<p>⚠️ The selected checkpoint came from a <b>smoke test</b> on a small data subset. "
                 "Its outputs are not meaningful.</p>")
        else:
            card("Input", f"<p>PNG / JPEG, resized to {CFG['data']['image_size'][0]}×{CFG['data']['image_size'][1]}"
                 " px; grayscale is replicated to 3 channels.</p>")
    eda = REPORTS_DIR / "figures"
    if (eda / "class_distribution.png").exists():
        st.subheader("Dataset overview")
        e1, e2 = st.columns([1, 1.4])
        e1.image(str(eda / "class_distribution.png"), width="stretch")
        if (eda / "sample_images.png").exists():
            e2.image(str(eda / "sample_images.png"), width="stretch")


def page_analysis() -> None:
    st.header("X-ray Analysis")
    disclaimer()
    st.write("")
    predictor, load_error = None, None
    if selected_ckpt:
        try:
            predictor = get_predictor(str(selected_ckpt), selected_ckpt.stat().st_mtime)
        except Exception as exc:  # noqa: BLE001 - show any load failure to the user
            load_error = str(exc)
    if load_error:
        st.error(f"Could not load the checkpoint: {load_error}")
    elif predictor is None:
        no_model_message()
    elif predictor.metadata.get("smoke_test"):
        st.warning("This checkpoint is from a smoke-test run on a small subset; predictions are not meaningful.")

    source = st.radio("Image source", ["Try a sample X-ray", "Upload my own"], horizontal=True)
    if source == "Try a sample X-ray":
        if not SAMPLES:
            st.info("No sample images are bundled with this copy of the app.")
            return
        label = st.selectbox("Sample (from the held-out test set)", list(SAMPLES))
        name = SAMPLES[label].name
        data = SAMPLES[label].read_bytes()
        st.caption("Test images from Kermany et al. (2018), CC BY 4.0. See samples/README.md.")
    else:
        upload = st.file_uploader("Upload a chest X-ray (PNG, JPG or JPEG)", type=["png", "jpg", "jpeg"])
        if upload is None:
            st.info("Upload an image to begin. It is processed in memory and never stored.")
            return
        name = upload.name
        data = upload.getvalue()

    from src.preprocessing import InvalidImageError, load_image

    try:
        image = load_image(data)
    except InvalidImageError as exc:
        st.error(f"Invalid image: {exc}")
        return

    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption=f"Input: {name} ({image.shape[1]}×{image.shape[0]} px)",
                 width="stretch")
    with right:
        want_cam = st.toggle("Generate Grad-CAM heatmap", value=True)
        alpha = st.slider("Heatmap opacity", 0.1, 0.8, 0.4, 0.05, disabled=not want_cam)
        run = st.button("Analyze image", type="primary", disabled=predictor is None, width="stretch")
        if not run:
            return
        with st.spinner("Running local inference..."):
            try:
                result = predictor.predict(image, gradcam=want_cam, alpha=alpha)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Inference failed: {exc}")
                return
        color = BLUE if result.label == "PNEUMONIA" else TEAL
        st.markdown(
            f'<div class="pv-result" style="border-left:5px solid {color}"><div class="pv-muted">Model output</div>'
            f'<div class="pv-label" style="color:{color}">{result.label}</div>'
            f'<div class="pv-muted">PNEUMONIA score {result.pneumonia_score:.3f} · decision threshold '
            f'{result.threshold:.2f}</div></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(score_bar("NORMAL", result.scores["NORMAL"], TEAL)
                    + score_bar("PNEUMONIA", result.scores["PNEUMONIA"], BLUE), unsafe_allow_html=True)
        st.caption("Scores are uncalibrated sigmoid outputs of the model, not clinical probabilities.")

    if want_cam:
        st.subheader("Grad-CAM explanation")
        if result.overlay is None:
            st.error(f"Grad-CAM could not be computed: {result.gradcam_error}")
            return
        c1, c2 = st.columns(2)
        c1.image(result.original, caption="Original", width="stretch")
        c2.image(result.overlay, caption=f"Grad-CAM for '{result.label}' (layer {result.gradcam_info['layer']})",
                 width="stretch")
        if result.gradcam_info.get("empty"):
            st.info("No region contributed positively to this class score, so the heatmap is blank.")
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(result.overlay).save(buf, format="PNG")
        st.download_button("Download heatmap overlay (PNG)", buf.getvalue(),
                           file_name=f"gradcam_{Path(name).stem}.png", mime="image/png")
        st.caption("Warm colors mark regions that most increased the model's score for the predicted class. "
                   "This reflects the model's learned behavior, not a verified clinical finding.")


def page_performance() -> None:
    st.header("Model Performance")
    reports = sorted(REPORTS_DIR.glob("*/metrics.json")) if REPORTS_DIR.exists() else []
    if not reports:
        st.info("No evaluation results are available yet. Metrics appear here only after a real evaluation "
                "on the held-out test split:")
        st.code("python -m src.evaluate --model-path models/efficientnet_best.keras", language="bash")
        curves = sorted(REPORTS_DIR.glob("*/training_curves.png")) if REPORTS_DIR.exists() else []
        for c in curves:
            st.image(str(c), caption=f"Training curves — {c.parent.name}")
        return
    choice = st.selectbox("Report", reports, format_func=lambda p: p.parent.name)
    m = load_json(choice)
    folder = choice.parent
    if m.get("smoke_test_model"):
        st.warning("These metrics come from a smoke-test checkpoint trained on a small subset. "
                   "They are real measurements but are not representative of a fully trained model.")
    st.caption(f"Checkpoint `{m.get('model_checkpoint')}` · test images: {m['n_samples']} "
               f"{m['class_counts']} · threshold {m['threshold']:.2f} · evaluated {m.get('evaluated_at', '')}")
    cols = st.columns(6)
    for col, (label, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                         ("Sensitivity", "recall_sensitivity"), ("Specificity", "specificity"),
                                         ("F1-score", "f1"), ("ROC-AUC", "roc_auc")]):
        col.markdown(metric_tile(label, m.get(key)), unsafe_allow_html=True)
    st.write("")
    cm = m["confusion_matrix"]
    f1c, f2c = st.columns(2)
    f1c.markdown(f"**False positives: {cm['fp']}** — NORMAL images flagged as PNEUMONIA. In practice these "
                 "cause unnecessary follow-up and worry.")
    f2c.markdown(f"**False negatives: {cm['fn']}** — PNEUMONIA images classified as NORMAL. These are usually "
                 "the more dangerous error, which is why sensitivity matters more than accuracy alone.")
    figs = [("confusion_matrix.png", "Confusion matrix"), ("roc_curve.png", "ROC curve"),
            ("pr_curve.png", "Precision-recall curve")]
    present = [(folder / f, cap) for f, cap in figs if (folder / f).exists()]
    if present:
        for col, (path, cap) in zip(st.columns(len(present)), present):
            col.image(str(path), caption=cap, width="stretch")
    if (folder / "training_curves.png").exists():
        st.image(str(folder / "training_curves.png"), caption="Training history (train vs validation)")
    with st.expander("Per-class classification report"):
        import pandas as pd

        st.dataframe(pd.DataFrame(m["classification_report"]).T.round(3), width="stretch")


def page_about() -> None:
    st.header("About PneumoVision")
    disclaimer()
    st.write("")
    a, b = st.columns(2)
    with a:
        card("Convolutional neural networks", "<p>A CNN learns small filters that respond to edges and textures, "
             "then combines them layer by layer into larger patterns. The final layers turn those patterns "
             "into a single score.</p>")
        st.write("")
        card("EfficientNetB0", "<p>A compact CNN family that scales depth, width and resolution together. "
             "B0 is the smallest member (~4M parameters in the backbone), which keeps CPU inference fast.</p>")
    with b:
        card("Transfer learning", "<p>Instead of starting from random weights, we reuse a network trained on "
             "ImageNet's 1.2M everyday photos. Its generic visual features are frozen while a new head learns "
             "the X-ray task; optional fine-tuning then gently adapts the top layers.</p>")
        st.write("")
        card("Grad-CAM", "<p>Gradient-weighted Class Activation Mapping measures how much each region of the last "
             "convolutional feature map pushes the class score up, producing a coarse heatmap. It shows "
             "<i>where the model looked</i>, not <i>why a diagnosis is correct</i>.</p>")
    st.subheader("Limitations")
    st.markdown("""
- **Not clinically validated.** No regulatory review, prospective study or radiologist comparison was performed.
- **Single-source pediatric data.** All images come from one hospital (children aged 1–5); performance on adults,
  other scanners or other hospitals is unknown and likely worse.
- **Label noise and shortcuts.** Public labels contain errors, and models can exploit text markers or
  acquisition artifacts instead of lung findings. Grad-CAM can help reveal such shortcuts but cannot rule them out.
- **Binary task only.** It cannot distinguish bacterial vs. viral pneumonia, COVID-19, or other conditions.
- **Uncalibrated scores.** A score of 0.9 does not mean a 90% chance of disease.
""")
    st.subheader("Dataset attribution")
    st.markdown("""
Kermany, D., Zhang, K., Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images
for Classification*, Mendeley Data, v2. doi:10.17632/rscbjbr9sj.2 — and Kermany et al., *Cell* 172(5), 2018.
Kaggle mirror: [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
The dataset is not redistributed with this project; check the source for its license terms.
""")


{"Home": page_home, "X-ray Analysis": page_analysis, "Model Performance": page_performance,
 "About": page_about}[page]()
