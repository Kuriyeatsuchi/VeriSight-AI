"""VeriSight AI — Streamlit demo of the CEVR-Net Predict → Challenge → Correct pipeline.

Runs the real architecture with seeded RANDOM, UNTRAINED weights on generated
abstract patterns only. Nothing here is a medical prediction.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTED = ROOT / "results" / "reported"

st.set_page_config(page_title="VeriSight AI — CEVR-Net demo", page_icon="🩻", layout="wide")


# ---------- helpers ----------
@st.cache_resource(show_spinner="Loading CEVR-Net (random untrained weights)…")
def load_model():
    from demo_model import DemoModel
    return DemoModel(device="cpu")


@st.cache_data(show_spinner=False)
def run_case(case: str, challenge):
    result, image, loc = load_model().run(case=case, challenge=challenge)
    return result, image, loc


@st.cache_data
def load_benchmark():
    return json.loads((REPORTED / "benchmark_results.json").read_text())


def to_uint8(a):
    return (np.clip(a, 0, 1) * 255).astype("uint8")


def heat(a):
    """Simple dark-blue → teal → yellow colormap without matplotlib."""
    a = np.clip(a, 0, 1)
    stops = np.array([[13, 8, 135], [33, 145, 140], [253, 231, 37]], dtype=float) / 255
    t = a * 2
    lo = np.floor(t).clip(0, 1).astype(int)
    frac = (t - lo)[..., None]
    rgb = stops[lo] * (1 - frac) + stops[np.minimum(lo + 1, 2)] * frac
    return (rgb * 255).astype("uint8")


def overlay(img, loc, alpha=0.45):
    base = np.repeat(img[..., None], 3, axis=2)
    return ((1 - alpha) * base * 255 + alpha * heat(loc)).astype("uint8")


# ---------- header ----------
st.title("VeriSight AI")
st.caption("CEVR-Net · Predict → Challenge → Correct · WAICY 2026 research prototype")
st.error(
    "**Status: educational prototype — random, untrained weights. Not for patient use.**  \n"
    "The live demo runs only on generated abstract patterns. Outputs are untrained numerical "
    "examples, not medical predictions or benchmark results."
)

tab_demo, tab_bench, tab_about = st.tabs(["🔬 Live architecture demo", "📊 Team-reported benchmark", "ℹ️ About"])

# ---------- live demo ----------
with tab_demo:
    c1, c2, c3 = st.columns([1, 1, 2])
    case = c1.selectbox("Synthetic input pattern", ["rings", "gradient", "checker"])
    ch_label = c2.selectbox("Challenge (synthetic stress test)", ["None", "border", "marker"])
    challenge = None if ch_label == "None" else ch_label
    c3.info(
        "**Predict** builds features and a localization map. **Challenge** perturbs features "
        "(context, evidence, control) and measures reliability. **Correct** routes between "
        "alternative heads using predicted transition probabilities."
    )

    with st.spinner("Running forward pass on CPU…"):
        result, image, loc = run_case(case, challenge)

    i1, i2, i3 = st.columns(3)
    i1.image(to_uint8(image), caption="Synthetic input (generated pattern)", width="stretch")
    i2.image(heat(loc), caption="Untrained activation map — not a lesion map", width="stretch")
    i3.image(overlay(image, loc), caption="Overlay", width="stretch")

    st.subheader("1 · Predict")
    p = result["predict"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Initial binary output", p["initial_binary_output"])
    m2.metric("Feature map", "×".join(map(str, p["feature_shape"][1:])))
    m3.metric("Localization", "×".join(map(str, p["localization_shape"][1:])))
    st.dataframe(
        pd.DataFrame({"action head": list(p["action_logits"]), "logit": list(p["action_logits"].values())}),
        hide_index=True, width="stretch",
    )

    st.subheader("2 · Challenge")
    c = result["challenge"]
    a, b = st.columns(2)
    a.markdown("**Intervention scores** (same classifier, perturbed features)")
    a.bar_chart(pd.Series(c["intervention_scores"], name="score"))
    b.markdown(f"**Reliability signature** · router input dim = {c['router_input_dimension']}")
    b.dataframe(
        pd.DataFrame({"signal": list(c["reliability_signature"]), "value": list(c["reliability_signature"].values())}),
        hide_index=True, width="stretch",
    )

    st.subheader("3 · Correct")
    r = result["correct"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Chosen action", r["chosen_action"])
    m2.metric("Final binary output", r["final_binary_output"])
    m3.metric("Final decision score", f"{r['final_decision_score']:.3f}", help="Threshold-centred logit, not a calibrated probability.")
    a, b = st.columns(2)
    a.markdown("**Action utilities** (FN cost 3 : FP cost 1, illustrative)")
    a.bar_chart(pd.Series(r["action_utilities"], name="utility"))
    b.markdown("**Router transition probabilities**")
    b.dataframe(pd.DataFrame(r["transition_probabilities"]).style.format("{:.3f}"), width="stretch")
    st.caption("Random routing decisions are not evidence of successful correction.")

    with st.expander("Raw JSON output"):
        st.json(result)
        st.download_button("Download case.json", json.dumps(result, indent=2), "case.json", "application/json")

# ---------- benchmark ----------
with tab_bench:
    st.header("Team-reported benchmark — not generated by the live random-weight model")
    bench = load_benchmark()
    st.warning(
        f"Status: `{bench.get('status', 'reported_reference')}`. These tables transcribe the team's technical "
        "report (TBX11K held-out test, n = 1,764). They were not produced by the weights in this app and are "
        "never used as individual case predictions."
    )
    t = bench["tables"]
    st.subheader("Screening performance")
    st.dataframe(pd.DataFrame(t["screening_performance"]), hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.subheader("Robustness under synthetic challenge")
    a.dataframe(pd.DataFrame(t["robustness"]), hide_index=True, width="stretch")
    b.subheader("Adaptive recovery")
    b.dataframe(pd.DataFrame(t["adaptive_recovery"]), hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.subheader("Confusion counts (derived from reported rates)")
    a.dataframe(pd.DataFrame(t["confusion_counts"]), hide_index=True, width="stretch")
    b.subheader("Recovery transitions")
    b.dataframe(pd.DataFrame(t["recovery_transitions"]), hide_index=True, width="stretch")
    if (REPORTED / "confusion_matrix.png").exists():
        st.image(str(REPORTED / "confusion_matrix.png"), caption="Reported confusion matrices", width=700)
    splits = REPORTED / "data_splits.csv"
    if splits.exists():
        st.subheader("Data splits")
        st.dataframe(pd.read_csv(splits), hide_index=True, width="stretch")
    pdf = REPORTED / "technical_report.pdf"
    if pdf.exists():
        st.download_button("Download technical report (PDF)", pdf.read_bytes(), "VeriSight_Technical_Report.pdf", "application/pdf")

# ---------- about ----------
with tab_about:
    st.markdown(
        """
### What VeriSight does
VeriSight is a chest X-ray tuberculosis screening research prototype built on **CEVR-Net**:

1. **Predict** — a ResNet-18 backbone produces a global decision, a coarse localization map and two alternative heads (evidence-focused, context-suppressed).
2. **Challenge** — the same classifier is re-run on perturbed features (border/context removed, predicted evidence suppressed, area-matched shifted control) to produce six reliability signals.
3. **Correct** — a recovery router predicts, for each alternative action, the probability of fixing or creating an error, and picks the action with the best expected utility (or retains the original).

### What this app is (and isn't)
- It runs the real architecture end-to-end with **seeded random weights** (seed 42) on **generated patterns** — no patient images.
- Thresholds and costs are illustrative, not calibrated.
- The benchmark tab shows numbers the team reported from training on TBX11K; they are shown separately and labelled as such.
- Not a medical device. No clinical decisions.

Source, training code and data manifest are in the GitHub repository. AI-assisted code development is documented in the competition submission.
"""
    )
