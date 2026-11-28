"""VeriSight AI — Streamlit demo of CEVR-Net on bundled TBX11K reference scans."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from demo_model import REFERENCE_XRAYS, DemoModel

ROOT = Path(__file__).resolve().parent
REPORTED = ROOT / "results" / "reported"
PIXEL_TESTS = {"Original only": None, "Bright border": "border", "Corner marker": "marker"}
FEATURE_TESTS = {
    "original": "Unmodified features",
    "context": "Suppress perimeter",
    "evidence": "Suppress activation",
    "control": "Suppress shifted control",
}
ACTIONS = {
    "retain": "Retain original head",
    "evidence_focus": "Evidence-focused head",
    "context_suppressed": "Context-suppressed head",
}
TRANSITIONS = {
    "unchanged": "No change",
    "FN_to_TP": "Fix a miss",
    "FP_to_TN": "Fix a false alarm",
    "TP_to_FN": "Introduce a miss",
    "TN_to_FP": "Introduce a false alarm",
}

st.set_page_config(page_title="VeriSight AI", page_icon="🩻", layout="wide")


@st.cache_resource(show_spinner="Loading CEVR-Net…")
def load_model():
    return DemoModel(device="cpu")


@st.cache_data(show_spinner=False, max_entries=48)
def run_case(scan, challenge, fn_cost):
    return load_model().run_reference(scan, challenge, fn_cost=fn_cost)


@st.cache_data
def load_benchmark():
    return json.loads((REPORTED / "benchmark_results.json").read_text())


def to_uint8(array):
    return np.rint(np.clip(array, 0, 1) * 255).astype("uint8")


def overlay(image, colors, alpha):
    base = np.repeat(image[..., None], 3, axis=2)
    return to_uint8(base * (1 - alpha) + colors * alpha)


st.title("VeriSight AI")
st.caption("WAICY 2026 AI Showcase · Predict → Challenge → Correct")
st.info(
    "**Research demo · random, untrained weights. For education only.** "
    "The live scores illustrate how the architecture runs. Use the Benchmark tab for the team's reported study results."
)

tab_demo, tab_bench, tab_about = st.tabs(["X-ray stress lab", "Team-reported benchmark", "Method & data"])

with tab_demo:
    scans = list(REFERENCE_XRAYS)
    scan = scans[0] if len(scans) == 1 else st.selectbox("TBX11K reference scan", scans)
    metadata = REFERENCE_XRAYS[scan]
    st.caption(
        f"**{scan}** · {metadata['dataset']} reference category: **{metadata['category']}** · "
        f"Project split: {metadata['project_split'].replace('_', ' ')} · "
        "[Dataset source](https://mmcheng.net/tb/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
    )
    st.subheader("Predict")
    stress_control, highlight_control, overlay_control = st.columns([2, 1, 1])
    test = stress_control.radio("Pixel stress test", PIXEL_TESTS, index=1, horizontal=True)
    challenge = PIXEL_TESTS[test]
    highlight = highlight_control.checkbox("Highlight edited pixels", disabled=challenge is None)
    opacity = overlay_control.slider("Activation overlay opacity", 0, 100, 45, step=5, format="%d%%")

    with st.spinner("Running the architecture on CPU…"):
        original, original_image, original_loc = run_case(scan, None, None)
        stressed, stressed_image, stressed_loc = run_case(scan, challenge, None) if challenge else (
            original, original_image, original_loc
        )

    original_panel, test_panel, map_panel = st.columns(3)
    original_panel.image(to_uint8(original_image), caption="Original TBX11K X-ray", width="stretch")
    edited = (stressed_image != original_image)[..., None]
    pixels = overlay(stressed_image, [0.14, 0.95, 0.92], 0.8 * edited) if highlight else to_uint8(stressed_image)
    caption = f"{test} · cyan marks the edit" if highlight and challenge else test
    test_panel.image(pixels, caption=caption, width="stretch")
    map_panel.image(
        overlay(stressed_image, [1, 0.47, 0.12], opacity / 100 * stressed_loc[..., None]),
        caption="Untrained activation overlay",
        width="stretch",
    )
    grid = " × ".join(map(str, stressed["predict"]["localization_shape"][-2:]))
    st.caption(f"The random localization head produces a {grid} grid. Color intensity encodes its activation.")

    st.subheader("Challenge")
    st.write(
        "The classifier runs four ways on each input. The feature tests suppress the perimeter "
        "or down-weight regions using the activation map and a shifted copy as a control."
    )
    original_scores = original["challenge"]["intervention_scores"]
    stressed_scores = stressed["challenge"]["intervention_scores"]
    comparisons = pd.DataFrame(
        [
            {
                "Feature test": label,
                "Original input": original_scores[key],
                "Edited input": stressed_scores[key],
                "Change": stressed_scores[key] - original_scores[key],
            }
            for key, label in FEATURE_TESTS.items()
        ]
    )
    if challenge is None:
        comparisons = comparisons[["Feature test", "Original input"]]
    st.dataframe(
        comparisons, hide_index=True, width="stretch",
        column_config={
            key: st.column_config.NumberColumn(format="%.6f")
            for key in ("Original input", "Edited input", "Change")
        },
    )
    if challenge:
        changed = np.count_nonzero(edited)
        st.caption(f"{changed / original_image.size:.2%} of input pixels changed. Score change is edited minus original.")
    with st.expander("Inspect the reliability signals"):
        signals = stressed["challenge"]["reliability_signature"]
        st.dataframe(
            pd.DataFrame({"Signal": [key.replace("_", " ").capitalize() for key in signals], "Value": signals.values()}),
            hide_index=True, width="stretch",
        )
        st.caption(f"The recovery router receives {stressed['challenge']['router_input_dimension']} values.")

    st.subheader("Correct")
    st.write(
        "Try changing how much the router weighs a miss against a false alarm. "
        "It switches heads only when an alternative's utility clears the gate."
    )
    default_cost = stressed["correct"]["fn_cost"]
    fn_cost = st.slider("Relative cost of missing a positive", 1, 8, int(default_cost), format="%d×")
    routed, _, _ = run_case(scan, challenge, None if fn_cost == default_cost else fn_cost)
    routing = routed["correct"]
    a, b = st.columns([1, 2])
    a.metric("Selected action", ACTIONS[routing["chosen_action"]])
    a.caption(f"Utility gate: {routing['utility_gate']:g} · Illustrative miss cost: {fn_cost}×")
    with b:
        st.dataframe(
            pd.DataFrame([
                {"Alternative action": ACTIONS[key], "Utility": value}
                for key, value in routing["action_utilities"].items()
            ]),
            hide_index=True, width="stretch",
            column_config={"Utility": st.column_config.NumberColumn(format="%.6f")},
        )
    with st.expander("Inspect the router's transition scores"):
        transitions = pd.DataFrame(routing["transition_probabilities"]).rename(index=TRANSITIONS, columns=ACTIONS)
        st.dataframe(transitions.style.format("{:.4f}"), width="stretch")
        st.caption("These illustrative scores come from the untrained router.")

    report = {
        "reference_xray": metadata, "pixel_stress": challenge,
        "model_status": routed["status"], "use": "Educational architecture demonstration only",
        "comparison": comparisons.to_dict(orient="records"),
        "reliability_signals": routed["challenge"]["reliability_signature"],
        "routing": {key: value for key, value in routing.items() if key != "final_binary_output"},
    }
    st.download_button(
        "Download lab trace (JSON)", json.dumps(report, indent=2), f"{scan}_lab_trace.json", "application/json",
    )

# ---------- benchmark ----------
with tab_bench:
    st.header("Team-reported benchmark")
    bench = load_benchmark()
    st.warning(
        f"These figures come from the team's technical report on {bench['test_n']:,} held-out images. "
        "The raw predictions are unavailable for independent verification."
    )
    t = bench["tables"]
    transitions = {row["transition"]: row["count"] for row in t["recovery_transitions"]}
    summary = bench["derived_summary"]
    st.subheader("What changed after reassessment?")
    before, recovered, introduced, after = st.columns(4)
    before.metric("Missed TB cases before", summary["missed_cases_before"])
    recovered.metric("Missed cases recovered", transitions["FN_to_TP"])
    introduced.metric("New misses", transitions["TP_to_FN"])
    after.metric("Missed TB cases after", summary["missed_cases_after"])
    st.caption("Reported counts compare the primary model and adaptive router on the same held-out cases.")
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

with tab_about:
    st.markdown(
        """
### How the architecture works

1. **Predict.** ResNet-18 creates image features. A global head scores the image and a localization head produces a coarse activation map.
2. **Challenge.** The global head re-scores the features with the perimeter, predicted activation, and a shifted control suppressed. The resulting differences help characterize what affects the score.
3. **Correct.** The recovery router estimates possible transitions for two alternative heads. The policy picks the alternative with the highest utility above the gate, or retains the original.

### Data and model status

The live lab provides bundled TBX11K reference scans and runs the architecture with seed-42 random weights. It uses illustrative routing settings. The benchmark tab documents the team's reported evaluation on its held-out split.

**TBX11K** by Yun Liu, Yu-Huan Wu, Yunfeng Ban, Huifang Wang and Ming-Ming Cheng, Media Computing Lab at Nankai University. The bundled reference PNG is distributed with [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. The stress lab creates edited copies in memory. [Dataset and paper](https://mmcheng.net/tb/).
"""
    )
