"""VeriSight AI Streamlit research workstation."""

import streamlit as st

from case_views import clinical_workspace, reliability_lab
from recovery_views import recovery_explorer
from research_views import architecture_page, research_dashboard
from workstation_ui import REFERENCE_XRAYS, RESEARCH_ONLY, ROOT, SECTIONS, case_label, localized_labels, tr


def reset_demo():
    scan = "h0001"
    st.session_state.active_case = scan
    st.session_state.workspace_section = "workspace"
    st.session_state.get("case_workflows", {}).pop(scan, None)
    for key in ("case_image_layer", "zoom", "brightness", "contrast",
                f"stress_picker_{scan}", "recovery_view", "replay_gate"):
        st.session_state.pop(key, None)


st.set_page_config(
    page_title="VeriSight AI | Reliability Workstation",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(f"<style>{(ROOT / 'workstation.css').read_text()}</style>")
if st.session_state.get("language") == "العربية":
    st.html("""
    <style>
    [data-testid="stMainBlockContainer"], [data-testid="stSidebarUserContent"] { direction: rtl; }
    .work-mark, [data-testid="stSlider"], [data-testid="stMetricValue"], [data-testid="stCode"] { direction: ltr; }
    </style>
    """)

with st.sidebar:
    st.html(f"""
    <div class="work-brand">
        <div class="work-mark" aria-hidden="true">V</div>
        <div><strong>VeriSight AI</strong><small>{tr("Reliability Workstation", "محطة عمل الموثوقية")}</small></div>
    </div>
    """)
    section = st.radio(
        tr("Workspaces", "مساحات العمل"),
        SECTIONS,
        format_func=localized_labels(SECTIONS).__getitem__,
        key="workspace_section",
    )
    st.divider()
    case_labels = {key: case_label(key) for key in REFERENCE_XRAYS}
    scan = st.selectbox(tr("Public dataset case", "حالة من مجموعة بيانات عامة"), REFERENCE_XRAYS,
                        format_func=case_labels.__getitem__, key="active_case")
    st.caption(tr("TBX11K · Chest radiography", "TBX11K · تصوير الصدر بالأشعة"))
    st.button(tr("Reset demo", "إعادة ضبط العرض"), on_click=reset_demo, width="stretch")
    st.selectbox("Language / اللغة", ["English", "العربية"], key="language")
    st.caption(tr("WAICY 2026 AI Showcase", "معرض الذكاء الاصطناعي WAICY 2026"))

if section != "research":
    st.html(f'<div class="work-safety" role="note">{tr(*RESEARCH_ONLY)}</div>')

pages = {
    "workspace": clinical_workspace,
    "reliability": reliability_lab,
    "recovery": recovery_explorer,
    "research": research_dashboard,
    "architecture": architecture_page,
}
if section in ("workspace", "reliability", "recovery"):
    pages[section](scan)
else:
    pages[section]()
