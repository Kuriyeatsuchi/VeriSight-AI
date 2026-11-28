"""Shared controls and image rendering for the research workstation."""

from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

from demo_model import DemoModel, REFERENCE_XRAYS

ROOT = Path(__file__).resolve().parent
REPORTED = ROOT / "results" / "reported"
CASES = {
    "Healthy": ("Healthy", "سليم"),
    "Sick, non-TB": ("Sick, non-TB", "مرض غير السل"),
    "Active TB": ("Active TB", "سل نشط"),
}
SECTIONS = {
    "workspace": ("Clinical Workspace", "مساحة العمل السريرية"),
    "reliability": ("Reliability Lab", "مختبر الموثوقية"),
    "recovery": ("Recovery Explorer", "مستكشف إعادة التقييم"),
    "research": ("Research Dashboard", "لوحة الأبحاث"),
    "architecture": ("Architecture & Responsible AI", "البنية والذكاء الاصطناعي المسؤول"),
}
STRESS_TESTS = {
    "clean": ("Original scan", "الصورة الأصلية"),
    "border": ("Bright border", "إطار ساطع"),
    "marker": ("Corner marker", "علامة في الزاوية"),
}
FEATURE_TESTS = {
    "original": ("Original", "الأصلية"),
    "context": ("Context suppression", "تثبيط السياق"),
    "evidence": ("Evidence suppression", "تثبيط الأدلة"),
    "control": ("Shifted control", "ضبط بإزاحة الخريطة"),
}
ACTIONS = {
    "retain": ("Retain initial output", "الإبقاء على الناتج الأولي"),
    "evidence_focus": ("Evidence-focused reassessment", "إعادة التقييم بالتركيز على الأدلة"),
    "context_suppressed": ("Context-suppressed reassessment", "إعادة التقييم مع تثبيط السياق"),
}
TRANSITIONS = {
    "unchanged": ("No change", "لا تغيير"),
    "FN_to_TP": ("Fix a missed case", "تصحيح حالة فائتة"),
    "FP_to_TN": ("Fix a false alarm", "تصحيح إنذار كاذب"),
    "TP_to_FN": ("Introduce a missed case", "التسبب في حالة فائتة"),
    "TN_to_FP": ("Introduce a false alarm", "التسبب في إنذار كاذب"),
}
SIGNALS = {
    "context_sensitivity": (
        ("Context sensitivity", "الحساسية للسياق"),
        ("Absolute change after suppressing the perimeter.", "مقدار التغير بعد تثبيط المحيط."),
    ),
    "evidence_dependence": (
        ("Evidence score change", "تغير درجة الأدلة"),
        ("Original score minus the score after down-weighting activation.", "الدرجة الأصلية مطروحًا منها الدرجة بعد خفض وزن التنشيط."),
    ),
    "control_adjusted_dependence": (
        ("Control-adjusted dependence", "الاعتماد بعد المقارنة بالضبط"),
        ("Shifted-control score minus the evidence-suppressed score.", "درجة الضبط بالإزاحة مطروحًا منها درجة تثبيط الأدلة."),
    ),
    "stability_difference": (
        ("Perimeter stability", "ثبات المحيط"),
        ("Absolute difference between left- and right-side perimeter tests.", "الفرق المطلق بين اختباري محيط الجانب الأيسر والأيمن."),
    ),
    "map_mean": (("Mean activation", "متوسط التنشيط"), ("Mean of the mask weights before suppression.", "متوسط قيم خريطة التنشيط قبل التثبيط.")),
    "map_max": (("Peak activation", "أعلى تنشيط"), ("Largest activation in the mask.", "أكبر قيمة في خريطة التنشيط.")),
}
RESEARCH_ONLY = (
    "Research use only · Random, untrained weights · No patient-care decisions",
    "لأغراض البحث فقط · أوزان عشوائية غير مدرّبة · لا يُستخدم لاتخاذ قرارات رعاية المرضى",
)
PALETTE = np.array([[15, 42, 63], [53, 185, 202], [248, 213, 109]], dtype=np.float32) / 255


def tr(english, arabic):
    return arabic if st.session_state.get("language") == "العربية" else english


def localized_labels(labels):
    return {key: tr(*names) for key, names in labels.items()}


def case_label(scan):
    category = tr(*CASES[REFERENCE_XRAYS[scan]["category"]])
    return f"{scan} · {category}"


def go_to(section):
    st.session_state.workspace_section = section


@st.cache_resource(show_spinner=False)
def load_model():
    return DemoModel(device="cpu")


@st.cache_data(show_spinner=False, max_entries=12)
def run_case(scan, stress_test="clean"):
    challenge = None if stress_test == "clean" else stress_test
    return load_model().run_reference(scan, challenge, include_features=True)


def heading(section, description):
    st.title(tr(*SECTIONS[section]))
    st.caption(tr(*description))


def to_uint8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype("uint8")


def display_image(image, zoom, brightness, contrast):
    if zoom != 100:
        size = round(image.shape[0] * 100 / zoom)
        offset = (image.shape[0] - size) // 2
        image = image[offset:offset + size, offset:offset + size]
    if contrast != 100 or brightness != 100:
        gray = image if image.ndim == 2 else image.mean(axis=2)
        midpoint = gray.mean()
        image = ((image - midpoint) * (contrast / 100) + midpoint) * (brightness / 100)
    return to_uint8(image)


def color_map(values):
    values = np.clip(values, 0, 1)
    return np.stack([
        np.interp(values, [0, 0.55, 1], PALETTE[:, channel])
        for channel in range(3)
    ], axis=-1)


def blend(image, colors, alpha):
    return image[..., None] * (1 - alpha) + colors * alpha


def activation_overlay(image, activation, opacity):
    low, high = np.percentile(activation, (5, 95))
    scale = np.clip((activation - low) / max(high - low, 1e-6), 0, 1)
    return blend(image, color_map(scale), scale[..., None] * opacity / 100)


def comparison_image(before, after, position):
    image = after.copy()
    split = min(image.shape[1], round(image.shape[1] * position / 100))
    image[:, :split] = before[:, :split]
    rgb = np.repeat(image[..., None], 3, axis=2)
    if 0 < split < image.shape[1]:
        rgb[:, split - 1:split + 1] = [0.37, 0.83, 0.78]
    return to_uint8(rgb)


def suppression_overlay(image, weights):
    suppressed = Image.fromarray((1 - weights).astype(np.float32)).resize(
        (image.shape[1], image.shape[0]), Image.Resampling.NEAREST,
    )
    strength = np.asarray(suppressed)
    return to_uint8(blend(image, [0.98, 0.73, 0.33], strength[..., None] * 0.85))
