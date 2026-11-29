"""Case inspection and feature verification views."""

from html import escape

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from workstation_ui import (
    ACTIONS, CASES, FEATURE_TESTS, REFERENCE_XRAYS, SIGNALS, STRESS_TESTS,
    activation_overlay, case_label, color_map, comparison_image, display_image, go_to,
    heading, localized_labels, run_case, suppression_overlay, to_uint8, tr,
)

def case_workflow(scan):
    return st.session_state.setdefault("case_workflows", {}).setdefault(scan, {})


def chart_bars(rows, label, value, axis_title, value_format):
    frame = pd.DataFrame(rows, columns=[label, value])
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, size=15).encode(
        y=alt.Y(label, sort=frame[label].tolist(), title=None, axis=alt.Axis(labelLimit=290)),
        x=alt.X(value, title=axis_title),
        color=alt.condition(alt.datum[value] < 0, alt.value("#E6B566"), alt.value("#5ED3C6")),
        tooltip=[alt.Tooltip(label), alt.Tooltip(value, format=value_format)],
    )
    st.altair_chart(bars.properties(height=38 * len(rows)), width="stretch")


def clinical_workspace(scan):
    heading("workspace", (
        "Inspect a public chest radiograph, then run the Challenge and Correct steps on the same case.",
        "افحص صورة صدر من مجموعة بيانات عامة، ثم شغّل خطوتَي الاختبار والتصحيح على الحالة نفسها.",
    ))
    result, image, activation = run_case(scan)
    metadata = REFERENCE_XRAYS[scan]
    workflow = case_workflow(scan)
    viewer, assessment = st.columns([1.48, 1], gap="medium")
    with viewer.container(border=True, key="case_viewer"):
        st.subheader(tr("Case viewer", "عارض الحالة"))
        st.caption(f"TBX11K / {scan} · {image.shape[1]} × {image.shape[0]} px")
        view = st.segmented_control(
            tr("Image layer", "طبقة الصورة"), ["original", "activation"],
            default="original", selection_mode="single", label_visibility="collapsed", key="case_image_layer",
            format_func=localized_labels({
                "original": ("Radiograph", "صورة الأشعة"),
                "activation": ("Activation overlay", "تراكب التنشيط"),
            }).__getitem__,
        )
        controls = st.columns(3)
        zoom = controls[0].slider(tr("Zoom", "التكبير"), 100, 200, 100, 10, format="%d%%", key="zoom")
        brightness = controls[1].slider(tr("Brightness", "السطوع"), 60, 140, 100, 5, format="%d%%", key="brightness")
        contrast = controls[2].slider(tr("Contrast", "التباين"), 60, 160, 100, 5, format="%d%%", key="contrast")
        if view == "activation":
            opacity = st.slider(tr("Activation opacity", "شفافية التنشيط"), 0, 100, 40, 5, format="%d%%")
            image = activation_overlay(image, activation, opacity)
        st.image(display_image(image, zoom, brightness, contrast), width=460)
        if view == "activation":
            st.caption(tr(
                "Colors rescale the random activation values for visibility. Bright areas show stronger activation.",
                "تُدرّج الألوان قيم التنشيط العشوائي لتسهيل رؤيتها. المناطق الأكثر سطوعًا تعني تنشيطًا أقوى.",
            ))

    with assessment.container(border=True, key="case_summary"):
        st.subheader(tr("Case assessment", "تقييم الحالة"))
        score = result["challenge"]["intervention_scores"]["original"]
        st.html(f"""
        <div class="work-assessment">
            <small>{tr("TBX11K reference label", "التصنيف المرجعي من TBX11K")}</small>
            <strong>{tr(*CASES[metadata["category"]])}</strong>
            <div class="demo-initial-score">
                <span>{tr("Initial demo score", "الدرجة التجريبية الأولية")}</span>
                <bdi>{score:.2%}</bdi>
            </div>
        </div>
        """)
        st.caption(tr(
            "The label comes from TBX11K. The score comes from the untrained demo model.",
            "يأتي التصنيف من TBX11K. وتأتي الدرجة من النموذج التجريبي غير المدرّب.",
        ))
        st.divider()
        st.markdown(tr("**Evidence verification**", "**التحقق من الأدلة**"))
        challenge = workflow.get("challenge")
        if challenge:
            label = tr(*STRESS_TESTS[challenge])
            st.caption(tr(f"Last input tested · {label}", f"آخر مدخل تم اختباره · {label}"))
        else:
            st.caption(tr("Compare the original scan with an edited version.", "قارن الصورة الأصلية بصورة معدّلة."))
        st.button(
            tr("Challenge", "الاختبار"),
            key="open_reliability", type="primary", on_click=go_to, args=("reliability",), width="stretch",
        )
        st.markdown(tr("**Recovery assessment**", "**تقييم إعادة المعالجة**"))
        last_recovery = workflow.get("recovery")
        if last_recovery and last_recovery["stress"] == (challenge or "clean"):
            action = tr(*ACTIONS[last_recovery["action"]])
            st.caption(tr(f"Demo action · {action}", f"الإجراء التجريبي · {action}"))
        else:
            st.caption(tr("See whether the demo router keeps or changes its output.", "انظر هل يُبقي الموجّه التجريبي ناتجه أم يغيّره."))
        st.button(
            tr("Correct", "التصحيح"),
            key="open_recovery", on_click=go_to, args=("recovery",), width="stretch",
        )
        with st.expander(tr("Model details", "تفاصيل النموذج")):
            grid = " × ".join(map(str, result["predict"]["localization_shape"][-2:]))
            st.write(tr(f"CEVR-Net · {grid} localization grid · Seed 42", f"CEVR-Net · شبكة تحديد الموضع {grid} · بذرة 42"))
    with st.expander(tr("Research case library", "مكتبة الحالات البحثية")):
        st.table(pd.DataFrame([
            {tr("Case", "الحالة"): key, tr("Dataset category", "فئة البيانات"): tr(*CASES[value["category"]]),
             tr("Project split", "جزء المشروع"): tr("Primary training", "التدريب الأولي")}
            for key, value in REFERENCE_XRAYS.items()
        ]))
        st.caption(tr("Select a case in the sidebar to use it across all workspaces.", "اختر حالة من الشريط الجانبي لاستخدامها في جميع مساحات العمل."))


def evidence_summary(signals):
    context = round(100 * signals["context_sensitivity"], 3)
    evidence = round(100 * abs(signals["evidence_dependence"]), 3)
    if context > evidence:
        interpretation = tr(
            "The classifier’s score changed more when the perimeter was suppressed than when activation was suppressed.",
            "تغيّرت درجة المصنّف عند تثبيط المحيط أكثر ممّا تغيّرت عند تثبيط التنشيط.",
        )
    elif evidence > context:
        interpretation = tr(
            "The classifier’s score changed more when activation was suppressed than when the perimeter was suppressed.",
            "تغيّرت درجة المصنّف عند تثبيط التنشيط أكثر ممّا تغيّرت عند تثبيط المحيط.",
        )
    else:
        interpretation = tr(
            "Both interventions changed the score by the same amount at the displayed precision.",
            "غيّر التدخلان الدرجة بالمقدار نفسه وفق دقة العرض.",
        )
    with st.container(border=True, key="evidence_interpretation"):
        st.subheader(tr("Evidence response summary", "ملخص استجابة الأدلة"))
        keys = ("context_sensitivity", "evidence_dependence", "control_adjusted_dependence")
        pieces = []
        for key in keys:
            label = escape(tr(*SIGNALS[key][0]))
            rounded = round(signals[key] * 100, 3)
            value = f"{rounded:+.3f}" if rounded and key != "context_sensitivity" else f"{abs(rounded):.3f}"
            unit = tr("pp", "نقطة مئوية")
            pieces.append(f'<div><dt>{label}</dt><dd><bdi>{value}</bdi> <small>{unit}</small></dd></div>')
        st.html(f'<dl class="evidence-measures">{"".join(pieces)}</dl>')
        st.write(interpretation)
        st.caption(tr(
            "pp means percentage points. Untrained outputs demonstrate the computation. Clinical reliability has not been validated.",
            "الوحدة هي النقاط المئوية. توضّح النواتج غير المدرّبة آلية الحساب. لم تُتحقق الموثوقية السريرية.",
        ))


def reliability_lab(scan):
    heading("reliability", (
        "Test how the same classifier responds when parts of its input or features are changed.",
        "اختبر كيف يستجيب المصنّف نفسه عند تعديل أجزاء من الصورة أو خصائصها.",
    ))
    st.caption(case_label(scan))
    workflow = case_workflow(scan)
    stress = st.segmented_control(
        tr("Pixel stress test", "اختبار تغيير البكسلات"), STRESS_TESTS,
        format_func=localized_labels(STRESS_TESTS).__getitem__, key=f"stress_picker_{scan}",
        default=workflow.get("challenge", "clean"),
    ) or "clean"
    original, before, _ = run_case(scan)
    result, after, _ = run_case(scan, stress)
    workflow["challenge"] = stress
    scores = result["challenge"]["intervention_scores"]
    signals = result["challenge"]["reliability_signature"]
    if stress != "clean":
        before_score = original["challenge"]["intervention_scores"]["original"]
        shift = 100 * (scores["original"] - before_score)
        st.caption(tr("Image edit response · Untrained model scores", "الاستجابة لتعديل الصورة · درجات النموذج غير المدرّب"))
        st.html(f"""
        <dl class="evidence-measures">
            <div><dt>{tr("Original X-ray", "صورة الأشعة الأصلية")}</dt><dd><bdi>{before_score:.2%}</bdi></dd></div>
            <div><dt>{tr(*STRESS_TESTS[stress])}</dt><dd><bdi>{scores["original"]:.2%}</bdi></dd></div>
            <div><dt>{tr("Score change", "تغيّر الدرجة")}</dt><dd><bdi>{shift:+.3f}</bdi> <small>{tr("pp", "نقطة مئوية")}</small></dd></div>
        </dl>
        """)
    comparison, features = st.columns(2, gap="medium")
    with comparison.container(border=True, key="pixel_viewer"):
        st.subheader(tr("Compare the images", "قارن الصورتين"))
        position = st.slider(
            tr("Before / after divider", "الفاصل قبل / بعد"),
            0, 100, 50, disabled=stress == "clean",
        )
        st.image(comparison_image(before, after, 100 if stress == "clean" else position), width=420)
        if stress == "clean":
            st.caption(tr("Choose Bright border or Corner marker to activate the comparison.",
                          "اختر إطارًا ساطعًا أو علامة في الزاوية لتفعيل المقارنة."))
        else:
            changed = np.count_nonzero(before != after) / before.size
            st.caption(tr(
                f"Left: original · Right: {tr(*STRESS_TESTS[stress])} · {changed:.2%} of pixels changed.",
                f"اليسار: الأصلية · اليمين: {tr(*STRESS_TESTS[stress])} · تغير {changed:.2%} من البكسلات.",
            ))
    with features.container(border=True, key="feature_viewer"):
        st.subheader(tr("Inspect the feature test", "افحص اختبار الخصائص"))
        selected = st.selectbox(
            tr("Feature intervention", "التدخل في الخصائص"), list(FEATURE_TESTS)[1:],
            format_func=localized_labels(FEATURE_TESTS).__getitem__,
        )
        views = {
            "region": tr("Suppressed regions", "المناطق المثبطة"),
            "before": tr("Original features", "الخصائص الأصلية"),
            "after": tr("Modified features", "الخصائص المعدّلة"),
        }
        display = st.segmented_control(tr("Map layer", "طبقة الخريطة"), views, default="region",
                                      format_func=views.get, label_visibility="collapsed") or "region"
        grid = result["challenge"]["feature_grid"]
        weights = np.asarray(grid["weights"][selected])
        if display == "region":
            st.image(suppression_overlay(after, weights), width=420)
            st.caption(tr(
                "Amber marks where the pooling weights were reduced. Brighter tiles indicate stronger suppression.",
                "يشير اللون الكهرماني إلى مواضع خفض أوزان التجميع. وتدل المربعات الأكثر سطوعًا على تثبيط أقوى.",
            ))
        else:
            base = np.asarray(grid["mean_activation"])
            values = base * weights if display == "after" else base
            rgb = to_uint8(color_map(values / max(base.max(), 1e-6)))
            st.image(Image.fromarray(rgb).resize(after.shape[::-1], Image.Resampling.NEAREST), width=420)
            st.caption(tr(
                "Both views share one scale for mean activation across channels. The modified view applies the pooling weights.",
                "يستخدم العرضان مقياسًا موحدًا لمتوسط التنشيط عبر القنوات. يطبّق العرض المعدّل أوزان التجميع.",
            ))

    st.caption(tr("Feature tests on the selected image", "اختبارات الخصائص على الصورة المختارة"))
    score_cards = st.columns(4)
    for card, (key, score) in zip(score_cards, scores.items()):
        difference = 100 * (score - scores["original"])
        label = tr("Unmodified features", "خصائص غير معدّلة") if key == "original" else tr(*FEATURE_TESTS[key])
        card.metric(
            label, f"{score:.2%}",
            f"{difference:+.3f} pp" if key != "original" else None,
            delta_color="off",
            help=tr("Changes are measured from the score with unmodified features.", "تُحسب الفروق من الدرجة باستخدام الخصائص غير المعدّلة."),
        )
    evidence_summary(signals)

    with st.expander(tr("Visualize score shifts", "تصوير تغير الدرجات"), expanded=True):
        label, value = tr("Intervention", "التدخل"), tr("Difference", "الفرق")
        chart_bars(
            [(tr(*FEATURE_TESTS[key]), 100 * (score - scores["original"])) for key, score in scores.items() if key != "original"],
            label, value, tr("Change from original score (percentage points)", "التغير عن الدرجة الأصلية (نقاط مئوية)"), "+.4f",
        )
    with st.expander(tr("Reliability measures and equations", "مقاييس الموثوقية والمعادلات")):
        st.caption(tr("These values describe changes in untrained scores.", "تصف هذه القيم التغيرات في درجات النموذج غير المدرّب."))
        for key, (label, description) in SIGNALS.items():
            value = f"{signals[key] * 100:+.3f} pp" if key not in ("map_mean", "map_max") else f"{signals[key]:.4f}"
            st.markdown(f"**{tr(*label)}** · `{value}`  \n{tr(*description)}")
        st.latex(r"\left[|q_0-q_c|,\ q_0-q_e,\ q_r-q_e,\ |q_l-q_h|,\ \mathrm{mean}(M),\ \max(M)\right]")
        feature = " × ".join(map(str, result["predict"]["feature_shape"][1:]))
        localization = " × ".join(map(str, result["predict"]["localization_shape"][1:]))
        st.code(f"Features: {feature}   |   Localization: {localization}\nRouter: 512 pooled features + score + entropy + 6 signals = 520", language=None)
    back, onward = st.columns(2)
    back.button(tr("Back to Clinical Workspace", "العودة إلى مساحة العمل السريرية"),
                on_click=go_to, args=("workspace",), width="stretch")
    onward.button(tr("Continue to Correct", "انتقل إلى التصحيح"),
                  on_click=go_to, args=("recovery",), type="primary", width="stretch")
