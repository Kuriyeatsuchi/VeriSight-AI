"""Case inspection, feature verification and recovery policy views."""

from html import escape
import json

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from verisight import select_action, transition_utility
from workstation_ui import (
    ACTIONS, CASES, FEATURE_TESTS, REFERENCE_XRAYS, SIGNALS, STRESS_TESTS, TRANSITIONS,
    activation_overlay, case_label, color_map, comparison_image, display_image, go_to,
    heading, localized_labels, run_case, suppression_overlay, to_uint8, tr,
)

WORKED_TRANSITIONS = {
    "evidence_focus": dict(zip(TRANSITIONS, [0.66, 0.19, 0, 0, 0.15])),
    "context_suppressed": dict(zip(TRANSITIONS, [0.80, 0.095, 0, 0, 0.105])),
}
WORKED_LOGITS = {"retain": -0.28, "evidence_focus": 0.49, "context_suppressed": 0.16}
WORKED_ACTIVATION_SHIFT_PP = -8.8
WORKED_MISS_COST = 3
REPLAY_GATES = {"lower": 0.0, "higher": 0.5}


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
            default="original", selection_mode="single", label_visibility="collapsed",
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
        st.html(f'<div class="work-assessment"><small>{tr("TBX11K reference label", "التصنيف المرجعي من TBX11K")}</small>'
                f'<strong>{tr(*CASES[metadata["category"]])}</strong></div>')
        st.caption(tr(
            "The assessment comes from the dataset. Challenge and Correct use the untrained demo model.",
            "يأتي هذا التقييم من مجموعة البيانات. يستخدم الاختبار والتصحيح النموذج التجريبي غير المدرّب.",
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
            value = f"{signals[key] * 100:.3f}" if key == "context_sensitivity" else f"{signals[key] * 100:+.3f}"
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
        default=workflow.get("challenge", "border"),
    ) or "clean"
    original, before, _ = run_case(scan)
    result, after, _ = run_case(scan, stress)
    workflow["challenge"] = stress
    scores = result["challenge"]["intervention_scores"]
    signals = result["challenge"]["reliability_signature"]
    score_cards = st.columns(4)
    for card, (key, score) in zip(score_cards, scores.items()):
        difference = 100 * (score - scores["original"])
        card.metric(
            tr(*FEATURE_TESTS[key]), f"{score:.2%}",
            f"{difference:+.3f} pp" if key != "original" else None,
            delta_color="off",
            help=tr("Untrained sigmoid score. Differences are measured from Original.", "درجة سيغمويد غير مدرّبة. تُحسب الفروق من الدرجة الأصلية."),
        )
    evidence_summary(signals)

    comparison, features = st.columns(2, gap="medium")
    with comparison.container(border=True, key="pixel_viewer"):
        st.subheader(tr("Compare the images", "قارن الصورتين"))
        position = st.slider(
            tr("Before / after divider", "الفاصل قبل / بعد"),
            0, 100, 50, disabled=stress == "clean",
        )
        st.image(comparison_image(before, after, 100 if stress == "clean" else position), width=420)
        changed = np.count_nonzero(before != after) / before.size
        input_delta = 100 * (scores["original"] - original["challenge"]["intervention_scores"]["original"])
        st.caption(tr(
            f"Left: original · Right: {tr(*STRESS_TESTS[stress])} · {changed:.2%} of pixels changed.",
            f"اليسار: الأصلية · اليمين: {tr(*STRESS_TESTS[stress])} · تغير {changed:.2%} من البكسلات.",
        ))
        st.caption(tr(f"Original-head score shift from the pixel edit: {input_delta:+.3f} pp.", f"تغيّر درجة الرأس الأصلي بعد تعديل البكسلات: {input_delta:+.3f} نقطة مئوية."))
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


def candidate_outputs(logits, thresholds):
    return {
        key: {
            "score": float((1 + np.tanh(logits[key] / 2)) / 2),
            "above_threshold": bool(logits[key] >= thresholds[key]),
        }
        for key in ACTIONS
    }


def action_comparison(outputs, utilities, chosen):
    st.subheader(tr("Compare the available actions", "قارن الإجراءات المتاحة"))
    headers = [
        tr("Action", "الإجراء"), tr("Output score", "درجة الناتج"),
        tr("Demo decision", "القرار التجريبي"), tr("Expected utility", "الفائدة المتوقعة"),
    ]
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    rows = []
    for key, output in outputs.items():
        label = tr("Original output", "الناتج الأصلي") if key == "retain" else tr(*ACTIONS[key])
        status = tr("Above threshold", "فوق العتبة") if output["above_threshold"] else tr("Below threshold", "دون العتبة")
        selected = f'<small>{tr("Selected", "مختار")}</small>' if key == chosen else ""
        active = ' class="selected"' if key == chosen else ""
        rows.append(
            f'<tr{active}><th scope="row">{escape(label)}{selected}</th>'
            f'<td><bdi>{output["score"]:.2%}</bdi></td><td>{status}</td>'
            f'<td><bdi>{utilities[key]:+.3f}</bdi></td></tr>'
        )
    st.html(f'<table class="recovery-actions"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>')
    st.caption(tr(
        "Output scores are sigmoid values. The demo decision compares each output with its threshold. Retaining has zero utility by definition.",
        "درجات الناتج هي قيم سيغمويد. يقارن القرار التجريبي كل ناتج بعتبته. فائدة الإبقاء تساوي صفرًا بالتعريف.",
    ))


def policy_controls(settings_key, default_cost, default_gate):
    controls = st.columns(2)
    cost = controls[0].slider(tr("Cost of a missed case", "تكلفة الحالة الفائتة"), 1, 8, default_cost,
                              format="%d×", key=f"miss_cost_{settings_key}")
    gate = controls[1].slider(tr("Minimum utility to switch", "الحد الأدنى للفائدة للتبديل"), 0.0, 1.0,
                              default_gate, step=0.05, key=f"utility_gate_{settings_key}")
    return cost, gate


def replay_controls(original_score):
    st.subheader(tr("Why did the router switch?", "لماذا غيّر الموجّه قراره؟"))
    st.caption(tr(
        "Illustrative example. The output scores, feature response, and transition probabilities are set for this demonstration.",
        "مثال توضيحي. حُدّدت درجات الناتج واستجابة الخصائص واحتمالات التحول لهذا العرض.",
    ))
    st.html(f"""
    <dl class="replay-evidence">
        <div>
            <dt>{tr("Predict", "التنبؤ")}</dt>
            <dd><bdi>{original_score:.2%}</bdi><span>{tr("Original output score", "درجة الناتج الأصلي")}</span></dd>
        </div>
        <div>
            <dt>{tr("Challenge", "الاختبار")}</dt>
            <dd><bdi>{WORKED_ACTIVATION_SHIFT_PP:+.1f} {tr("pp", "نقطة مئوية")}</bdi><span>{tr("Score change after suppressing activation", "تغيّر الدرجة بعد تثبيط التنشيط")}</span></dd>
        </div>
    </dl>
    """)
    presets = {
        "lower": (f"{REPLAY_GATES['lower']:.2f} · Lower gate", f"{REPLAY_GATES['lower']:.2f} · عتبة منخفضة"),
        "higher": (f"{REPLAY_GATES['higher']:.2f} · Higher gate", f"{REPLAY_GATES['higher']:.2f} · عتبة أعلى"),
        "custom": ("Custom", "مخصّصة"),
    }
    choice = st.radio(
        tr("Correct · Minimum gain required to switch", "التصحيح · الحد الأدنى للفائدة للتبديل"),
        presets, horizontal=True, format_func=localized_labels(presets).__getitem__, key="replay_gate",
    )
    if choice == "custom":
        return policy_controls("example", WORKED_MISS_COST, REPLAY_GATES["lower"])
    return WORKED_MISS_COST, REPLAY_GATES[choice]


def replay_outcome(best, gate, chosen):
    switched = chosen != "retain"
    action = tr(*ACTIONS[chosen])
    relation = ">" if switched else "≤"
    scale = max(1.0, best, gate)
    fill = max(0.0, best) / scale * 100
    marker = gate / scale * 100
    explanation = tr(
        "The best alternative clears the gate, so the router reassesses."
        if switched else "The best alternative does not clear the gate, so the router keeps the original output.",
        "يتجاوز أفضل بديل العتبة، فيختار الموجّه إعادة التقييم."
        if switched else "لا يتجاوز أفضل بديل العتبة، فيُبقي الموجّه الناتج الأصلي.",
    )
    st.html(f"""
    <div class="replay-outcome {'switch' if switched else 'retain'}">
        <div class="replay-outcome-heading">
            <small>{tr("Selected action", "الإجراء المختار")}</small>
            <strong>{escape(action)}</strong>
        </div>
        <div class="replay-score-line">
            <span>{tr("Best expected gain", "أعلى فائدة متوقعة")} <bdi>{best:+.2f}</bdi></span>
            <span>{tr("Required gain", "الفائدة المطلوبة")} <bdi>{gate:.2f}</bdi></span>
        </div>
        <div class="replay-gauge" aria-hidden="true">
            <div class="replay-fill" style="inline-size:{fill:.4f}%"></div>
            <div class="replay-marker" style="inset-inline-start:{marker:.4f}%"></div>
        </div>
        <p><bdi class="replay-rule">{best:+.2f} {escape(relation)} {gate:.2f}</bdi> {escape(explanation)}</p>
    </div>
    """)


def recovery_explorer(scan):
    heading("recovery", (
        "See why the routing policy keeps the initial output or chooses a reassessment.",
        "تعرّف على سبب إبقاء سياسة التوجيه على الناتج الأولي أو اختيارها إعادة التقييم.",
    ))
    source = st.segmented_control(
        tr("Recovery view", "عرض إعادة التقييم"), ["live", "example"], default="live",
        format_func=localized_labels({
            "live": ("Live untrained router", "الموجّه الحي غير المدرّب"),
            "example": ("Decision replay", "إعادة عرض القرار"),
        }).__getitem__,
    ) or "live"
    workflow = case_workflow(scan)
    stress = workflow.get("challenge", "clean")
    if source == "live":
        result, _, _ = run_case(scan, stress)
        live = result["correct"]
        transitions = live["transition_probabilities"]
        outputs = candidate_outputs(result["predict"]["action_logits"], live["action_thresholds"])
        default_gate = live["utility_gate"]
        default_cost = int(live["fn_cost"])
        previous = workflow.get("recovery")
        if previous and previous["stress"] == stress:
            default_cost, default_gate = previous["cost"], previous["gate"]
        st.caption(f"{case_label(scan)} · {tr(*STRESS_TESTS[stress])}")
        cost, gate = policy_controls(f"{scan}_{stress}", default_cost, default_gate)
    else:
        transitions = WORKED_TRANSITIONS
        outputs = candidate_outputs(WORKED_LOGITS, dict.fromkeys(ACTIONS, 0))
        replay_panel = st.container(border=True, key="decision_replay")
        with replay_panel:
            cost, gate = replay_controls(outputs["retain"]["score"])
    probabilities = np.array([[transitions[key][event] for event in TRANSITIONS] for key in tuple(ACTIONS)[1:]])
    alternatives = transition_utility(probabilities, cost)
    chosen = tuple(ACTIONS)[select_action(alternatives[None, :], gate)[0]]
    if source == "live":
        workflow["recovery"] = {"stress": stress, "action": chosen, "cost": cost, "gate": gate}
    action_values = dict(zip(ACTIONS, [0.0, *map(float, alternatives)]))
    best = float(alternatives.max())

    if source == "live":
        with st.container(border=True, key="router_outcome"):
            st.subheader(tr("Final selected action", "الإجراء النهائي المختار"))
            st.html(f'<strong class="recovery-selected">{escape(tr(*ACTIONS[chosen]))}</strong>')
            if chosen == "retain":
                reason = tr(f"The best alternative scored {best:+.3f}. It had to exceed {gate:.2f} to switch.",
                            f"بلغت درجة أفضل بديل {best:+.3f}. وكان يجب أن تتجاوز {gate:.2f} للتبديل.")
            else:
                reason = tr(f"This action reached {best:+.3f}, the highest utility above the {gate:.2f} gate.",
                            f"بلغ هذا الإجراء {best:+.3f}، وهي أعلى فائدة تتجاوز عتبة {gate:.2f}.")
            st.write(reason)
    else:
        with replay_panel:
            replay_outcome(best, gate, chosen)
    action_comparison(outputs, action_values, chosen)

    st.subheader(tr("Router transition probabilities", "احتمالات التحول لدى الموجّه"))
    st.caption(tr(
        "Each column shows the estimated chance that an alternative action fixes or introduces an error."
        if source == "live" else "The illustrative probabilities feed the same utility calculation as the live router.",
        "يوضح كل عمود الاحتمال المقدّر لتصحيح خطأ أو حدوثه عند اختيار إجراء بديل."
        if source == "live" else "تُستخدم الاحتمالات التوضيحية في حساب الفائدة نفسه المستخدَم لدى الموجّه الحي.",
    ))
    transition_labels = {
        "evidence_focus": tr("Evidence-focused", "التركيز على الأدلة"),
        "context_suppressed": tr("Context-suppressed", "تثبيط السياق"),
    }
    rows = pd.DataFrame({
        tr("Outcome", "النتيجة"): [tr(*labels) for labels in TRANSITIONS.values()],
        **{transition_labels[key]: [f"{value[event]:.1%}" for event in TRANSITIONS] for key, value in transitions.items()},
    })
    st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander(tr("How utility is calculated", "كيفية حساب الفائدة")):
        st.write(tr(
            "The model weighs the chance of correcting errors against the chance of introducing them. Changing the cost and gate replays the same router outputs.",
            "يوازن النموذج بين احتمال تصحيح الأخطاء واحتمال التسبب فيها. تعيد تغييرات التكلفة والعتبة استخدام نواتج الموجّه نفسها.",
        ))
        st.latex(r"U(a)=w[P(FN\to TP)-P(TP\to FN)]+P(FP\to TN)-P(TN\to FP)")
        label, value = tr("Action", "الإجراء"), tr("Utility", "الفائدة")
        chart_bars([(tr(*ACTIONS[key]), score) for key, score in action_values.items()],
                   label, value, tr("Expected utility relative to retaining", "الفائدة المتوقعة مقارنة بالإبقاء"), "+.3f")
        if source == "live":
            st.caption(tr("The transition probabilities of the live router are untrained and uncalibrated.", "احتمالات التحول من الموجّه الحي غير مدرّبة وغير معايرة."))

    if source == "live":
        trace = {
            "case": scan, "provenance": REFERENCE_XRAYS[scan], "model_status": result["status"],
            "pixel_stress": stress, "intervention_scores": result["challenge"]["intervention_scores"],
            "reliability_signals": result["challenge"]["reliability_signature"],
            "routing": {"miss_cost": cost, "gate": gate, "selected": chosen, "utilities": action_values,
                        "candidate_outputs": outputs, "transition_probabilities": transitions},
        }
        st.download_button(tr("Download lab trace (JSON)", "تنزيل سجل المختبر (JSON)"),
                           json.dumps(trace, indent=2), f"{scan}_lab_trace.json", "application/json")
    st.button(tr("Back to Clinical Workspace", "العودة إلى مساحة العمل السريرية"),
              on_click=go_to, args=("workspace",))
