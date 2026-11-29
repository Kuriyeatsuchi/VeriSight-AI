"""Recovery Explorer and its illustrative decision replay."""

from html import escape
import json

import numpy as np
import pandas as pd
import streamlit as st

from case_views import case_workflow, chart_bars
from verisight import select_action, transition_utility
from workstation_ui import (
    ACTIONS, REFERENCE_XRAYS, STRESS_TESTS, TRANSITIONS, case_label, go_to, heading,
    localized_labels, run_case, tr,
)


WORKED_TRANSITIONS = {
    "evidence_focus": dict(zip(TRANSITIONS, [0.66, 0.19, 0, 0, 0.15])),
    "context_suppressed": dict(zip(TRANSITIONS, [0.80, 0.095, 0, 0, 0.105])),
}
WORKED_LOGITS = {"retain": -0.28, "evidence_focus": 0.49, "context_suppressed": 0.16}
WORKED_ACTIVATION_SHIFT_PP = -8.8
WORKED_MISS_COST = 3
REPLAY_GATES = {"lower": 0.0, "higher": 0.5}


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
        tr("Recovery view", "عرض إعادة التقييم"), ["live", "example"], default="live", key="recovery_view",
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
