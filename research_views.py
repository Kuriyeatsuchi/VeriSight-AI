"""Reported experiments, architecture and session-local usability feedback."""

from collections import Counter
from html import escape
import json

import streamlit as st

from workstation_ui import REPORTED, ROOT, SECTIONS, heading, localized_labels, tr

METRICS = {
    "accuracy_pct": ("Accuracy", "الدقة"),
    "sensitivity_pct": ("Sensitivity", "الحساسية"),
    "specificity_pct": ("Specificity", "النوعية"),
    "auroc_pct": ("AUROC", "المساحة تحت منحنى ROC"),
}
METRIC_GUIDES = {
    "sensitivity_pct": ("Of the scans labeled TB, how many did the model flag?", "كم صورة صنّفتها مجموعة البيانات على أنها سل رصدها النموذج؟"),
    "specificity_pct": ("Of the scans labeled non-TB, how many did the model leave unflagged?", "كم صورة صنّفتها مجموعة البيانات على أنها غير مصابة بالسل ولم يضع النموذج عليها إشارة؟"),
    "accuracy_pct": ("Of all test scans, how many did the model classify correctly?", "كم صورة من صور الاختبار صنّفها النموذج تصنيفًا صحيحًا؟"),
    "auroc_pct": ("How well did the model rank TB scans above non-TB scans across thresholds?", "ما مدى قدرة النموذج على ترتيب صور السل فوق صور غير السل عبر عتبات مختلفة؟"),
}
MODEL_GUIDES = {
    "ResNet-18": ("Baseline model", "النموذج المرجعي"),
    "CEVR primary": ("Before adaptive recovery", "قبل إعادة التقييم التكيّفي"),
    "VeriSight": ("With adaptive recovery", "مع إعادة التقييم التكيّفي"),
}
SPLITS = {
    "primary_train": ("Primary training", "التدريب الأولي"),
    "recovery_train": ("Router training", "تدريب الموجّه"),
    "calibration": ("Calibration", "المعايرة"),
    "test": ("Held-out test", "اختبار مستقل"),
    "total": ("Total", "الإجمالي"),
}


@st.cache_data(show_spinner=False)
def load_benchmark():
    return json.loads((REPORTED / "benchmark_results.json").read_text())


@st.cache_data(show_spinner=False)
def data_composition():
    manifest = json.loads((ROOT / "verisight_data_manifest.json").read_text())
    return Counter(row["category"] for records in manifest["splits"].values() for row in records)


def study_header(test_n, reference_counts):
    cohort = [
        (tr("Held-out scans", "صور اختبار مستقلة"), test_n),
        (tr("Labeled TB", "مصنّفة سل"), reference_counts["TP"] + reference_counts["FN"]),
        (tr("Labeled non-TB", "مصنّفة غير السل"), reference_counts["TN"] + reference_counts["FP"]),
    ]
    with st.container(key="research_hero"):
        st.html(f"""
        <div class="research-masthead">
            <span>TBX11K</span>
            <span class="research-provenance">{tr("Team-reported benchmark", "نتائج أبلغ عنها الفريق")}</span>
        </div>
        """)
        st.title(tr(*SECTIONS["research"]))
        st.html('<dl class="research-cohort">' + "".join(
            f'<div><dt>{escape(label)}</dt><dd><bdi>{value:,}</bdi></dd></div>' for label, value in cohort
        ) + '</dl>')


def results_table(headers, rows):
    header = "".join(f'<th scope="col">{escape(str(value))}</th>' for value in headers)
    body = "".join(
        f'<tr><th scope="row">{escape(str(first))}</th>'
        + "".join(f'<td>{escape(str(value))}</td>' for value in remaining)
        + '</tr>'
        for first, *remaining in rows
    )
    st.html(f'<table class="research-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>')


def comparison_rows(rows):
    cards = []
    for model, description, value, share in rows:
        kind = " featured" if model == "VeriSight" else ""
        cards.append(f"""
        <li class="research-comparison-row{kind}">
            <div class="research-row-label"><strong><bdi>{escape(model)}</bdi></strong><span>{escape(description)}</span></div>
            <strong class="research-number"><bdi>{escape(value)}</bdi></strong>
            <div class="research-bar" aria-hidden="true"><span style="width:{share:.2f}%"></span></div>
        </li>
        """)
    st.html(f'<ul class="research-comparison" role="list">{"".join(cards)}</ul>')


def screening_comparison(models, counts):
    st.subheader(tr("Screening model comparison", "مقارنة نماذج الفحص"))
    metrics = ["sensitivity_pct", "specificity_pct", "accuracy_pct", "auroc_pct"]
    metric = st.segmented_control(
        tr("Choose a metric", "اختر مقياسًا"), metrics, default=metrics[0],
        format_func=localized_labels(METRICS).__getitem__,
    ) or metrics[0]
    st.write(tr(*METRIC_GUIDES[metric]))
    rows = []
    for name, model in models.items():
        row = counts[name]
        if metric == "sensitivity_pct":
            detail = tr(f"{row['TP']:,} of {row['TP'] + row['FN']:,} TB scans flagged", f"رصد {row['TP']:,} من {row['TP'] + row['FN']:,} صورة سل")
        elif metric == "specificity_pct":
            detail = tr(f"{row['TN']:,} of {row['TN'] + row['FP']:,} non-TB scans left unflagged", f"لم تُعلَّم {row['TN']:,} من {row['TN'] + row['FP']:,} صورة غير مصابة")
        elif metric == "accuracy_pct":
            correct = row["TP"] + row["TN"]
            detail = tr(f"{correct:,} of {row['total']:,} scans classified correctly", f"صُنّفت {correct:,} من {row['total']:,} صورة تصنيفًا صحيحًا")
        else:
            detail = ""
        score = model[metric]
        description = " · ".join(filter(None, (tr(*MODEL_GUIDES[name]), detail)))
        rows.append((name, description, f"{score:.2f}%", score))
    comparison_rows(rows)

    with st.expander(tr("See all screening metrics", "عرض جميع مقاييس الفحص")):
        results_table(
            [tr("Model", "النموذج"), *[tr(*METRICS[key]) for key in metrics]],
            [[name, *[f"{model[key]:.2f}%" for key in metrics]] for name, model in models.items()],
        )


def confusion_matrix(counts):
    description, control = st.columns([1.75, 1], gap="small", vertical_alignment="bottom")
    description.subheader(tr("Confusion matrix", "مصفوفة الالتباس"))
    description.caption(tr(
        "Read across to compare the dataset label with the model output.",
        "اقرأ كل صف لمقارنة تصنيف البيانات مع ناتج النموذج.",
    ))
    selected = control.selectbox(
        tr("Screening model", "نموذج الفحص"), counts, index=len(counts) - 1, key="matrix_model",
    )
    row = counts[selected]

    def cell(key, english, arabic, kind):
        return f'<td class="{kind}"><bdi class="research-number">{row[key]:,}</bdi><span>{tr(english, arabic)}</span></td>'

    st.html(f"""
    <table class="research-table research-matrix" aria-label="{tr("Screening outcomes by dataset label and model output", "نتائج الفحص حسب تصنيف البيانات وناتج النموذج")}">
        <colgroup><col style="width:24%"></colgroup><colgroup><col span="2" style="width:38%"></colgroup>
        <thead>
            <tr><td></td><th colspan="2" scope="colgroup">{tr("Model output", "ناتج النموذج")}</th></tr>
            <tr><th scope="col">{tr("Dataset label", "تصنيف البيانات")}</th>
                <th scope="col">{tr("Flagged TB", "أشار إلى السل")}</th>
                <th scope="col">{tr("Did not flag TB", "لم يشر إلى السل")}</th></tr>
        </thead>
        <tbody>
            <tr><th scope="row">{tr("TB", "سل")}<span>{row['TP'] + row['FN']:,} {tr("scans", "صورة")}</span></th>
                {cell("TP", "Correctly flagged", "رُصدت بشكل صحيح", "correct")}
                {cell("FN", "Missed TB", "حالات سل فائتة", "error")}</tr>
            <tr><th scope="row">{tr("Non-TB", "غير السل")}<span>{row['TN'] + row['FP']:,} {tr("scans", "صورة")}</span></th>
                {cell("FP", "False alarms", "إنذارات كاذبة", "error")}
                {cell("TN", "Correctly unflagged", "لم يُشر إليها بشكل صحيح", "correct")}</tr>
        </tbody>
    </table>
    """)
    st.caption(tr("Counts were reconstructed from the team’s reported rates.", "أُعيد بناء الأعداد من النسب التي أبلغ عنها الفريق."))


def recovery_results(tables, counts, summary):
    st.subheader(tr("Missed TB scans by model", "صور السل الفائتة حسب النموذج"))
    maximum = max(row["FN"] for row in counts.values())
    comparison_rows([
        (name, tr(*MODEL_GUIDES[name]), tr(f"{row['FN']} missed", f"{row['FN']} فائتة"), row["FN"] * 100 / maximum)
        for name, row in counts.items()
    ])
    transitions = {row["transition"]: row["count"] for row in tables["recovery_transitions"]}
    before, after = summary["missed_cases_before"], summary["missed_cases_after"]
    reduction = summary["missed_case_reduction_pct"]
    st.subheader(tr("What changed after recovery", "ما الذي تغيّر بعد إعادة التقييم؟"))
    steps = [
        (tr("Initially missed", "فائتة في البداية"), str(before), ""),
        (tr("Recovered", "استُعيدت"), f"−{transitions['FN_to_TP']}", "positive"),
        (tr("New misses", "حالات فائتة جديدة"), f"+{transitions['TP_to_FN']}", "caution"),
        (tr("Missed after recovery", "فائتة بعد إعادة التقييم"), str(after), "positive"),
    ]
    st.html('<ol class="research-recovery-flow" role="list">' + "".join(
        f'<li class="{kind}"><bdi class="research-number">{value}</bdi><span>{escape(label)}</span></li>'
        for label, value, kind in steps
    ) + '</ol>')
    st.write(tr(
        f"VeriSight had {reduction:.0f}% fewer missed TB scans than CEVR before recovery.",
        f"انخفضت صور السل الفائتة لدى VeriSight بنسبة {reduction:.0f}% مقارنةً بـ CEVR قبل إعادة التقييم.",
    ))
    st.caption(tr(
        f"Recovery also corrected {transitions['FP_to_TN']} false alarms and introduced {transitions['TN_to_FP']} new ones.",
        f"صححت إعادة التقييم أيضًا {transitions['FP_to_TN']} إنذارات كاذبة وأضافت {transitions['TN_to_FP']} إنذارات جديدة.",
    ))
    with st.expander(tr("Compare recovery strategies", "قارن استراتيجيات إعادة التقييم")):
        results_table(
            [tr("Strategy", "الاستراتيجية"), tr("Initial errors", "الأخطاء الأولية"),
             tr("Fixed", "المصحّحة"), tr("New errors", "الأخطاء الجديدة"),
             tr("Final errors", "الأخطاء النهائية"), tr("Net reduction", "صافي الانخفاض")],
            [[row["strategy"], row["initial_errors"], row["fixed"], row["new_errors"], row["final_errors"],
              f"{row['net_reduction_pct']:.2f}%"] for row in tables["adaptive_recovery"]],
        )


def research_dashboard():
    benchmark = load_benchmark()
    tables = benchmark["tables"]
    models = {row["model"]: row for row in tables["screening_performance"]}
    counts = {row["model"]: row for row in tables["confusion_counts"]}
    study_header(benchmark["test_n"], next(iter(counts.values())))
    screening, matrix, recovery, dataset = st.tabs([
        tr("Screening results", "نتائج الفحص"), tr("Confusion matrix", "مصفوفة الالتباس"), tr("Recovery", "إعادة التقييم"),
        tr("Data & report", "البيانات والتقرير"),
    ])

    with screening:
        with st.container(border=True, key="research_screening"):
            screening_comparison(models, counts)
        with st.expander(tr("Robustness on edited scans", "المتانة على الصور المعدّلة")):
            st.write(tr(
                "This test measures how much AUROC dropped when the images were edited. A smaller drop means the score was less affected on this test.",
                "يقيس هذا الاختبار انخفاض AUROC عند تعديل الصور. ويعني الانخفاض الأصغر أن الدرجة تأثرت بدرجة أقل في هذا الاختبار.",
            ))
            results_table(
                [tr("Model", "النموذج"), tr("Original", "الأصلية"), tr("Edited", "المعدّلة"), tr("Drop (pp)", "الانخفاض (نقطة مئوية)")],
                [[row["model"], f"{row['clean_auroc_pct']:.2f}%", f"{row['challenged_auroc_pct']:.2f}%",
                  f"{row['drop_pp']:.2f}"] for row in tables["robustness"]],
            )

    with matrix:
        with st.container(border=True, key="research_confusion"):
            confusion_matrix(counts)

    with recovery:
        with st.container(border=True, key="research_recovery"):
            recovery_results(tables, counts, benchmark["derived_summary"])

    with dataset:
        st.subheader(tr("Dataset composition", "تكوين مجموعة البيانات"))
        composition = data_composition()
        for column, (label, count) in zip(st.columns(3), [
            (tr("Healthy", "سليم"), composition["health"]),
            (tr("Sick, non-TB", "مرض غير السل"), composition["sick"]),
            (tr("Active TB", "سل نشط"), composition["active_tb"] + composition["mixed_tb"]),
        ]):
            column.metric(label, f"{count:,}")
        st.caption(tr("These totals cover all study splits, including training and testing.", "تشمل هذه الأعداد جميع مجموعات الدراسة، بما في ذلك التدريب والاختبار."))
        results_table(
            [tr("Split", "المجموعة"), tr("Non-TB scans", "صور غير السل"),
             tr("Active TB scans", "صور السل النشط"), tr("Total", "الإجمالي")],
            [[tr(*SPLITS[row["split"]]), f"{row['non_tb']:,}", f"{row['active_tb']:,}", f"{row['total']:,}"]
             for row in tables["data_splits"]],
        )
        st.download_button(tr("Download technical report (PDF)", "تنزيل التقرير التقني (PDF)"),
                           (REPORTED / "technical_report.pdf").read_bytes(), "VeriSight_Technical_Report.pdf", "application/pdf")

    st.caption(tr(
        "Source: the team’s technical report. Raw predictions are unavailable for independent verification.",
        "المصدر: التقرير التقني للفريق. التنبؤات الخام غير متاحة للتحقق المستقل.",
    ))


def architecture_page():
    heading("architecture", (
        "Counterfactual Evidence Verification and Recovery (CEVR-Net)",
        "التحقق من الأدلة وإعادة التقييم باختبارات افتراضية (CEVR-Net)",
    ))
    steps = [
        (("Predict", "التنبؤ"), ("ResNet-18 builds 512 × 16 × 16 features and a 32 × 32 localization grid.",
                                  "تبني ResNet-18 خصائص بحجم 512 × 16 × 16 وشبكة تحديد موضع بحجم 32 × 32.")),
        (("Challenge", "الاختبار"), ("One head re-scores the features with perimeter, activation and shifted-control weights.",
                                    "يعيد رأس واحد حساب الدرجات باستخدام أوزان المحيط والتنشيط والضبط بالإزاحة.")),
        (("Correct", "التصحيح"), ("A 520-input router estimates five error transitions for each alternative action.",
                                  "يقدّر موجّه بـ520 مدخلًا خمسة تحولات للأخطاء لكل إجراء بديل.")),
    ]
    for column, (title, description) in zip(st.columns(3), steps):
        with column.container(border=True):
            st.subheader(tr(*title))
            st.write(tr(*description))
    st.subheader(tr("Model and data limitations", "حدود النموذج والبيانات"))
    st.markdown(tr(
        """- **Live workstation.** Seed-42 random weights. Scores, activation maps and router probabilities illustrate computation.
- **Public cases.** Three TBX11K examples from the project's primary training split. The source categories are dataset labels.
- **Reported research.** The archived benchmark is a team-reported held-out evaluation. Trained checkpoints and case-level logs are unavailable here.
- **Before clinical evaluation.** Calibrate on independent data and test performance across sites and patient groups with clinical oversight.""",
        """- **محطة العمل الحيّة.** أوزان عشوائية ببذرة 42. توضّح الدرجات والخرائط واحتمالات التوجيه آلية الحساب.
- **الحالات العامة.** ثلاث صور من TBX11K ضمن مجموعة التدريب الأولي للمشروع. الفئات هي تصنيفات مجموعة البيانات.
- **الأبحاث المُبلّغ عنها.** نتائج الاختبار المستقل مُبلّغ عنها من الفريق. الأوزان المدرّبة والسجلات الفردية غير متاحة هنا.
- **قبل التقييم السريري.** تُعاير النتائج على بيانات مستقلة، ويُختبر الأداء عبر المواقع ومجموعات المرضى تحت إشراف سريري.""",
    ))
    st.caption(tr(
        "The research design could be tested on other imaging tasks after task-specific retraining and validation.",
        "يمكن اختبار التصميم البحثي مع مهام تصوير أخرى بعد إعادة التدريب والتحقق لكل مهمة.",
    ))
    st.markdown(tr(
        "TBX11K images by Liu et al., Media Computing Lab, Nankai University. [Dataset and paper](https://mmcheng.net/tb/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
        "صور TBX11K من ليو وآخرين، مختبر الحوسبة الإعلامية، جامعة نانكاي. [البيانات والبحث](https://mmcheng.net/tb/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
    ))

    with st.container(border=True):
        st.subheader(tr("Workstation feedback", "ملاحظات حول محطة العمل"))
        st.caption(tr(
            "Rate how clear the interface is. Responses stay in this browser session until exported.",
            "قيّم وضوح الواجهة. تبقى الإجابات في جلسة المتصفح هذه حتى تصديرها.",
        ))
        with st.form("workstation_feedback"):
            ease = st.select_slider(tr("Ease of navigating", "سهولة التنقل"), [1, 2, 3, 4, 5], value=3)
            explanation = st.select_slider(tr("Clarity of the recovery explanation", "وضوح تفسير إعادة التقييم"),
                                           [1, 2, 3, 4, 5], value=3)
            st.caption(tr("1 = difficult to understand · 5 = very clear", "1 = صعب الفهم · 5 = واضح جدًا"))
            if st.form_submit_button(tr("Save session feedback", "احفظ ملاحظات الجلسة")):
                st.session_state.usability_feedback = {"ease_of_navigation": ease, "recovery_explanation_clarity": explanation}
        if "usability_feedback" in st.session_state:
            st.success(tr("Feedback saved for this session.", "حُفظت الملاحظات لهذه الجلسة."))
            st.download_button(tr("Download feedback (JSON)", "تنزيل الملاحظات (JSON)"),
                               json.dumps(st.session_state.usability_feedback, indent=2), "workstation_feedback.json", "application/json")
