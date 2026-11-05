from __future__ import annotations

import csv
import io
import json

import streamlit as st

import PersianTicketAssistant


st.set_page_config(page_title="Ticket Baseline", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@100..900&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Vazirmatn', sans-serif;
    }

    [data-testid="stMain"],
    [data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        direction: rtl;
        text-align: right;
    }

    [data-baseweb="tab-list"] {
        direction: rtl;
    }

    [data-baseweb="tab"] {
        direction: rtl;
    }

    [data-baseweb="select"],
    [role="listbox"],
    [role="option"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stButton"],
    [data-testid="stDownloadButton"] {
        display: flex;
        justify-content: flex-end;
    }

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        direction: rtl;
    }

    [data-testid="stMetric"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stExpander"] summary {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stAlert"] {
        direction: rtl;
        text-align: right;
    }

    /* راست‌چین کردن کل بخش آپلود */
    [data-testid="stFileUploader"] {
        direction: rtl;
        text-align: right;
    }

    /* قرار گرفتن دکمه در سمت راست و راهنما کنار آن */
    [data-testid="stFileUploaderDropzone"] {
        display: flex;
        flex-direction: row;
        direction: rtl;
    }

    /* مخفی کردن متن‌های اصلی، بدون مخفی کردن آیکون */
    [data-testid="stFileUploaderDropzoneInstructions"] > div {
        font-size: 0;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] > div > * {
        display: none;
    }

    /* نمایش یک نسخه از متن فارسی */
    [data-testid="stFileUploaderDropzoneInstructions"] > div::before {
        content: "فایل JSONL را اینجا بکشید و رها کنید";
        display: block;
        font-size: 14px;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] > div::after {
        content: "فقط فایل با پسوند .jsonl";
        display: block;
        font-size: 12px;
        opacity: 0.7;
    }

    /* فارسی کردن متن دکمه */
    [data-testid="stFileUploaderDropzone"] button {
        font-size: 0;
    }

    [data-testid="stFileUploaderDropzone"] button::after {
        content: "انتخاب فایل";
        font-size: 14px;
    }

    [data-testid="stNumberInput"] input,
    [data-testid="stJson"],
    [data-testid="stJson"] *,
    [data-testid="stCode"],
    pre,
    code {
        direction: ltr;
        text-align: left;
    }

    .st-key-ollama_model input,
    .st-key-decision_model input {
        direction: ltr;
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def agreement_label(value: object) -> str:
    if value is True:
        return "بله"
    if value is False:
        return "خیر"
    return "اجرا نشده / خطا"


def show_comparison(result: dict, prefix: str, title: str) -> None:
    st.write(f"**{title}**")
    cols = st.columns(3)
    cols[0].metric("توافق دسته‌بندی", agreement_label(result.get(f"{prefix}_category_agreement")))
    cols[1].metric("توافق فوریت", agreement_label(result.get(f"{prefix}_urgency_agreement")))
    cols[2].metric("توافق هر دو", agreement_label(result.get(f"{prefix}_agreement")))


st.title("تحلیل تیکت‌های پشتیبانی")

with st.sidebar:
    st.header("تنظیمات")

    compare_ollama = st.toggle("مقایسه با Ollama", value=False)
    model = st.text_input("نام مدل Ollama", value=PersianTicketAssistant.DEFAULT_MODEL, key="ollama_model")

    decision = st.toggle("مقایسه با SystemOne", value=False)
    decision_model = st.text_input("نام مدل SystemOne", value=PersianTicketAssistant.DEFAULT_DECISION_MODEL, key="decision_model")

    min_frequency = st.number_input("حداقل تکرار برای یادگیری کلیدواژه", min_value=2, max_value=20, value=2)

tab_single, tab_file, tab_corrections = st.tabs(["تحلیل پیام", "پردازش JSONL", "اصلاحات اپراتور و یادگیری"])


with tab_single:
    text = st.text_area("متن تیکت", height=120)

    if st.button("تحلیل", key="analyze"):
        if not text.strip():
            st.warning("متن تیکت را وارد کنید.")
        else:
            with st.spinner("در حال تحلیل تیکت..."):
                result = PersianTicketAssistant.process_ticket({"id": "STREAMLIT-1", "customer": "", "text": text}, compare_ollama=compare_ollama, model=model, decision=decision, decision_model=decision_model)

            cols = st.columns(3)
            cols[0].metric("Baseline", result["category"])
            cols[1].metric("فوریت", result["urgency"])
            cols[2].metric("Confidence", result["confidence"])

            st.write("**خلاصه:**", result["summary"])
            st.write("**اقدام پیشنهادی:**", result["action"])

            if compare_ollama:
                st.divider()
                ollama_cols = st.columns(2)

                ollama_cols[0].metric("Ollama", result["ollama_category"] or "نامشخص")
                ollama_cols[1].metric("فوریت", result["ollama_urgency"] or "نامشخص")

                st.write("**خلاصه:**", result["ollama_summary"] or "نامشخص")
                st.write("**اقدام پیشنهادی:**", result["ollama_action"] or "نامشخص")

                if result["ollama_error"]:
                    st.error(f"خطای Ollama: {result['ollama_error']}")

                show_comparison(result, "llm_baseline", "مقایسه Ollama با Baseline")

            if decision:
                st.divider()
                decision_cols = st.columns(2)

                decision_cols[0].metric("SystemOne", result["decision_category"] or "نامشخص")
                decision_cols[1].metric("فوریت", result["decision_urgency"] or "نامشخص")

                confidence_cols = st.columns(4)
                confidence_cols[0].metric("Confidence دسته‌بندی", f'{result["decision_category_confidence"]:.2f}' if result["decision_category_confidence"] != "" else "نامشخص")
                confidence_cols[1].metric("Probability دسته‌بندی", f'{result["decision_category_probability"]:.2f}' if result["decision_category_probability"] != "" else "نامشخص")
                confidence_cols[2].metric("Confidence فوریت", f'{result["decision_urgency_confidence"]:.2f}' if result["decision_urgency_confidence"] != "" else "نامشخص")
                confidence_cols[3].metric("Probability فوریت", f'{result["decision_urgency_probability"]:.2f}' if result["decision_urgency_probability"] != "" else "نامشخص")


                if result["decision_error"]:
                    st.error(f"خطای SystemOne: {result['decision_error']}")

                show_comparison(result, "decision_baseline", "مقایسه SystemOne با Baseline")

            if compare_ollama and decision:
                st.divider()
                show_comparison(result, "llm_decision", "مقایسه Ollama با SystemOne")
                show_comparison(result, "all", "توافق هر سه روش")

            with st.expander("امتیازها و قواعد فعال‌شده"):
                st.json(json.loads(result["category_scores"]))
                st.write(result["matched_rules"] or "قاعده‌ای فعال نشد.")


with tab_file:
    uploaded = st.file_uploader("فایل تیکت‌ها را بارگذاری کنید", type=["jsonl"], help="فقط فایل‌های با پسوند .jsonl پشتیبانی می‌شوند.")

    if uploaded:
        tickets = []
        warnings = []

        try:
            content = uploaded.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            content = ""
            st.error("کدگذاری فایل باید UTF-8 باشد.")
        for line_no, line in enumerate(content.splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("هر خط باید یک شیء JSON باشد")
                if not isinstance(item.get("text"), str):
                    raise ValueError("فیلد text باید یک رشته باشد")
                tickets.append(item)
            except (json.JSONDecodeError, ValueError) as exc:
                warnings.append(f"خط {line_no}: {exc}")

        for warning in warnings:
            st.warning(f"خط خراب نادیده گرفته شد: {warning}")

        if tickets and st.button("پردازش فایل", key="process_file"):
            learned = PersianTicketAssistant.load_learned_rules()
            with st.spinner("در حال پردازش تیکت‌ها..."):
                rows = [PersianTicketAssistant.process_ticket(ticket, compare_ollama=compare_ollama, model=model, learned_rules=learned, decision=decision, decision_model=decision_model) for ticket in tickets]
            fields = PersianTicketAssistant.csv_fields(compare_ollama=compare_ollama, decision=decision)
            display_fields = [field for field in fields if field not in ("category_scores", "matched_rules")]

            st.dataframe([{key: row[key] for key in display_fields} for row in rows], use_container_width=True, hide_index=True)

            for row in rows:
                if row.get("ollama_error"):
                    st.error(f"تیکت {row['id']} — خطای Ollama: {row['ollama_error']}")

                if row.get("decision_error"):
                    st.error(f"تیکت {row['id']} — خطای SystemOne: {row['decision_error']}")

            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()

            for row in rows:
                safe_row = {}

                for key, value in row.items():
                    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                        safe_row[key] = "'" + value
                    else:
                        safe_row[key] = value

                writer.writerow(safe_row)

            st.download_button("دانلود CSV", data=("\ufeff" + buffer.getvalue()).encode("utf-8"), file_name="report.csv", mime="text/csv")


with tab_corrections:
    st.write("دسته درست تیکت را انتخاب کنید تا اصلاح برای یادگیری ذخیره شود.")
    correction_text = st.text_area("متن تیکت اصلاح‌شده")
    corrected_category = st.selectbox("دستهٔ صحیح", options=list(PersianTicketAssistant.CATEGORIES), format_func=lambda category: f"{category} ({PersianTicketAssistant.CATEGORIES[category]})")

    if st.button("ثبت اصلاح اپراتور"):
        if not correction_text.strip():
            st.warning("متن تیکت را وارد کنید.")
        else:
            PersianTicketAssistant.save_operator_correction(correction_text, corrected_category)
            st.success("اصلاح در corrections.jsonl ذخیره شد.")

    st.divider()

    if st.button("یادگیری کلیدواژه‌ها از اصلاحات"):
        learned = PersianTicketAssistant.learn_keywords(min_frequency=int(min_frequency))
        count = sum(len(phrases) for phrases in learned.values())
        st.success(f"فایل learned_keywords.json به‌روزرسانی شد؛ {count} کلیدواژه موجود است.")

    st.caption(
        "یادگیری baseline بر پایه عبارت‌ های یک، دو و سه‌ واژه‌ای پرتکرار در نمونه‌ های اصلاح‌ شده است. "
        "برای جلوگیری از یادگیری نویز، هر عبارت باید حداقل در چند نمونه تکرار شود."
    )
