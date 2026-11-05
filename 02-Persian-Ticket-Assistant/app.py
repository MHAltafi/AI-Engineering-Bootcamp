from __future__ import annotations

import csv
import io
import json

import streamlit as st

import solution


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

    .st-key-ollama_model input {
        direction: ltr;
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("تحلیل تیکت‌های پشتیبانی")

with st.sidebar:
    st.header("تنظیمات")
    compare_ollama = st.toggle("مقایسه با Ollama", value=False)
    model = st.text_input("نام مدل Ollama", value=solution.DEFAULT_MODEL)
    min_frequency = st.number_input(
        "حداقل تکرار برای یادگیری کلیدواژه",
        min_value=2,
        max_value=20,
        value=2,
    )

tab_single, tab_file, tab_corrections = st.tabs(
    ["تحلیل پیام", "پردازش JSONL", "اصلاحات اپراتور و یادگیری"]
)


with tab_single:
    text = st.text_area("متن تیکت", height=120)
    if st.button("تحلیل", key="analyze"):
        if not text.strip():
            st.warning("متن تیکت را وارد کنید.")
        else:
            result = solution.process_ticket(
                {"id": "STREAMLIT-1", "customer": "", "text": text},
                compare_ollama=compare_ollama,
                model=model,
            )

            cols = st.columns(4)
            cols[0].metric("Baseline", result["category"])
            cols[1].metric("فوریت", result["urgency"])
            cols[2].metric("Confidence", result["confidence"])
            cols[3].metric("توافق دسته‌بندی", result["agreement"] or "اجرا نشده")

            st.write("**خلاصه:**", result["summary"])
            st.write("**اقدام پیشنهادی:**", result["action"])

            if compare_ollama:
                ollama_cols = st.columns(4)

                ollama_cols[0].metric("Ollama", result["ollama_category"] or "نامشخص")
                ollama_cols[1].metric("فوریت", result["ollama_urgency"] or "نامشخص")

                st.write("**خلاصه:**", result["ollama_summary"] or "نامشخص")
                st.write("**اقدام پیشنهادی:**", result["ollama_action"] or "نامشخص")

                if result["ollama_error"]:
                    st.error(f"خطای Ollama: {result['ollama_error']}")


            with st.expander("امتیازها و قواعد فعال‌شده"):
                st.json(json.loads(result["category_scores"]))
                st.write(result["matched_rules"] or "قاعده‌ای فعال نشد.")


with tab_file:
    uploaded = st.file_uploader("فایل تیکت‌ها را بارگذاری کنید", type=["jsonl"], help="فقط فایل‌های با پسوند .jsonl پشتیبانی می‌شوند.",)
    if uploaded:
        tickets = []
        warnings = []
        content = uploaded.getvalue().decode("utf-8-sig")

        for line_no, line in enumerate(content.splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("هر خط باید یک شیء JSON باشد")
                tickets.append(item)
            except (json.JSONDecodeError, ValueError) as exc:
                warnings.append(f"خط {line_no}: {exc}")

        for warning in warnings:
            st.warning(f"خط خراب نادیده گرفته شد: {warning}")

        if tickets and st.button("پردازش فایل", key="process_file"):
            learned = solution.load_learned_rules()
            rows = [
                solution.process_ticket(ticket, compare_ollama, model, learned)
                for ticket in tickets
            ]
            st.dataframe(
                [
                    {
                        key: row[key]
                        for key in (
                            "id", "customer", "category", "urgency",
                            "summary", "action", "confidence",
                            "ollama_category", "ollama_urgency", "agreement",
                        )
                    }
                    for row in rows
                ],
                use_container_width=True,
                hide_index=True,
            )

            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=solution.CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

            st.download_button(
                "دانلود CSV",
                data=("\ufeff" + buffer.getvalue()).encode("utf-8"),
                file_name="report.csv",
                mime="text/csv",
            )


with tab_corrections:
    st.write("دستهٔ درست تیکت را انتخاب کنید تا اصلاح برای یادگیری ذخیره شود.")
    correction_text = st.text_area("متن تیکت اصلاح‌شده")
    corrected_category = st.selectbox(
        "دستهٔ صحیح",
        options=list(solution.CATEGORIES),
        format_func=lambda category: f"{category} ({solution.CATEGORIES[category]})",
    )

    if st.button("ثبت اصلاح اپراتور"):
        if not correction_text.strip():
            st.warning("متن تیکت را وارد کنید.")
        else:
            solution.save_operator_correction(correction_text, corrected_category)
            st.success("اصلاح در corrections.jsonl ذخیره شد.")

    st.divider()
    if st.button("یادگیری کلیدواژه‌ها از اصلاحات"):
        learned = solution.learn_keywords(min_frequency=int(min_frequency))
        count = sum(len(phrases) for phrases in learned.values())
        st.success(f"فایل learned_keywords.json به‌روزرسانی شد؛ {count} کلیدواژه موجود است.")

    st.caption(
        "یادگیری baseline بر پایه عبارت‌ های یک، دو و سه‌ واژه‌ای پرتکرار در نمونه‌ های اصلاح‌ شده است. "
        "برای جلوگیری از یادگیری نویز، هر عبارت باید حداقل در چند نمونه تکرار شود."
    )
