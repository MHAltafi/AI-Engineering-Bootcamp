
import streamlit as st

from StoreQA import (
    StoreAssistant,
    format_context,
    CHAT_MODEL,
    EMBEDDING_MODEL,
    BASE_URL,
    MIN_SCORE,
)


st.set_page_config(
    page_title="دستیار راهنمای فروشگاه",
    page_icon="🛍️",
    layout="centered",
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Vazirmatn', sans-serif !important;
    }

    h1, h2, h3, h4, h5, h6,
    p, li, label,
    .stMarkdown,
    .stCaption,
    .stAlert {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Vazirmatn', sans-serif !important;
    }

    /* Flip the row so Avatar is on the right */
    [data-testid="stChatMessage"] {
        direction: rtl !important;
        flex-direction: row-reverse !important; 
    }

    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        width: 100%;
        margin-right: 1rem;
    }

    [data-testid="stChatMessage"] p, 
    [data-testid="stChatMessage"] div {
        direction: rtl !important;
        text-align: right !important;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] .stMarkdown {
        direction: rtl !important;
        text-align: right !important;
    }

    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    [data-testid="stChatInput"] textarea {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Vazirmatn', sans-serif !important;
    }

    .stButton button,
    .stDownloadButton button,
    .stTabs [data-baseweb="tab"] {
        font-family: 'Vazirmatn', sans-serif !important;
    }

    [data-testid="stExpander"] summary {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Vazirmatn', sans-serif !important;
    }

    code, pre {
        direction: ltr !important;
        text-align: left !important;
        font-family: monospace !important;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("دستیار راهنمای فروشگاه")
st.caption(
    "پاسخ‌ها از اسناد فروشگاه استخراج می‌شوند و منبع دارند. "
    "هر سؤال را مستقل و کامل بنویسید."
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource(show_spinner=False)
def load_assistant(
    chat_model: str,
    embedding_model: str,
    base_url: str,
    min_score: float,
) -> StoreAssistant:
    return StoreAssistant(
        chat_model=chat_model,
        embedding_model=embedding_model,
        base_url=base_url,
        min_score=min_score,
    )


with st.sidebar:
    st.subheader("تنظیمات")

    chat_model = st.text_input(
        "مدل پاسخ",
        value=CHAT_MODEL,
    )

    embedding_model = st.text_input(
        "مدل embedding",
        value=EMBEDDING_MODEL,
    )

    base_url = st.text_input(
        "نشانی Ollama",
        value=BASE_URL,
    )

    min_score = st.slider(
        "حداقل امتیاز ارتباط",
        min_value=0.0,
        max_value=1.0,
        value=MIN_SCORE,
        step=0.01,
    )

    show_context = st.checkbox(
        "نمایش context",
        value=False,
    )

    if st.button("پاک‌کردن تاریخچه"):
        st.session_state.messages = []
        st.rerun()


if not chat_model.strip() or not embedding_model.strip() or not base_url.strip():
    st.warning("نام مدل‌ها و نشانی Ollama را وارد کنید.")
    st.stop()


try:
    with st.spinner("آماده‌سازی index..."):
        assistant = load_assistant(
            chat_model=chat_model.strip(),
            embedding_model=embedding_model.strip(),
            base_url=base_url.strip(),
            min_score=min_score,
        )

except Exception as exc:
    st.error(
        f"راه‌اندازی انجام نشد: {type(exc).__name__}: {exc}"
    )
    st.stop()


with st.sidebar:
    st.caption(f"Collection: {assistant.collection_name}")
    st.caption(f"تعداد قطعه‌ها: {assistant.record_count}")


def render_message(message):
    with st.chat_message(message["role"]):

        # Display answer as plain text
        st.text(message["content"])

        if show_context and message.get("context"):
            with st.expander("قطعه‌های بازیابی‌شده"):
                st.text(
                    f"وضعیت: {message.get('reason', '')}"
                )
                st.text(message["context"])


# Display previous messages
for message in st.session_state.messages:
    render_message(message)


question = st.chat_input(
    "مثلاً: برای مرجوعی کالا چند روز فرصت دارم؟"
)


if question and question.strip():

    question = question.strip()

    user_message = {
        "role": "user",
        "content": question,
    }

    st.session_state.messages.append(user_message)
    render_message(user_message)

    try:
        with st.spinner("بررسی راهنماهای فروشگاه..."):

            result = assistant.ask(question)

        assistant_message = {
            "role": "assistant",
            "content": result.answer,
            "context": format_context(
                result,
                min_score=assistant.min_score,
            ),
            "reason": result.reason,
        }

    except Exception as exc:

        assistant_message = {
            "role": "assistant",
            "content": (
                "در ارتباط با سرویس یا پردازش درخواست خطایی رخ داد.\n"
                f"{type(exc).__name__}: {exc}"
            ),
        }

    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)
