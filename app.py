import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from preprocessing import preprocess

st.set_page_config(
    page_title="Arabic Dialect Converter",
    page_icon="✦",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Amiri:ital,wght@0,400;0,700;1,400&family=IBM+Plex+Sans+Arabic:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    direction: rtl;
    text-align: right;
    font-family: 'IBM Plex Sans Arabic', 'Tahoma', sans-serif;
}

.stApp { background: #f0faf6; }

#MainMenu, footer, header { visibility: hidden; }

.hero {
    background: #1D9E75;
    border-radius: 24px;
    padding: 3rem 2rem 2.5rem;
    text-align: center;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; left: -60px;
    width: 220px; height: 220px;
    background: #0F6E56;
    border-radius: 50%;
    opacity: 0.35;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -80px; right: -40px;
    width: 260px; height: 260px;
    background: #5DCAA5;
    border-radius: 50%;
    opacity: 0.25;
}
.hero-tag {
    display: inline-block;
    background: #5DCAA5;
    color: #085041;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 0.3rem 1rem;
    border-radius: 20px;
    margin-bottom: 1.2rem;
    position: relative;
    z-index: 1;
}
.hero-title {
    font-family: 'Amiri', serif;
    font-size: 2.8rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.2;
    margin: 0 0 0.6rem;
    position: relative;
    z-index: 1;
}
.hero-subtitle {
    font-family: 'Amiri', serif;
    font-size: 1.25rem;
    color: #9FE1CB;
    font-style: italic;
    margin: 0;
    position: relative;
    z-index: 1;
}

.section-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #0F6E56;
    margin-bottom: 0.5rem;
}

.stTextArea textarea {
    background: #ffffff !important;
    border: 2px solid #9FE1CB !important;
    border-radius: 14px !important;
    color: #0a2e24 !important;
    font-family: 'IBM Plex Sans Arabic', 'Tahoma', sans-serif !important;
    font-size: 1.05rem !important;
    line-height: 1.7 !important;
    padding: 1rem 1.2rem !important;
    direction: rtl !important;
    transition: border-color 0.2s !important;
}
.stTextArea textarea:focus {
    border-color: #1D9E75 !important;
    box-shadow: 0 0 0 4px rgba(29,158,117,0.12) !important;
}
.stTextArea textarea::placeholder { color: #9FE1CB !important; }

.stButton > button {
    width: 100%;
    background: #D85A30 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.9rem 2rem !important;
    font-family: 'IBM Plex Sans Arabic', 'Tahoma', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    transition: background 0.2s, transform 0.15s !important;
    margin-top: 0.8rem !important;
}
.stButton > button:hover {
    background: #993C1D !important;
    transform: translateY(-2px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

.stats-bar {
    display: flex;
    gap: 12px;
    margin-bottom: 1.5rem;
}
.stat-chip {
    background: #ffffff;
    border: 2px solid #E1F5EE;
    border-radius: 10px;
    padding: 0.5rem 1rem;
    font-size: 0.82rem;
    color: #0F6E56;
    font-weight: 500;
    flex: 1;
    text-align: center;
}
.stat-chip span {
    display: block;
    font-size: 1.2rem;
    font-weight: 700;
    color: #1D9E75;
}

.divider {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 1.5rem 0 1rem;
    color: #5DCAA5;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.divider::before, .divider::after {
    content: '';
    flex: 1;
    height: 2px;
    background: #9FE1CB;
    border-radius: 2px;
}

.result-card {
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 1.2rem;
}
.result-card-dialect {
    background: #ffffff;
    border: 2px solid #E1F5EE;
}
.result-card-msa {
    background: #E1F5EE;
    border: 2px solid #9FE1CB;
}
.result-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1.4rem;
}
.result-header-dialect {
    background: #f5faf8;
    border-bottom: 1px solid #E1F5EE;
}
.result-header-msa {
    background: #9FE1CB;
    border-bottom: 1px solid #5DCAA5;
}
.badge {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.25rem 0.8rem;
    border-radius: 20px;
}
.badge-dialect { background: #E1F5EE; color: #0F6E56; }
.badge-msa { background: #085041; color: #9FE1CB; }
.result-body {
    padding: 1.3rem 1.4rem;
    font-family: 'Amiri', serif;
    font-size: 1.25rem;
    line-height: 1.85;
    direction: rtl;
    text-align: right;
}
.result-body-dialect { color: #444441; }
.result-body-msa { color: #085041; font-weight: 700; }

.copy-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #D85A30;
    margin: 1rem 0 0.4rem;
}

.stCodeBlock > div {
    background: #FFF8F5 !important;
    border: 2px solid #F5C4B3 !important;
    border-radius: 12px !important;
}
.stCodeBlock code { color: #712B13 !important; font-size: 0.95rem !important; }

.stSpinner > div { border-top-color: #1D9E75 !important; }

.stAlert {
    background: #FAEEDA !important;
    border: 1px solid #FAC775 !important;
    border-radius: 10px !important;
    color: #633806 !important;
}

h3 { display: none !important; }

.app-footer {
    text-align: center;
    padding: 2rem 1rem;
    color: #5DCAA5;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model_name = "Murhaf/AraT5-MSAizer"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()


def convert_to_msa(text: str) -> str:
    clean_text = preprocess(text)
    inputs = tokenizer(clean_text, return_tensors="pt", truncation=True, max_length=64)
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        num_beams=5,
        repetition_penalty=4.0,
        no_repeat_ngram_size=5,
        early_stopping=True,
        do_sample=False
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


st.markdown("""
<div class="hero">
    <div class="hero-tag">✦  أداة تحويل اللهجات  ✦</div>
    <div class="hero-title">Arabic Dialect Converter</div>
    <div class="hero-subtitle">من اللهجة إلى اللغة العربية الفصحى</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-label">✦  أدخل النص باللهجة</div>', unsafe_allow_html=True)

text_input = st.text_area(
    label="input",
    label_visibility="collapsed",
    height=155,
    placeholder="اكتب أو الصق النص هنا ..."
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    convert_btn = st.button("تحويل إلى الفصحى ←")

if convert_btn:
    if not text_input.strip():
        st.warning("الرجاء إدخال نص قبل التحويل.")
    else:
        with st.spinner("جاري التحليل والتحويل ..."):
            msa_text = convert_to_msa(text_input)

        word_in = len(text_input.split())
        word_out = len(msa_text.split())
        char_out = len(msa_text)

        st.markdown(f"""
        <div class="stats-bar">
            <div class="stat-chip"><span>{word_in}</span>كلمة في الإدخال</div>
            <div class="stat-chip"><span>{word_out}</span>كلمة في الناتج</div>
            <div class="stat-chip"><span>{char_out}</span>حرف</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="divider">النتيجة</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="result-card result-card-dialect">
            <div class="result-header result-header-dialect">
                <span class="badge badge-dialect">النص الأصلي — لهجة</span>
                <span style="color:#9FE1CB; font-size:1.1rem;">◈</span>
            </div>
            <div class="result-body result-body-dialect">{text_input}</div>
        </div>

        <div class="result-card result-card-msa">
            <div class="result-header result-header-msa">
                <span class="badge badge-msa">النص المحوَّل — فصحى</span>
                <span style="color:#085041; font-size:1.1rem;">✦</span>
            </div>
            <div class="result-body result-body-msa">{msa_text}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="copy-label">✦  انسخ النص</div>', unsafe_allow_html=True)
        st.code(msa_text, language=None)

st.markdown('<div class="app-footer">✦  Arabic Dialect → MSA  ·  Powered by AraT5  ✦</div>', unsafe_allow_html=True)