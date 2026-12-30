import os
from html import escape
from hashlib import sha256

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()
st.set_page_config(page_title="Folio • PDF Search", page_icon="📚", layout="wide")
st.markdown("""
<style>
header[data-testid=stHeader]{display:none}
.block-container{max-width:1140px;padding:30px 30px 55px}
.brand{display:flex;align-items:center;gap:12px;font-size:25px;font-weight:800;letter-spacing:-1px}
.brand b{background:#6846e2;color:white;border-radius:12px;padding:0 10px}
.brand small{margin-left:auto;color:#665e88;font:600 13px sans-serif;letter-spacing:0}
.hero{background:linear-gradient(112deg,#33238a,#7041dc 62%,#af68ee);border-radius:24px;padding:32px 38px;color:white;position:relative;overflow:hidden}
.hero strong{display:block;font-size:clamp(30px,4vw,49px);letter-spacing:-2px;line-height:1.2;margin:10px 0}
.hero span,.tag{font:bold 12px sans-serif;letter-spacing:1.6px;color:#a0ffe1}
.hero svg{position:absolute;right:3%;top:0;height:100%}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stContainer]{border-radius:18px}
div[class*="st-key-panel"]{background:white;padding:22px;border-radius:20px;border:1px solid #e6e4f3}
button[kind=primary],button[kind=primaryFormSubmit]{border-radius:12px}
.tag{color:#7042d4}
.tile{padding:16px;border-radius:14px;line-height:1.55;margin-bottom:10px;font-size:15px;color:#282646}
.tile b{display:block;margin-bottom:5px}
@media(max-width:900px){.hero svg{display:none}.hero{padding:24px}.block-container{padding:18px}}
</style>
<div class="brand"><b>✦</b> Folio <small>PDF SEARCH &nbsp; / &nbsp; BY KRISHA</small></div>
<br>
<div class="hero"><span>✦ &nbsp; DOCUMENT EXPLORER</span>
<strong>Find the right passage.</strong>Search your PDF and see exactly where each match appears.
<svg viewBox="0 0 320 200" fill="none" aria-hidden="true">
<circle cx="154" cy="100" r="94" stroke="#ffffff55"/><circle cx="154" cy="100" r="119" stroke="#ffffff33"/>
<g transform="rotate(-12 145 100)"><rect x="83" y="36" width="110" height="136" rx="12" fill="#9ff4dc"/>
<rect x="98" y="24" width="110" height="136" rx="12" fill="white"/>
<path d="M117 50h42M117 70h70M117 87h70M117 104h48M117 121h60" stroke="#c9bbff" stroke-width="7" stroke-linecap="round"/>
<path d="M117 87h70" stroke="#ffaf82" stroke-width="9"/></g>
<path d="M220 131l36 36" stroke="#30216f" stroke-width="17" stroke-linecap="round"/>
<circle cx="197" cy="109" r="37" fill="#b7fff5aa" stroke="#352583" stroke-width="10"/>
<path d="M249 23l6 17 17 6-17 6-6 17-6-17-17-6 17-6Z" fill="#ffe685"/>
<circle cx="52" cy="128" r="8" fill="#ffb695"/></svg></div>
""", unsafe_allow_html=True)

SAMPLE = [
    "Artificial intelligence enables machines to perform tasks such as recognizing speech, solving problems and making decisions. A voice assistant uses AI to understand spoken questions.",
    "Machine learning lets computers learn patterns from data instead of following fixed rules. For example, a spam filter learns from emails labeled as spam or safe.",
    "Knowledge representation describes how a system stores facts and relationships to reason about them. A knowledge graph connects concepts through labeled links."
]


def split_pages(pages):
    records = []
    for page, content in enumerate(pages, 1):
        words = (content or "").split()
        for start in range(0, len(words), 200):
            records.append((page, " ".join(words[start:start+250])))
            if start + 250 >= len(words):
                break
    return records


def rank(texts, question, mode, identity):
    if mode == "Local keywords":
        from sklearn.feature_extraction.text import TfidfVectorizer
        model = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b\w+\b")
        matrix = model.fit_transform(texts)
        return (matrix @ model.transform([question]).T).toarray().ravel()

    from google import genai
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY")
        except FileNotFoundError:
            key = None
    if not key:
        st.warning("Set GEMINI_API_KEY in .env or Streamlit Secrets, or select Local keywords.")
        st.stop()
    with genai.Client(api_key=key) as client:
        def vector(value):
            response = client.models.embed_content(model="gemini-embedding-2", contents=value)
            v = np.asarray(response.embeddings[0].values)
            return v / max(np.linalg.norm(v), 1e-12)

        if st.session_state.get("indexed") != identity:
            vectors = np.stack([vector("title: none | text: " + t) for t in texts])
            st.session_state.update(indexed=identity, vectors=vectors)
        return st.session_state.vectors @ vector("task: question answering | query: " + question)


def label(text):
    st.markdown(f'<div class="tag">{text}</div>', unsafe_allow_html=True)


def tile(title, body, i):
    color = ["#e2faf2", "#f0ebff", "#fff0e4"][i % 3]
    st.markdown(f'<div class="tile" style="background:{color}"><b>{escape(title)}</b>{escape(body)}</div>', unsafe_allow_html=True)


left, right = st.columns([1, 2], gap="medium")
with left, st.container(key="panel_source"):
    label("01  /  DOCUMENT")
    source = st.radio("Source", ["AI handbook", "Upload PDF"], horizontal=True, label_visibility="collapsed")
    pages = SAMPLE
    identity = "sample"
    if source == "Upload PDF":
        pdf = st.file_uploader("Choose a text-based PDF", type="pdf")
        if not pdf:
            st.stop()
        identity = sha256(pdf.getbuffer()).hexdigest()
        try:
            pages = [page.extract_text() for page in PdfReader(pdf).pages]
        except Exception:
            st.error("Could not read this PDF. Try an unlocked, text-based file.")
            st.stop()
    records = split_pages(pages)
    if not records:
        st.warning("No text found. Run OCR on scanned pages first.")
        st.stop()
    tile("AI handbook  ·  Sample" if identity == "sample" else pdf.name,
         f"{len(pages)} pages   •   {len(records)} passages", 0)
    mode = st.selectbox("Search method", ["Local keywords", "Gemini embeddings"])
    k = st.slider("Maximum results", 1, 10, 3)
    if mode.startswith("Gemini"):
        st.caption("Search sends the document text and question to Google. API charges may apply.")
    else:
        st.caption("Runs on the app server without an API key.")

with right, st.container(key="panel_results"):
    label("02  /  SEARCH")
    st.subheader("What are you looking for?")
    with st.form("search"):
        a, b = st.columns([4, 1])
        q = a.text_input("Question", placeholder="How does machine learning work?", label_visibility="collapsed").strip()
        submit = b.form_submit_button("Search", type="primary", use_container_width=True)
    context = (identity, mode, q)
    if submit:
        st.session_state.pop("hits", None)
        if not q:
            st.info("Enter a question or a few keywords.")
        else:
            try:
                with st.spinner("Ranking passages…"):
                    scores = rank([t for _, t in records], q, mode, identity)
                st.session_state.hits = (context, scores)
            except Exception:
                st.error("Search failed. Check your Gemini key, quota and model access." if mode.startswith("Gemini") else "Try a document with more searchable words.")
    previous, scores = st.session_state.get("hits", (None, None))
    if previous == context:
        indices = [i for i in np.argsort(-scores)[:k] if scores[i] > 0]
        st.subheader("Top matches")
        if not indices:
            st.info("No positive matches. Try words from the document.")
        for n, i in enumerate(indices):
            page, body = records[i]
            tile(f"#{n+1}   ·   Page {page}   ·   Passage {i+1}   ·   Cosine {scores[i]:.3f}", body, n)
    else:
        st.caption("Preview the first passages in your document")
        for i, (page, body) in enumerate(records[:3]):
            tile(f"Page {page}   ·   Passage {i+1}", body[:105] + ("…" if len(body)>105 else ""), i)
    with st.expander("Explore all passages"):
        for i, (page, body) in enumerate(records):
            st.text(f"Page {page} • Passage {i+1}\n{body}")
