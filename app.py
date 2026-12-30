
import streamlit as st
import re
import math
import html
from collections import Counter
from groq import Groq
from rouge_score import rouge_scorer
from pypdf import PdfReader
from docx import Document
from io import BytesIO

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="NEWSIFY AI",
    page_icon="📰",
    layout="wide"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>
.stApp, header[data-testid="stHeader"] { background:#ffffff !important; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stMarkdownContainer"] p, .stApp small { color:#1b1b2f !important; }
.stApp [data-testid="stCaptionContainer"] p { color:#4a4a63 !important; }
.main-title { text-align:center; font-size:48px; font-weight:900; color:#3d1a8f; }
.subtitle { text-align:center; color:#4a4a63; font-size:18px; margin-bottom:30px; }
.section-title { color:#3d1a8f !important; font-size:27px; font-weight:bold; margin-top:10px; }

.stTextArea textarea { background:#ffffff !important; color:#1b1b2f !important;
  -webkit-text-fill-color:#1b1b2f !important; border:1px solid #8b86a8 !important;
  font-size:16px !important; caret-color:#1b1b2f !important; }
.stTextArea textarea::placeholder { color:#5f5f78 !important; -webkit-text-fill-color:#5f5f78 !important; opacity:1 !important; }
[data-testid="stFileUploaderDropzone"] { background:#f5f3fc !important; }
[data-testid="stFileUploader"] * { color:#1b1b2f !important; }
[data-testid="stFileUploader"] button { background:#ffffff !important; border:1px solid #8b86a8 !important; }
.stSelectbox div[data-baseweb="select"] > div { background:#ffffff !important; border:1px solid #8b86a8 !important; }
.stSelectbox div[data-baseweb="select"] * { color:#1b1b2f !important; fill:#1b1b2f !important; }
div[data-baseweb="popover"] *, div[data-baseweb="menu"], div[role="listbox"] {
  background-color:#ffffff !important; color:#1b1b2f !important; }
div[role="option"]:hover, li[role="option"]:hover { background-color:#ece8fb !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] span {
  background:#f5f3fc !important; color:#1b1b2f !important; white-space:pre-wrap !important; }
[data-testid="stCode"] button { background:#ffffff !important; color:#1b1b2f !important; }

.stButton button, div[data-testid="stDownloadButton"] button {
  background:#4b23b5 !important; border:2px solid #4b23b5 !important; border-radius:10px !important;
  font-weight:800 !important; padding:12px 24px !important; width:100% !important; }
.stButton button:hover, div[data-testid="stDownloadButton"] button:hover { background:#321680 !important; }
.stApp .stButton button *, .stApp div[data-testid="stDownloadButton"] button * { color:#ffffff !important; }

.summary-box { background:#f5f3fc; padding:25px; border-radius:14px; border:1px solid #b9aee6;
  color:#1b1b2f; font-size:18px; line-height:1.8; overflow-wrap:anywhere; }
.metric-card, .rouge-card { padding:22px 10px; border-radius:14px; text-align:center; }
.metric-number, .rouge-score { font-size:35px; font-weight:900; margin-top:8px; }
.metric-label, .rouge-name { font-size:16px; font-weight:bold; }
.custom-box { padding:16px; border-radius:12px; margin:10px 0; font-weight:500; line-height:1.7; overflow-wrap:anywhere; }
.info-box { background:#eef7fb; border:1px solid #8cc5da; }
.success-box { background:#e7f7ee; border:1px solid #86cba6; }
.warning-box { background:#fff6d9; border:1px solid #dfbd55; }
.error-box { background:#ffe8e8; border:1px solid #e79a9a; }
.rouge-caption { background:#f5f3fc; padding:16px; border-radius:12px; font-size:14px; }
.footer { text-align:center; color:#4a4a63; padding:25px; font-size:15px; }
</style>
""", unsafe_allow_html=True)


# ================= MESSAGE FUNCTION =================

def show_message(message, message_type="info"):

    safe_message = html.escape(str(message))

    st.markdown(
        f"""
        <div class="custom-box {message_type}-box">
            {safe_message}
        </div>
        """,
        unsafe_allow_html=True
    )


# ================= HEADER =================

st.markdown(
    '<div class="main-title">📰 NEWSIFY AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    '✨ AI Powered News Summarization Tool ✨'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ================= NLP FUNCTIONS =================

def preprocess_text(text):

    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)

    words = text.split()

    stop_words = {
        "the", "is", "are", "was", "were",
        "a", "an", "and", "or", "in", "on",
        "at", "to", "of", "for", "with",
        "that", "this", "it", "as", "by",
        "be", "from", "has", "have", "had"
    }

    cleaned_words = [
        word for word in words
        if word not in stop_words
    ]

    return cleaned_words


def extract_features(text):
    """Top 10 words by TF-IDF, treating each sentence as one document."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    documents = [words for words in map(preprocess_text, sentences) if words]
    if not documents:
        return []

    document_frequency = Counter(word for doc in documents for word in set(doc))
    scores = Counter()
    for doc in documents:
        for word, count in Counter(doc).items():
            tf = count / len(doc)
            idf = math.log((1 + len(documents)) / (1 + document_frequency[word])) + 1
            scores[word] += tf * idf

    return scores.most_common(10)


def count_words(text):

    return len(text.split())


def extract_key_points(text, max_points=5):
    """Select important original sentences using word-frequency scoring."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [sentence.strip() for sentence in sentences if len(sentence.split()) >= 5]

    if not sentences:
        return []

    cleaned_words = preprocess_text(text)
    frequencies = Counter(cleaned_words)
    if not frequencies:
        return sentences[:max_points]

    max_frequency = max(frequencies.values())
    normalized_frequencies = {
        word: frequency / max_frequency
        for word, frequency in frequencies.items()
    }

    scored_sentences = []
    for index, sentence in enumerate(sentences):
        sentence_words = preprocess_text(sentence)
        if sentence_words:
            score = sum(normalized_frequencies.get(word, 0) for word in sentence_words)
            score /= len(sentence_words)
        else:
            score = 0
        scored_sentences.append((score, index, sentence))

    selected = sorted(scored_sentences, key=lambda item: item[0], reverse=True)[:max_points]
    selected.sort(key=lambda item: item[1])
    return [sentence for _, _, sentence in selected]


# ================= NEWS INPUT =================

st.markdown(
    '<div class="section-title">📄 Enter Your News Article</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "📂 Upload News Article (PDF, Word, or TXT)",
    type=["pdf", "docx", "txt"],
    key="news_file"
)

if uploaded_file is not None:
    if st.session_state.get("loaded_file_name") != uploaded_file.name:
        try:
            file_extension = uploaded_file.name.rsplit(".", 1)[-1].lower()

            if file_extension == "pdf":
                pdf_reader = PdfReader(BytesIO(uploaded_file.getvalue()))
                extracted_text = "\n".join(
                    page.extract_text() or "" for page in pdf_reader.pages
                )

            elif file_extension == "docx":
                document = Document(BytesIO(uploaded_file.getvalue()))
                extracted_text = "\n".join(
                    paragraph.text for paragraph in document.paragraphs
                )

            else:
                extracted_text = uploaded_file.getvalue().decode("utf-8")

            if extracted_text.strip():
                st.session_state["news_article"] = extracted_text
                st.session_state["loaded_file_name"] = uploaded_file.name
                show_message("File uploaded and text extracted successfully!", "success")
            else:
                show_message(
                    "No readable text found in this file. Please try another file.",
                    "warning"
                )

        except Exception as e:
            show_message("Unable to read the uploaded file: " + str(e), "error")

article = st.text_area(
    "News Article",
    placeholder="Paste your news article here or upload a file above...",
    height=220,
    key="news_article"
)

summary_length = st.selectbox(
    "🎯 Choose Summary Length",
    ["Short", "Medium", "Detailed"]
)


# ================= GENERATE AI SUMMARY =================

if st.button("✨ GENERATE AI SUMMARY"):

    if not article.strip():

        show_message(
            "Please enter a news article first.",
            "warning"
        )

    else:

        try:

            api_key = st.secrets["GROQ_API_KEY"].strip()

            client = Groq(api_key=api_key)

            length_instruction = {
                "Short": (
                    "Write a very short summary "
                    "in 2 to 3 sentences."
                ),
                "Medium": (
                    "Write a clear summary "
                    "in 4 to 5 sentences."
                ),
                "Detailed": (
                    "Write a detailed summary "
                    "covering all important points."
                )
            }

            with st.spinner(
                "🤖 AI is generating your summary..."
            ):

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a professional news "
                                "summarization assistant. "
                                "Summarize the given news accurately. "
                                "Do not add information that is "
                                "not in the article."
                            )
                        },
                        {
                            "role": "user",
                            "content": (
                                length_instruction[summary_length]
                                + "\n\nNews Article:\n"
                                + article
                            )
                        }
                    ],
                    temperature=0.3,
                    max_tokens=2000
                )

                summary = response.choices[0].message.content

                st.session_state["newsify_summary"] = summary
                st.session_state["newsify_article"] = article

                st.session_state["reference_summary"] = ""

            show_message(
                "🎉 AI Summary Generated Successfully!",
                "success"
            )

        except Exception as e:

            show_message(
                "Something went wrong: " + str(e),
                "error"
            )


# ================= DISPLAY SUMMARY =================

if st.session_state.get("newsify_summary"):

    summary = st.session_state["newsify_summary"]

    saved_article = st.session_state["newsify_article"]

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '🌟 Your AI News Summary'
        '</div>',
        unsafe_allow_html=True
    )

    safe_summary = html.escape(summary).replace("\n", "<br>")

    st.markdown(
        f'<div class="summary-box">{safe_summary}</div>',
        unsafe_allow_html=True
    )


    # ================= WORD STATISTICS =================

    original_words = count_words(saved_article)

    summary_words = count_words(summary)

    reduction = 0

    if original_words > 0:

        reduction = (
            (original_words - summary_words)
            / original_words
        ) * 100

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">'
        '📊 Summary Statistics'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            f"""
            <div class="metric-card"
                 style="background:#B8F3E4;color:#123C42;">
                <div class="metric-label">Original Words</div>
                <div class="metric-number">{original_words}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            f"""
            <div class="metric-card"
                 style="background:#FFE49A;color:#493300;">
                <div class="metric-label">Summary Words</div>
                <div class="metric-number">{summary_words}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            f"""
            <div class="metric-card"
                 style="background:#FFC5E5;color:#57103C;">
                <div class="metric-label">Reduction</div>
                <div class="metric-number">{reduction:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # ================= NLP PREPROCESSING =================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '🧹 NLP Text Preprocessing'
        '</div>',
        unsafe_allow_html=True
    )

    processed_words = preprocess_text(saved_article)

    st.write(
        "Text preprocessing includes lowercasing, "
        "removing special characters and stop words."
    )

    show_message(
        f"NLP Processing Results | "
        f"Original Tokens: {len(saved_article.split())} | "
        f"Processed Tokens: {len(processed_words)}",
        "info"
    )


    # ================= FEATURE EXTRACTION =================

    st.markdown(
        '<div class="section-title">'
        '🔍 Feature Extraction'
        '</div>',
        unsafe_allow_html=True
    )

    features = extract_features(saved_article)

    if features:

        feature_text = ", ".join(
            [
                f"{word} ({score:.2f})"
                for word, score in features
            ]
        )

        st.write("Important words based on TF-IDF score:")

        show_message(
            feature_text,
            "success"
        )

    else:

        show_message(
            "No features available.",
            "warning"
        )


    # ================= NEW FEATURE 4: KEY POINTS EXTRACTION =================

    st.markdown("---")
    st.markdown(
        '<div class="section-title">📌 Key Points Extraction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "The application identifies important sentences from the original article "
        "using word-frequency scoring. The points are shown in their original wording."
    )

    key_points = extract_key_points(saved_article, max_points=5)

    if key_points:
        for point in key_points:
            st.markdown(
                f'<div class="custom-box info-box">• {html.escape(point)}</div>',
                unsafe_allow_html=True
            )
    else:
        show_message(
            "Not enough readable sentences were found to extract key points.",
            "warning"
        )


    # ================= ROUGE EVALUATION =================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '📈 ROUGE Evaluation'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a human-written reference summary "
        "or upload a reference summary file "
        "to compare it with the AI summary."
    )

    reference_file = st.file_uploader(
        "📂 Upload Reference Summary (PDF, Word, or TXT)",
        type=["pdf", "docx", "txt"],
        key="reference_file"
    )

    if reference_file is not None:
        if (st.session_state.get("loaded_reference_file_name") != reference_file.name
                or not st.session_state.get("reference_summary", "").strip()):
            try:
                reference_extension = reference_file.name.rsplit(".", 1)[-1].lower()

                if reference_extension == "pdf":
                    reference_pdf = PdfReader(BytesIO(reference_file.getvalue()))
                    extracted_reference = "\n".join(
                        page.extract_text() or "" for page in reference_pdf.pages
                    )

                elif reference_extension == "docx":
                    reference_document = Document(BytesIO(reference_file.getvalue()))
                    extracted_reference = "\n".join(
                        paragraph.text for paragraph in reference_document.paragraphs
                    )

                else:
                    extracted_reference = reference_file.getvalue().decode("utf-8")

                if extracted_reference.strip():
                    st.session_state["reference_summary"] = extracted_reference
                    st.session_state["loaded_reference_file_name"] = reference_file.name
                    show_message(
                        "Reference summary file uploaded and text extracted successfully!",
                        "success"
                    )
                else:
                    show_message(
                        "No readable text found in this file. Please try another file.",
                        "warning"
                    )

            except Exception as e:
                show_message(
                    "Unable to read the reference summary file: " + str(e),
                    "error"
                )

    reference_summary = st.text_area(
        "Enter Reference Summary",
        placeholder="Type your reference summary here or upload a file above...",
        height=120,
        key="reference_summary"
    )

    if reference_summary.strip():

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True
        )

        scores = scorer.score(
            reference_summary,
            summary
        )

        r1 = scores["rouge1"].fmeasure

        r2 = scores["rouge2"].fmeasure

        rl = scores["rougeL"].fmeasure

        st.markdown(
            '<div class="section-title">'
            '🎯 ROUGE Scores'
            '</div>',
            unsafe_allow_html=True
        )

        rc1, rc2, rc3 = st.columns(3)

        with rc1:

            st.markdown(
                f"""
                <div class="rouge-card"
                     style="background:#B8F3E4;color:#123C42;">
                    <div class="rouge-name">ROUGE-1</div>
                    <div class="rouge-score">{r1:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with rc2:

            st.markdown(
                f"""
                <div class="rouge-card"
                     style="background:#FFE49A;color:#493300;">
                    <div class="rouge-name">ROUGE-2</div>
                    <div class="rouge-score">{r2:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with rc3:

            st.markdown(
                f"""
                <div class="rouge-card"
                     style="background:#FFC5E5;color:#57103C;">
                    <div class="rouge-name">ROUGE-L</div>
                    <div class="rouge-score">{rl:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            """
            <div class="rouge-caption">
                ROUGE scores measure word and sequence overlap
                with the reference summary. Higher scores indicate
                greater overlap, not necessarily perfect summary quality.
            </div>
            """,
            unsafe_allow_html=True
        )


    # ================= NEW FEATURE 1: SENTIMENT ANALYSIS =================

    st.markdown("---")
    st.markdown(
        '<div class="section-title">😊 Sentiment Analysis</div>',
        unsafe_allow_html=True
    )

    # Lightweight keyword-based sentiment analysis (no extra package required).
    positive_words = {
        "good", "great", "excellent", "success", "successful", "benefit",
        "benefits", "improve", "improved", "improvement", "growth", "positive",
        "win", "won", "hope", "strong", "progress", "opportunity", "opportunities",
        "support", "effective", "record", "best", "peace", "recovery"
    }
    negative_words = {
        "bad", "poor", "fail", "failed", "failure", "decline", "crisis",
        "negative", "loss", "losses", "risk", "risks", "problem",
        "problems", "attack", "violence", "war", "dead", "death", "disaster",
        "damage", "worsen", "worse", "concern", "concerns", "threat"
    }

    sentiment_tokens = re.findall(r"[a-z]+", saved_article.lower())
    positive_count = sum(1 for word in sentiment_tokens if word in positive_words)
    negative_count = sum(1 for word in sentiment_tokens if word in negative_words)

    if positive_count > negative_count:
        sentiment_label = "Positive"
        sentiment_color = "#B8F3E4"
        sentiment_text_color = "#123C42"
    elif negative_count > positive_count:
        sentiment_label = "Negative"
        sentiment_color = "#FFD6D6"
        sentiment_text_color = "#6B1720"
    else:
        sentiment_label = "Neutral"
        sentiment_color = "#B9F4F2"
        sentiment_text_color = "#103B45"

    sentiment_total = positive_count + negative_count
    if sentiment_total:
        sentiment_score = (positive_count - negative_count) / sentiment_total
    else:
        sentiment_score = 0

    st.markdown(
        f"""
        <div class="metric-card"
             style="background:{sentiment_color};color:{sentiment_text_color};">
            <div class="metric-label">Overall Sentiment</div>
            <div class="metric-number">{sentiment_label}</div>
            <div>Positive words: {positive_count} | Negative words: {negative_count}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption(
        "Note: This is a simple keyword-based estimate, not a human-level understanding of sentiment."
    )


    # ================= NEW FEATURE 2: NEWS CATEGORY DETECTION =================

    st.markdown("---")
    st.markdown(
        '<div class="section-title">🗂️ News Category Detection</div>',
        unsafe_allow_html=True
    )

    category_keywords = {
        "Technology": {
            "technology", "tech", "artificial", "intelligence", "ai", "software",
            "digital", "computer", "internet", "cyber", "robot", "startup", "data"
        },
        "Sports": {
            "sports", "sport", "cricket", "football", "soccer", "tennis", "match",
            "player", "team", "tournament", "score", "championship", "olympic"
        },
        "Business": {
            "business", "company", "market", "finance", "financial", "economy",
            "economic", "investment", "investor", "stock", "bank", "trade", "profit"
        },
        "Politics": {
            "politics", "political", "government", "minister", "election", "vote",
            "policy", "parliament", "president", "party", "official", "law"
        },
        "Health": {
            "health", "hospital", "doctor", "medical", "medicine", "disease",
            "patient", "treatment", "virus", "vaccine", "wellness"
        },
        "Education": {
            "education", "school", "college", "university", "student", "students",
            "teacher", "learning", "course", "exam", "academic", "classroom"
        },
        "Entertainment": {
            "movie", "film", "actor", "actress", "music", "cinema", "celebrity",
            "entertainment", "series", "show", "concert", "director"
        }
    }

    article_tokens = set(re.findall(r"[a-z]+", saved_article.lower()))
    category_scores = {
        category: len(article_tokens.intersection(keywords))
        for category, keywords in category_keywords.items()
    }
    best_category = max(category_scores, key=category_scores.get)

    if category_scores[best_category] == 0:
        best_category = "General News"

    st.markdown(
        f"""
        <div class="custom-box info-box">
            <strong>Detected News Category:</strong> {html.escape(best_category)}
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption(
        "Category is estimated from matching keywords in the article; review it if the article covers multiple topics."
    )


    # ================= NEW FEATURE 3: TEXT-TO-SPEECH =================

    st.markdown("---")
    st.markdown(
        '<div class="section-title">🔊 Listen to Your AI Summary</div>',
        unsafe_allow_html=True
    )

    import json

    speech_text = json.dumps(summary)
    speech_component = f"""
    <div style="background:#B9F4F2;padding:16px;border-radius:12px;border:2px solid #42D6D0;">
        <button id="newsify-speak"
            style="background:linear-gradient(90deg,#ff36b7,#854cff);color:white;
                   border:0;border-radius:10px;padding:12px 18px;font-weight:bold;
                   cursor:pointer;width:100%;font-size:16px;">
            ▶️ Listen to Summary
        </button>
        <button id="newsify-stop"
            style="background:#32105e;color:white;border:0;border-radius:10px;
                   padding:10px 18px;font-weight:bold;cursor:pointer;width:100%;
                   margin-top:8px;font-size:15px;">
            ⏹ Stop Audio
        </button>
        <p id="newsify-speech-status"
           style="color:#103B45;font-size:13px;margin:10px 0 0 0;">
           Uses your browser's text-to-speech voice.
        </p>
    </div>
    <script>
      const newsifyText = {speech_text};
      const speakButton = document.getElementById("newsify-speak");
      const stopButton = document.getElementById("newsify-stop");
      const statusText = document.getElementById("newsify-speech-status");

      speakButton.addEventListener("click", () => {{
        if (!("speechSynthesis" in window)) {{
          statusText.textContent = "Text-to-speech is not supported by this browser.";
          return;
        }}
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(newsifyText);
        utterance.rate = 1;
        utterance.onstart = () => statusText.textContent = "Playing summary...";
        utterance.onend = () => statusText.textContent = "Finished playing.";
        utterance.onerror = () => statusText.textContent = "Unable to play audio.";
        window.speechSynthesis.speak(utterance);
      }});

      stopButton.addEventListener("click", () => {{
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
        statusText.textContent = "Audio stopped.";
      }});
    </script>
    """
    st.components.v1.html(speech_component, height=150, scrolling=False)


    # ================= DOWNLOAD SUMMARY =================

      # ================= COPY SUMMARY =================
    # ================= DOWNLOAD SUMMARY =================
    st.markdown("---")
    st.markdown("### 📋 Copy Your Summary")
    st.code(summary, language=None)
    st.markdown(
        '<div class="section-title">'
        '📥 Download Your Summary'
        '</div>',
        unsafe_allow_html=True
    )
    st.download_button(
        label="⬇️ DOWNLOAD SUMMARY",
        data=summary,
        file_name="NEWSIFY_AI_Summary.txt",
        mime="text/plain",
        use_container_width=True
    )
# ================= LIMITATIONS =================

st.markdown("---")
st.markdown(
    '<div class="section-title">⚠️ Limitations of Current Summarization Techniques</div>',
    unsafe_allow_html=True
)
st.markdown("""
- **Extractive:** copied sentences may not connect well, and words like "he" or "it" can lose their meaning.
- **Abstractive (AI model):** it reads naturally, but can state things that are not in the article or get names and numbers wrong.
- **Long articles:** models have an input limit, and important details can be missed.
- **ROUGE:** it only measures word overlap, so a good summary in different words can score low.
- **This app:** key points, sentiment and category work mainly on English text and rely on simple word matching.
""")

# ================= FOOTER =================

st.markdown("---")

st.markdown(
    '<div class="footer">'
    '💜 NEWSIFY AI | AI Powered News Summarization Project'
    '</div>',
    unsafe_allow_html=True
)
