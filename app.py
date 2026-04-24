import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd

st.set_page_config(page_title="Mental Health Sentiment Analyzer", page_icon="🧠", layout="centered")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #f5f0eb;
    }

    .main { background-color: #f5f0eb; }

    h1 {
        font-family: 'DM Sans', sans-serif;
        font-weight: 800;
        color: #1a1a2e;
        font-size: 2rem;
    }

    .stTextArea textarea {
        background-color: #fff;
        border: 1.5px solid #d4c5b0;
        border-radius: 10px;
        font-family: 'DM Mono', monospace;
        font-size: 13px;
        color: #333;
    }

    .stButton > button {
        background-color: #1a1a2e;
        color: #f5f0eb;
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        width: 100%;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        background-color: #2d2d4e;
        transform: translateY(-1px);
    }

    .result-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin-top: 1rem;
    }

    .tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-family: 'DM Mono', monospace;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }

    .footer {
        color: #aaa;
        font-size: 11px;
        font-family: 'DM Mono', monospace;
        text-align: center;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def train_model():
    data = {
        "text": [
            # Depression
            "I feel empty inside, nothing brings me joy anymore",
            "I can't get out of bed, everything feels pointless",
            "I've been crying for no reason, I just feel so hopeless",
            "I don't see the point in anything, I feel completely numb",
            "Life feels meaningless, I'm exhausted all the time",
            "I feel like a burden to everyone around me",
            "I haven't eaten properly in days, I just don't care anymore",
            "Everything feels grey and dull, I can't remember the last time I was happy",

            # Anxiety
            "I can't stop worrying about everything, my heart is racing",
            "I feel like something bad is about to happen, I'm so on edge",
            "I can't sleep, my mind won't stop racing with worst case scenarios",
            "I had a panic attack today, I felt like I couldn't breathe",
            "I'm terrified of messing up, I overthink every little thing",
            "Social situations make me want to run away, I feel so anxious",
            "I keep checking my phone compulsively, I feel restless and uneasy",
            "My stomach is in knots, I'm dreading tomorrow so much",

            # Stress
            "I have so much to do and not enough time, I'm completely overwhelmed",
            "Work is killing me, I have three deadlines and no sleep",
            "I'm burning out, too many responsibilities and not enough rest",
            "My to-do list never ends, I feel like I'm drowning in tasks",
            "I snapped at everyone today, the pressure is just too much",
            "I haven't had a day off in weeks, I'm running on fumes",
            "Everything is piling up and I don't know where to start",
            "I'm stretched too thin, I can't keep up with everything",

            # Normal
            "Had a great day today, feeling good about things",
            "Just finished a nice walk, feeling refreshed",
            "Looking forward to the weekend, things are going well",
            "Caught up with an old friend today, it was really nice",
            "Feeling productive today, got a lot done",
            "Had a decent day, nothing special but feeling okay",
            "Just finished a good book, feeling content",
            "Feeling grateful for the small things today",
        ],
        "label": (
            ["depression"] * 8 +
            ["anxiety"] * 8 +
            ["stress"] * 8 +
            ["normal"] * 8
        )
    }

    df = pd.DataFrame(data)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["text"])
    y = df["label"]

    model = LogisticRegression(max_iter=1000, C=2.0)
    model.fit(X, y)

    return model, vectorizer


CATEGORY_CONFIG = {
    "depression": {
        "emoji": "🌧️",
        "color": "#2c3e6b",
        "bg": "#e8ecf5",
        "tag_bg": "#2c3e6b",
        "tag_color": "#fff",
        "description": "The text reflects feelings of sadness, hopelessness, or emotional numbness commonly associated with depressive states.",
    },
    "anxiety": {
        "emoji": "⚡",
        "color": "#7b3f00",
        "bg": "#fdf3e7",
        "tag_bg": "#e67e22",
        "tag_color": "#fff",
        "description": "The text suggests excessive worry, fear, or physical tension consistent with anxious thought patterns.",
    },
    "stress": {
        "emoji": "🔥",
        "color": "#6b1a1a",
        "bg": "#fdecea",
        "tag_bg": "#c0392b",
        "tag_color": "#fff",
        "description": "The text indicates feeling overwhelmed, pressured, or burnt out — typical markers of acute stress.",
    },
    "normal": {
        "emoji": "🌱",
        "color": "#1a4a2e",
        "bg": "#e8f5ec",
        "tag_bg": "#27ae60",
        "tag_color": "#fff",
        "description": "The text reflects a balanced or positive emotional state with no significant distress signals.",
    },
}


# --- UI ---
st.title("🧠 Mental Health Sentiment Analyzer")
st.markdown("<p style='color:#888; font-family:DM Mono,monospace; font-size:12px; margin-top:-10px;'>TF-IDF · Logistic Regression · 4-class classification</p>", unsafe_allow_html=True)
st.markdown("---")

st.markdown("""
<p style='color:#555; font-size:14px;'>
Paste a journal entry, tweet, or any personal text. The model classifies the emotional state into one of four categories: 
<strong>Depression</strong>, <strong>Anxiety</strong>, <strong>Stress</strong>, or <strong>Normal</strong>.
</p>
""", unsafe_allow_html=True)

model, vectorizer = train_model()

text_input = st.text_area(
    "Enter text below",
    placeholder="e.g. I've been feeling really overwhelmed lately, can't seem to catch a break...",
    height=180
)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("Analyze Sentiment"):
    if not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        X = vectorizer.transform([text_input])
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0]
        classes = model.classes_

        cfg = CATEGORY_CONFIG[pred]
        confidence = probs[list(classes).index(pred)] * 100

        st.markdown(f"""
        <div class="result-card" style="background-color:{cfg['bg']};">
            <div class="tag" style="background-color:{cfg['tag_bg']}; color:{cfg['tag_color']};">{pred}</div>
            <div style="font-size:2.5rem; margin: 0.3rem 0;">{cfg['emoji']}</div>
            <div style="font-size:1.5rem; font-weight:700; color:{cfg['color']};">
                {pred.capitalize()} <span style="font-size:1rem; font-weight:400; color:#888;">· {confidence:.1f}% confidence</span>
            </div>
            <p style="color:{cfg['color']}; margin-top:0.7rem; font-size:14px; opacity:0.85;">
                {cfg['description']}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Probability breakdown**")

        prob_data = pd.DataFrame({
            "Category": classes,
            "Probability (%)": [round(p * 100, 1) for p in probs]
        }).sort_values("Probability (%)", ascending=False)

        st.dataframe(prob_data, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("""
<div class="footer">
    ⚠️ This tool is not a diagnostic instrument. If you or someone you know is struggling, please seek professional support.<br><br>
    Model: Logistic Regression · Features: TF-IDF bigrams (1000 terms) · Classes: depression / anxiety / stress / normal
</div>
""", unsafe_allow_html=True)
