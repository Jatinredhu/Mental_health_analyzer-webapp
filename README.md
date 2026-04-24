# 🧠 Mental Health Sentiment Analyzer

A machine learning web app that classifies text into four emotional states: **Depression**, **Anxiety**, **Stress**, or **Normal**.

## How it works

1. Input text is vectorized using **TF-IDF** with bigrams (captures phrases like "can't sleep", "no hope")
2. A **Logistic Regression** model classifies it into one of 4 mental health categories
3. Full probability breakdown is displayed for all classes

## Tech Stack

- **Frontend/Backend**: Streamlit
- **ML Model**: Scikit-learn (Logistic Regression)
- **Feature Extraction**: TF-IDF Vectorizer (1000 terms, bigrams)

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Classes

| Label | Description |
|-------|-------------|
| Depression | Hopelessness, emptiness, low energy |
| Anxiety | Worry, panic, restlessness |
| Stress | Overwhelm, burnout, pressure |
| Normal | Balanced, positive, no distress |

## Disclaimer

This tool is **not a diagnostic instrument**. It is a demonstration of NLP-based text classification. If you or someone you know is struggling, please seek professional support.
