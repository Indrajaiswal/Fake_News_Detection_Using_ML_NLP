# ================================
# Fake News Detection App (Streamlit)
# ================================

import streamlit as st
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ----------------------------
# NLTK Setup (Safe for Deployment)
# ----------------------------
ps = PorterStemmer()

# Download stopwords if not already present
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))

# ----------------------------
# Load TF-IDF vectorizer and trained model
# ----------------------------
try:
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)

    with open('best_fake_news_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError as e:
    st.error(f"❌ Error loading model or vectorizer: {e}")
    st.stop()

# ----------------------------
# Text Preprocessing Function
# ----------------------------
def transform_text(text):
    """
    Lowercase → Remove punctuation → Remove stopwords → Stemming
    """
    text = str(text).lower()
    # Tokenize using regex
    tokens = re.findall(r'\b\w+\b', text)
    # Remove stopwords and punctuation
    tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    # Apply stemming
    tokens = [ps.stem(word) for word in tokens]
    return " ".join(tokens)

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection")
st.write("Enter a news article below to check if it is TRUE or FAKE.")

# Input area
input_content = st.text_area("Enter news article/content:", height=200)

# Predict button
if st.button("Predict"):
    if input_content.strip() == "":
        st.warning("⚠️ Please enter a valid news article or content.")
    else:
        # Preprocess text
        transformed_content = transform_text(input_content)
        # Convert to TF-IDF vector
        vector_input = tfidf.transform([transformed_content])
        # Predict
        result = model.predict(vector_input)[0]
        prob = model.predict_proba(vector_input)[0]

        # Show results
        if result == 1:
            st.success(f"✅ This news is TRUE. (Confidence: {prob[1]*100:.2f}%)")
        else:
            st.error(f"⚠️ This news is FAKE. (Confidence: {prob[0]*100:.2f}%)")