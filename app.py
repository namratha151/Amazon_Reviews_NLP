

import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------------
# NLTK RESOURCES
# -------------------------------

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

stop_words = set(stopwords.words("english"))
stop_words -= {"no", "nor", "not"}

lemmatizer = WordNetLemmatizer()

# -------------------------------
# LOAD SAVED FILES
# -------------------------------

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("bow.pkl", "rb") as f:
    bow = pickle.load(f)


# -------------------------------
# TEXT PREPROCESSING
# -------------------------------

def preprocess_text(review_text):

    review_text = review_text.lower()

    review_text = re.sub(r'[^a-zA-Z\s]', ' ', review_text)

    words = review_text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(words)


# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Amazon Review Analyzer",
    page_icon="🛒",
    layout="centered"
)


# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.main-header {
    background: linear-gradient(135deg, #ff9900, #ffb84d);
    color: #172337;
    text-align: center;
    padding: 30px 20px;
    border-radius: 15px;
    margin-bottom: 30px;
}

.main-header h1 {
    font-size: 38px;
    font-weight: bold;
    margin-bottom: 10px;
}

.main-header p {
    font-size: 18px;
    margin: 0;
}
</style>
""", unsafe_allow_html=True)


# -------------------------------

# HEADER
# -------------------------------

st.markdown("""
<div class="main-header">
    <h1>🛒 Amazon Review Analyzer</h1>
    <p>AI-Powered Product Review Sentiment Analysis</p>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# INTRODUCTION
# -------------------------------

st.markdown("### ✨ Discover Customer Opinions")

st.markdown("""
<p style="color:#dbeafe !important;">
Analyze Amazon product reviews using Natural Language
Processing and Machine Learning. Enter a review below
to discover its sentiment.
</p>
""", unsafe_allow_html=True)


# -------------------------------
# USER INPUT
# -------------------------------

review = st.text_area(
    "📝 Enter Your Product Review",
    height=150,
    placeholder="Example: This product is amazing. Excellent quality and fast delivery!"
)


# -------------------------------
# PREDICTION
# -------------------------------

if st.button("🔍 Analyze Sentiment"):

    if review.strip() == "":

        st.warning("Please enter a product review.")

    else:

        clean_review = preprocess_text(review)

        review_vector = bow.transform([clean_review])

        prediction = model.predict(review_vector)

        st.markdown(
            '<div class="result-card">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<h2>Sentiment Analysis Result</h2>',
            unsafe_allow_html=True
        )

        if prediction[0] == 1:

            st.markdown(
                '<div class="positive">😊 POSITIVE REVIEW</div>',
                unsafe_allow_html=True
            )

            st.balloons()

        else:

            st.markdown(
                '<div class="negative">😞 NEGATIVE REVIEW</div>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        # Preprocessing details

        with st.expander("🔎 View NLP Preprocessing Details"):

            st.write("**Original Review:**")
            st.write(review)

            st.write("**Cleaned Review:**")
            st.write(clean_review)

            st.write("**Bag of Words Shape:**")
            st.write(review_vector.shape)


st.markdown("""
<style>
.footer {
    background: linear-gradient(135deg, #ff9900, #ffb84d);
    color: #172337;
    text-align: center;
    padding: 18px;
    border-radius: 10px;
    margin-top: 30px;
    font-size: 15px;
}

.footer p {
    margin: 5px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# FOOTER
# -------------------------------

st.markdown("""
<div class="footer">
    <p>Built with ❤️ using Python | NLP | Machine Learning | Streamlit</p>
    <p>Amazon Product Review Sentiment Analysis Project</p>
</div>
""", unsafe_allow_html=True)