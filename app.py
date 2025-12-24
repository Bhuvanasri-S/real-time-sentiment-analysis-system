import streamlit as st
import numpy as np
import pickle
from preprocessing import clean_text, tokenize_text

# Load Word2Vec model
with open("word2vec_model.pkl", "rb") as f:
    word2vec_model = pickle.load(f)

# Load trained sentiment model
with open("sentiment_model.pkl", "rb") as f:
    sentiment_model = pickle.load(f)

# Load label encoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


def get_avg_word2vec(tokens, model, vector_size=100):
    vectors = []
    for word in tokens:
        if word in model.wv:
            vectors.append(model.wv[word])

    if len(vectors) == 0:
        return np.zeros(vector_size)

    return np.mean(vectors, axis=0)


# Streamlit UI
st.title("🧠 Real-Time Sentiment Analysis")
st.write("Enter a social media text and predict its sentiment using Word2Vec")

user_input = st.text_area("Enter text here:")

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        # Preprocess input
        cleaned_text = clean_text(user_input)
        tokens = tokenize_text(cleaned_text)

        # Convert to AvgWord2Vec
        vector = get_avg_word2vec(tokens, word2vec_model)
        vector = vector.reshape(1, -1)

        # Predict
        prediction = sentiment_model.predict(vector)
        sentiment = label_encoder.inverse_transform(prediction)[0]

        st.success(f"Predicted Sentiment: **{sentiment}**")
