import pandas as pd
import numpy as np
import pickle
from preprocessing import clean_text, tokenize_text
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from gensim.models import Word2Vec

# 1. Load dataset
df = pd.read_csv("sentimentdataset.csv")
df = df[['Text', 'Sentiment']]
df.dropna(inplace=True)

# 2. Clean and tokenize text
df['cleaned_text'] = df['Text'].apply(clean_text)
df['tokens'] = df['cleaned_text'].apply(tokenize_text)

# 3. Load trained Word2Vec model
with open("word2vec_model.pkl", "rb") as f:
    word2vec_model = pickle.load(f)

# 4. Function to create AvgWord2Vec vector
def get_avg_word2vec(tokens, model, vector_size):
    vectors = []
    for word in tokens:
        if word in model.wv:
            vectors.append(model.wv[word])

    if len(vectors) == 0:
        return np.zeros(vector_size)

    return np.mean(vectors, axis=0)

# 5. Create feature vectors
X = np.array([
    get_avg_word2vec(tokens, word2vec_model, 100)
    for tokens in df['tokens']
])

# 6. Encode sentiment labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['Sentiment'])

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train ML model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 9. Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# 10. Save trained model and label encoder
with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("✅ Sentiment model and label encoder saved successfully!")
