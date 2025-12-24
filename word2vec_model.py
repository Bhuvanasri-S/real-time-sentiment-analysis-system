import pandas as pd
from gensim.models import Word2Vec
from preprocessing import clean_text, tokenize_text
import pickle

# 1. Load dataset
df = pd.read_csv("sentimentdataset.csv")

# 2. Keep only required columns
df = df[['Text', 'Sentiment']]

# 3. Drop missing values
df.dropna(inplace=True)

# 4. Clean and tokenize text
df['cleaned_text'] = df['Text'].apply(clean_text)
df['tokens'] = df['cleaned_text'].apply(tokenize_text)

# 5. Prepare data for Word2Vec
sentences = df['tokens'].tolist()

# 6. Train Word2Vec model (CBOW)
word2vec_model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=0  # sg=0 means CBOW
)

# 7. Save Word2Vec model
with open("word2vec_model.pkl", "wb") as f:
    pickle.dump(word2vec_model, f)

print("✅ Word2Vec model trained and saved successfully!")
