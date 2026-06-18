import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# 1. load data
print("Loading data...")
df = pd.read_csv("data/digikala-comments.csv")
df = df.dropna(subset=['body'])
df = df.head(100000)
df = df.drop_duplicates(subset=['id'])


# 2. load embedding model
print("Loading embedding model...")
model = SentenceTransformer("intfloat/multilingual-e5-small")

# 3. setup chroma
client = chromadb.PersistentClient(path="./chroma_db")
client.delete_collection(name="digikala")
collection = client.get_or_create_collection(name="digikala")

# 4. embed and store in batches
print("Embedding and storing...")
batch_size = 500

for i in range(0, len(df), batch_size):
    batch = df.iloc[i:i+batch_size]
    
    texts = ["passage: " + str(row['title']) + " " + str(row['body']) 
             for _, row in batch.iterrows()]
    
    embeddings = model.encode(texts).tolist()
    
    ids = [str(row['id']) for _, row in batch.iterrows()]
    
    collection.add(
        embeddings=embeddings,
        documents=texts,
        ids=ids
    )
    
    print(f"Stored {min(i+batch_size, len(df))}/{len(df)}")

print("Done!")