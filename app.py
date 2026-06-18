import os
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import gradio as gr

load_dotenv()

# setup
embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="digikala")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def answer_question(question):
    # 1. embed the question
    query_embedding = embedding_model.encode(["query: " + question]).tolist()
    
    # 2. search chroma
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )
    
    # 3. build context
    context = "\n".join(results['documents'][0])
    
    # 4. ask groq
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": "تو یه دستیار هوشمند هستی که بر اساس نظرات کاربران دیجیکالا به سوالات جواب می‌دی."
            },
            {
                "role": "user",
                "content": f"نظرات کاربران:\n{context}\n\nسوال: {question}"
            }
        ]
    )
    
    return response.choices[0].message.content

# gradio ui
demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="سوال شما"),
    outputs=gr.Textbox(label="جواب"),
    title="ParsiShop-RAG"
)

demo.launch()