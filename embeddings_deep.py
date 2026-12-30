from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import numpy as np
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
def basic_embedding():
    text="My name is Aryan and what is your name?"
    embeddings = embedding_model.embed_query(text)
    print(f"Length: {len(embeddings)}")
    print(f"Embedding of query {text} is {embeddings}")
    print(f"Vector Normalise: {np.linalg.norm(embeddings):.2f}")

def batch_embedding():
    doc = [
        "Python is a programming language.",
        "I don't enjoy his company.",
        "Javascript is the future of coding.",
        "Claude is gay."
    ]
    embeddings = embedding_model.embed_documents(doc)
    for i,embed in enumerate(embeddings):
        print(f"Text {i+1} - vector Dimension: {len(embed)}")
        print(f"Text {i+1} - Embedded Vector: {embed[:30]}")
        print(f"Text {i+1} - Vector norm: {np.linalg.norm(embed):.4f}")

if __name__ == "__main__":
    #basic_embedding()
    batch_embedding()