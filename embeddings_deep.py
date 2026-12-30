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
if __name__ == "__main__":
    basic_embedding()