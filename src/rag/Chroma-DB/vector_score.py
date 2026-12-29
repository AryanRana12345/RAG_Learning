import tempfile
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
SAMPLE_DOCS = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models.",
        metadata={"source": "langchain_docs", "topic": "overview"},
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        metadata={"source": "langgraph_docs", "topic": "overview"},
    ),
    Document(
        page_content="Vector stores are databases optimized for storing and searching embeddings.",
        metadata={"source": "vector_guide", "topic": "database"},
    ),
    Document(
        page_content="RAG combines retrieval with generation for more accurate LLM responses.",
        metadata={"source": "rag_guide", "topic": "architecture"},
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors for semantic similarity.",
        metadata={"source": "embeddings_guide", "topic": "fundamentals"},
    ),
    Document(
        page_content="Chroma is an open-source embedding database for AI applications.",
        metadata={"source": "chroma_docs", "topic": "database"},
    ),
    Document(
        page_content="FAISS is a library for efficient similarity search developed by Facebook.",
        metadata={"source": "faiss_docs", "topic": "database"},
    ),
    Document(
        page_content="Pinecone is a managed vector database service for production workloads.",
        metadata={"source": "pinecone_docs", "topic": "database"},
    ),
]
def similarity_search_with_score():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,embedding=embedding_model,persist_directory=tmpdir
        )
        query="Explain Pine Cones."
        results_with_scores = vectorstore.similarity_search(query,k=2)
        for i,doc in enumerate(results_with_scores):
            # similarity_score = 1/(1+score)
            print(f"Result {i+1}: {doc.page_content} and metadata as {doc.metadata} ")

def metadata_filtering():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        vectorstore=Chroma.from_documents(
            documents=SAMPLE_DOCS,embedding=embedding_model,persist_directory=tmpdir
        )
        query="Only Databasse related topics please"
        result = vectorstore.similarity_search(query,k=5,filter={"topic":"database"})
        for i,doc in enumerate(result):
            print(f"Result {i+1}: {doc.page_content} with Source as {doc.metadata["source"]} and topic as {doc.metadata["topic"]}")
if __name__ == "__main__":
    #similarity_search_with_score()
    metadata_filtering()