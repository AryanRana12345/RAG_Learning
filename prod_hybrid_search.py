from langchain_classic.retrievers import EnsembleRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from dotenv import load_dotenv
load_dotenv()
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
documents = [
    Document(
        page_content=(
            'Gateway AX-9200 is our dual-band office router. It handles '
            'up to 120 concurrent wireless devices and supports VLAN segmentation.'
        ),
        metadata={'type': 'product'},
    ),
    Document(
        page_content=(
            'Sensor node SN-408B monitors server-rack temperature and '
            'humidity, streaming telemetry over MQTT every 10 seconds.'
        ),
        metadata={'type': 'product'},
    ),
    Document(
        page_content=(
            'When wireless clients drop repeatedly, reboot the access point, '
            'update the firmware, and check for channel interference on 2.4 GHz.'
        ),
        metadata={'type': 'troubleshooting'},
    ),
    Document(
        page_content=(
            'Error code ERR_TLS_HANDSHAKE_409 indicates the client certificate '
            'expired or the system clock is out of sync with the auth server.'
        ),
        metadata={'type': 'error'},
    ),
    Document(
        page_content=(
            'Error code ERR_RATE_LIMIT_429 triggers when an API client exceeds '
            '100 requests per minute. Apply exponential backoff before retrying.'
        ),
        metadata={'type': 'error'},
    ),
    Document(
        page_content=(
            'Set environment flag MAX_RETRY_DEPTH=5 and enable circuit breaker '
            'mode in gateway.yaml to stop cascading timeouts during outages.'
        ),
        metadata={'type': 'config'},
    ),
    Document(
        page_content=(
            'All external service accounts must authenticate using short-lived '
            'OAuth2 tokens and rotate signing keys every 90 days.'
        ),
        metadata={'type': 'security'},
    ),
    Document(
        page_content=(
            'Enterprise SLA tier ENT-PRO-24 guarantees 99.95% uptime and '
            'credits 10% of the monthly invoice if unplanned downtime exceeds 22 minutes.'
        ),
        metadata={'type': 'billing'},
    ),
]
vectorstore = Chroma.from_documents(
    documents,
    embedding_model,
    collection_name="hybrid_test"
)
vector_result = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

bm25_result = BM25Retriever.from_documents(
    documents,k=3
)

Ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_result,bm25_result],
    weights=[0.5,0.5]
)

def test_query(query, name, retriever):
    results = retriever.invoke(query)
    print(f"\\n{name} - Query: \'{query}\'")
    for i, doc in enumerate(results[:3]):
        preview = doc.page_content[:80] + '...'
        print(f"  {i+1}. {preview}")
    return results
test_queries = [
    'AX-9200 specifications',             
    'ERR_TLS_HANDSHAKE_409 error',        
    'How do external accounts log in?',   
    'MQTT telemetry',                     
    'office router setup',                
]

for query in test_queries:
    print('=' * 60)
    vector_results = test_query(query, 'VECTOR', vector_result)
    bm25_results = test_query(query, 'BM25', bm25_result)
    hybrid_results = test_query(query, 'HYBRID' , Ensemble_retriever)
