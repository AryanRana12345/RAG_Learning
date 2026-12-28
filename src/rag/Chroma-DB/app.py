import chromadb
chroma_client = chromadb.Client()
collection_name = "test_collection"
collection = chroma_client.get_or_create_collection("test_collection")
documents = [
    {"id":"doc1","text":"Hello Sir, How are you doing?"},
    {"id":"doc2","text":"Who the f**k are you?"},
    {"id":"doc3","text":"You look familiar, Do i know you?"},
]
for doc in documents:
    collection.upsert(ids=doc["id"],documents=doc["text"])
query = "Who the f**k are you?"
result = collection.query(
    query_texts = [query],
    n_results=3,
)
print(result) 