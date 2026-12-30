from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
load_dotenv()
SAMPLE_TEXT = """# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.

## Types of Machine Learning

### Supervised Learning
Supervised learning uses labeled data to train models. The algorithm learns to map inputs to outputs based on example input-output pairs.

Common algorithms include:
- Linear Regression
- Decision Trees
- Neural Networks

### Unsupervised Learning
Unsupervised learning finds hidden patterns in unlabeled data. The algorithm discovers structure without predefined labels.

Common algorithms include:
- K-Means Clustering
- Principal Component Analysis
- Autoencoders

## Applications

Machine learning is used in many fields:
1. Image recognition
2. Natural language processing
3. Recommendation systems
4. Fraud detection
5. Autonomous vehicles
""".strip()

SAMPLE_CODE = '''
def quicksort(arr):
    """
    Quicksort implementation in Python.
    Time complexity: O(n log n) average, O(n²) worst case.
    """
    if len(arr) <= 1:
        return arr

    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]

    return quicksort(left) + middle + quicksort(right)


def binary_search(arr, target):
    """
    Binary search implementation.
    Requires sorted array.
    Time complexity: O(log n)
    """
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
'''
def recursive_text_splitter():
    splitter = RecursiveCharacterTextSplitter(chunk_size=300,chunk_overlap=50,separators=["\n\n","\n"," "])
    Docs = Document(
        page_content=SAMPLE_TEXT,
        metadata={"source":"Trust me bro"}
    )
    chunks = splitter.split_documents([Docs])
    print(f"Total Number of Chunks: {len(chunks)}")
    for c,chunk in enumerate(chunks):
        print(f"Chunk Size {c+1}: {len(chunk.page_content)}")
        print(f"Chunk {c+1}: {chunk.page_content} with Source as {chunk.metadata["source"]}")
def chunk_size_comparison():
    sizes = [200, 500, 1000]
    for size in sizes:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=size
        )
        chunks = splitter.split_text(SAMPLE_TEXT)
        print(f" Size {size}: {len(chunks)} chunks")
        for i,chunk in enumerate(chunks):
            print(f"{size} Category Chunk {i}: {chunk}")
def overlapping_importance():
    text = "The quick brown fox jumps over the lazy dog. " * 10
    no_overlap = RecursiveCharacterTextSplitter(
        chunk_size=50,chunk_overlap=0
    )
    some_overlap = RecursiveCharacterTextSplitter(
        chunk_size=50,chunk_overlap=20
    )
    all_overlap = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=50
    )
    chunks_no_overlap = no_overlap.split_text(text)
    chunks_some_overlap = some_overlap.split_text(text)
    chunks_all_overlap = all_overlap.split_text(text)
    print("Without overlap:")
    print(f"  Chunk 1 end: ...{chunks_no_overlap[0][-20:]}")
    print(f"  Chunk 2 start: {chunks_no_overlap[1][:20]}...")

    print("\nWith Some overlap:")
    print(f"  Chunk 1 end: ...{chunks_some_overlap[0][-20:]}")
    print(f"  Chunk 2 start: {chunks_some_overlap[1][:20]}...")

    print("\nWith all overlap:")
    print(f"  Chunk 1 end: ...{chunks_all_overlap[0][-20:]}")
    print(f"  Chunk 2 start: {chunks_all_overlap[1][:20]}...")
    print(f"  Chunk 2 end: ...{chunks_all_overlap[1][-20:]}")
    print(f"  Chunk 3 start: {chunks_all_overlap[2][:20]}...")
if __name__ == "__main__":
    # recursive_text_splitter()
    # chunk_size_comparison()
    overlapping_importance()