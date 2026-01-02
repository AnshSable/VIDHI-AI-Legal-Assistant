from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import sys

# Configuration
VECTOR_DB_PATH = "data/vector_db"
COLLECTION_NAME = "legal_docs"

def query_vector_db(query_text):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    
    results = vector_db.similarity_search(query_text, k=3)
    
    print(f"\nQuery: {query_text}")
    print("-" * 50)
    for i, res in enumerate(results):
        print(f"Result {i+1}:")
        print(res.page_content)
        print(f"Source: {res.metadata.get('source', 'Unknown')}")
        print("-" * 50)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        query_vector_db(query)
    else:
        print("Please provide a query as an argument.")
