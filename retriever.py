import os
import shutil
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Load the Documents 
def load_documents(base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(BASE_DIR, "data")

    docs = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith((".md", ".mdux")):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()

                        # Determine company based on the first folder under base_dir (data/).

                        company = "None"
                        try:
                            rel_path = os.path.relpath(file_path, base_dir)
                            top_folder = rel_path.split(os.sep, 1)[0].lower()
                        except Exception:
                            top_folder = ""

                        if top_folder == "hackerrank":
                            company = "HackerRank"
                        elif top_folder == "claude":
                            company = "Claude"
                        elif top_folder == "visa":
                            company = "Visa"
                            
                        # Format as a LangChain Document
                        docs.append(Document(
                            page_content=content,
                            metadata={"source": file_path, "company": company}
                        ))
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")
    return docs

# 2. Build or Load the Vector Database
def get_vector_db():
    persist_directory_v1 = os.path.join(os.path.dirname(__file__), "chroma_db")
    persist_directory_v2 = os.path.join(os.path.dirname(__file__), "chroma_db_v2")
    
    # We use a fast, free local model to convert text to numbers
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    def _filters_work(loaded_db: Chroma) -> bool:
        """Return True if metadata filtering appears to work for known companies."""
        try:
            checks = [
                ("HackerRank", "assessment invite"),
                ("Claude", "api key"),
                ("Visa", "dispute a charge"),
            ]
            for company, query in checks:
                docs = loaded_db.similarity_search(query, k=1, filter={"company": company})
                if not docs:
                    return False
                if docs[0].metadata.get("company") != company:
                    return False
            return True
        except Exception:
            return False
    
    if os.path.exists(persist_directory_v2) and os.listdir(persist_directory_v2):
        print("Loading existing Chroma database (v2)...")
        db = Chroma(persist_directory=persist_directory_v2, embedding_function=embeddings)
        if db._collection.count() > 0 and _filters_work(db):
            return db
        print("Existing Chroma database (v2) filtering looks broken. Rebuilding (v2)...")

    # Fall back to v1 DB if it exists.
    if os.path.exists(persist_directory_v1) and os.listdir(persist_directory_v1):
        print("Loading existing Chroma database...")
        db = Chroma(persist_directory=persist_directory_v1, embedding_function=embeddings)
        if db._collection.count() > 0:
            if _filters_work(db):
                return db
            print("Existing Chroma database filtering looks broken. Rebuilding (v2)...")

        print("Existing Chroma database is empty. Rebuilding from source documents...")
        
    # Ensure v2 starts clean when rebuilding.
    if os.path.exists(persist_directory_v2):
        shutil.rmtree(persist_directory_v2, ignore_errors=True)

    print("Building new Chroma database (v2)... This will take a minute or two.")
    docs = load_documents()
    
    # Break the files into smaller, searchable chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} text chunks.")

    if not chunks:
        raise ValueError(f"No documents were loaded from {os.path.join(BASE_DIR, 'data')}. Check the data path and file extensions.")
    
    # Build and save the database
    db = Chroma.from_documents(chunks, embeddings, persist_directory=persist_directory_v2)
    print(f"Database built and saved to {persist_directory_v2}")
    return db

# 3. The Search Function 
def search_knowledge_base(db, query, company_filter=None, k=3):
    """Searches the vector database for the top k most relevant chunks."""
    
    # If we know the company, try filtering by it to improve relevance. If that returns no results, fall back to an unfiltered search and prefer results mentioning the company in metadata.
    search_kwargs = {"k": k}
    if company_filter and company_filter != "None":
        search_kwargs["filter"] = {"company": company_filter}
        
    results = db.similarity_search(query, **search_kwargs)

    # If the filtered search returns nothing (e.g., DB built without metadata), fall back.
    if (company_filter and company_filter != "None") and not results:
        unfiltered = db.similarity_search(query, k=max(k * 3, k))

        company_lower = str(company_filter).lower()
        preferred = []
        for doc in unfiltered:
            source = str(doc.metadata.get("source", "")).lower() if hasattr(doc, "metadata") else ""
            if company_lower and company_lower in source:
                preferred.append(doc)

        results = (preferred[:k] if preferred else unfiltered[:k])

    return results

if __name__ == "__main__":
    # Initialize the database
    vector_db = get_vector_db()
    
    test_query = "What is the baggage delay policy?"
    print(f"\n--- Testing Search: '{test_query}' ---")
    
    results = search_knowledge_base(vector_db, test_query, company_filter="Visa")
    
    for i, doc in enumerate(results):
        print(f"\nResult {i+1} (Source: {doc.metadata['source']}):")
        print("-" * 40)
        print(doc.page_content[:300] + "...\n")