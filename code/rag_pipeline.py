import os
import shutil
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DB_DIR = "./chroma_db"
KB_DIR = "./knowledge_base"

def build_rag_system():
    print("🔄 Initializing Vector Database...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # 🚨 Force wipe the old database to guarantee clean metadata tags
    if os.path.exists(DB_DIR):
        print("🗑️ Wiping old database to prevent metadata conflicts...")
        shutil.rmtree(DB_DIR)

    if not os.path.exists(KB_DIR):
        print(f"❌ Error: Directory '{KB_DIR}' not found. Run auto_scraper.py first.")
        return None

    documents = []
    
    for filename in os.listdir(KB_DIR):
        if filename.endswith(".txt"):
            filepath = os.path.join(KB_DIR, filename)
            
            company_name = filename.replace("_support.txt", "").replace(".txt", "").lower()
            loader = TextLoader(filepath, encoding="utf-8")
            raw_docs = loader.load()
            
            for doc in raw_docs:
                doc.metadata = {"company": company_name}
            documents.extend(raw_docs)
            print(f"  🏷️ Tagged {len(raw_docs)} files for {company_name.upper()}")

    if not documents:
        print("❌ No text files found in knowledge_base.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print("✅ Fresh Database built and securely tagged with metadata!")
    return vector_db

if __name__ == "__main__":
    build_rag_system()