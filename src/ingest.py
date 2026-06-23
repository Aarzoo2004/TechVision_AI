import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
PUBLIC_DIR = DATA_DIR / "public_data"
INTERNAL_DIR = DATA_DIR / "mock_internal_docs"

def load_documents():
    print("Loading documents...")
    
    loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True
    )
    
    docs = loader.load()
    print(f"Loaded {len(docs)} documents.")
    return docs

def chunk_documents(docs):
    print("chunking documents...")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    return chunks

CHROMA_PATH = BASE_DIR / "chroma_store"

def build_vector_store(chunks):
    print("Loading embedding model...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Building vector store...")
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(name="techvision")
    
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    ids = [str(i) for i in range(len(chunks))]
    
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()
    
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    
    print(f"Stored {collection.count()} chunks in ChromaDB.")
    return collection

if __name__ == "__main__":
    documents = load_documents()
    chunks = chunk_documents(documents)
    
    print("\n--Sample Chunks--")
    print(f"Content:\n{chunks[0].page_content}")
    print(f"Metadata:\n{chunks[0].metadata}")
    
    collection = build_vector_store(chunks)