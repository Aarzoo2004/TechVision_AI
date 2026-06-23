import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path
from src.token_tools import build_transparency_info

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
CHROMA_PATH = BASE_DIR / "chroma_store"
MODEL_NAME = os.getenv("MODEL_NAME","groq:qwen/qwen3-32b")

class State(TypedDict):
    question: str
    context: List[str]
    sources: List[str]
    answer: str
    messages: List
    transparency: dict
    
def retrieve(state: State) -> dict:
    print(f"\n[RETRIEVE] Searching for: {state['question']}")
    
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(name="techvision")
    
    query_vector = embedder.encode(state['question']).tolist()  
    
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=5
    )
    
    context = results['documents'][0]
    sources = [m["source"] for m in results['metadatas'][0]]
    
    print(f"[RETRIEVE] Found {len(context)} chunks")
    
    for source in sources:
        print(f" - {source}")
    
    return {
        "context": context,
        "sources": sources
    }
    
def generate(state: State) -> dict:
    print(f"\n[GENERATE] Building answer...")
    
    llm = init_chat_model(MODEL_NAME)
    
    context_text = "\n\n".join(state['context'])
    
    prompt = f"""You are a helpful assistant for Techvision Consulting.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't have that information in my knowledge base."

Context:
{context_text}

Question: {state['question']}

Answer:"""

    response = llm.invoke(prompt)
    updated_messages = list(state.get("messages", []))
    updated_messages.append(HumanMessage(content=state['question']))
    updated_messages.append(AIMessage(content=response.content))
    
    print(f"[GENERATE] Answer ready")
    
    transparency = build_transparency_info(
        question=state['question'],
        context=state['context'],
        sources=state['sources'],
        answer=response.content
    )
    
    return {
        "answer": response.content,
        "messages": updated_messages,
        "transparency": transparency
    }
    
def build_graph():
    graph = StateGraph(State)
    
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    
    return graph.compile()

if __name__ == "__main__":
    rag = build_graph()

    question = "What services does Techvision Consulting offer?"

    result = rag.invoke({
        "question": question,
        "context": [],
        "sources": [],
        "answer": "",
        "messages": [],
        "transparency": {}
    })

    print("\n" + "="*50)
    print(f"QUESTION: {result['question']}")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nSOURCES:")
    for source in result['transparency']['sources']:
        print(f"  - {source}")
    print(f"\nTOKEN USAGE:")
    print(f"  Prompt tokens : {result['transparency']['prompt_tokens']}")
    print(f"  Answer tokens : {result['transparency']['answer_tokens']}")
    print(f"  Total tokens  : {result['transparency']['total_tokens']}")
    
    