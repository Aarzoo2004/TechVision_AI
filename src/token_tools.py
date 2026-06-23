import tiktoken
import os

def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    # Uses GPT tokenizer as an approximation — close enough for display purposes.
    # For exact Qwen3 counts, swap to AutoTokenizer from transformers.
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def build_transparency_info(question: str, context: list, sources: list, answer: str) -> dict:
    context_text = "\n\n".join(context)
    
    prompt = f"""You are a helpful assistant for Techvision Consulting.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't have that information in my knowledge base."

Context:
{context_text}

Question: {question}

Answer:"""

    prompt_tokens = count_tokens(prompt)
    answer_tokens = count_tokens(answer)
    total_tokens = prompt_tokens + answer_tokens

    clean_sources = list(set([os.path.basename(s) for s in sources]))

    return {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total_tokens,
        "sources": clean_sources
    }