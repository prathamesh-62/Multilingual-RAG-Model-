import os
from huggingface_hub import InferenceClient
from langchain_core.runnables import RunnableLambda

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
HF_TOKEN = os.getenv("HF_TOKEN")

main_client = InferenceClient(
    model=MODEL_NAME,
    token=HF_TOKEN,
    timeout=120
)

def generate_response(prompt, max_tokens, temperature, top_p) -> str:

    if hasattr(prompt, "to_string"):
        prompt = prompt.to_string()
        
    messages = [
            {"role": "system", "content": "You are a precise and strict assistant. Follow instructions exactly."},
            {"role": "user", "content": prompt}
    ]
    
    response = main_client.chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    return response.choices[0].message.content.strip()
    
def generate_qa(prompt):
    return generate_response(
        prompt,
        temperature=0.1,
        max_tokens=512,
        top_p=0.9
    )

def generate_summary(prompt):
    return generate_response(
        prompt,
        temperature=0.2,
        max_tokens=2048,
        top_p=0.95
    )

def generate_translation(prompt):
    return generate_response(
        prompt,
        temperature=0.0,
        max_tokens=2048,
        top_p=1.0
    )

def generate_intent(prompt):
    return generate_response(
        prompt,
        temperature=0.0,
        max_tokens=20,
        top_p=1.0
    )

def generate_title(prompt):
    return generate_response(
        prompt,
        temperature=0.5,
        max_tokens=50,
        top_p=0.9
    )

def generate_rewrite(prompt):
    return generate_response(
        prompt,
        temperature=0.0,
        max_tokens=100,
        top_p=1.0
    )

main_llm = RunnableLambda(generate_qa)
main_llm_summary = RunnableLambda(generate_summary)
translation_llm = RunnableLambda(generate_translation)
intent_llm = RunnableLambda(generate_intent)
title_llm = RunnableLambda(generate_title)
query_rewrite_llm = RunnableLambda(generate_rewrite)