import torch
from langchain_core.runnables import RunnableLambda
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

#"Qwen/Qwen2.5-3B-Instruct"
#"Qwen/Qwen2.5-1.5B-Instruct"
#"Qwen/Qwen2.5-3B-Instruct"
#"Qwen/Qwen2.5-1.5B-Instruct"

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
HF_TOKEN = "..."

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    token=HF_TOKEN,
    quantization_config=bnb_config,
    device_map="auto"
)

model.eval()

def generate_response(prompt, temperature, max_tokens, top_p):
    
    if hasattr(prompt, "to_string"):
        prompt = prompt.to_string()

    messages = [
        {"role": "system", "content": "You are a precise assistant."},
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True if temperature > 0 else False,
            repetition_penalty=1.1
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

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
        max_tokens=1024,
        top_p=0.95
    )

def generate_translation(prompt):
    return generate_response(
        prompt,
        temperature=0.0,
        max_tokens=512,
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

main_llm = RunnableLambda(generate_qa)
main_llm_summary = RunnableLambda(generate_summary)
translation_llm = RunnableLambda(generate_translation)
intent_llm = RunnableLambda(generate_intent)
title_llm = RunnableLambda(generate_title)