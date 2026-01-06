import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"
ADAPTER_DIR = "./lora_model"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="cpu",
    torch_dtype=torch.float32,
)

model = PeftModel.from_pretrained(base, ADAPTER_DIR)
model.eval()

def chat(user_text, history):
    prompt = user_text if history is None else "\n".join([f"User: {u}\nAssistant: {a}" for u, a in history] + [f"User: {user_text}\nAssistant:"])
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    answer = tokenizer.decode(out[0], skip_special_tokens=True)
    if "Assistant:" in answer:
        answer = answer.split("Assistant:")[-1].strip()
    return answer

demo = gr.ChatInterface(chat, title="ID2223 Lab2 Chatbot")
demo.launch()
