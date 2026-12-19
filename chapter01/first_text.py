"""Chapter 1: generate your first text (book pp. 61-64), adapted to run without an NVIDIA GPU."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL = "microsoft/Phi-3-mini-4k-instruct"
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(MODEL, device_map=device, torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,  # return only the model's answer, not the prompt
    max_new_tokens=500,      # stop runaway output
    do_sample=False,         # always pick the most probable next token
)

messages = [{"role": "user", "content": "Create a funny joke about chickens."}]
print(generator(messages)[0]["generated_text"])
