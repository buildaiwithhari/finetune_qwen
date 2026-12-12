from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

os.environ["USE_HUB_KERNELS"] = "0"

MODEL_DIR = Path(__file__).parent / "qwen-qlora-adapter/final_model"


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True)

SYSTEM_PROMPT = "You are a helpful assistant. Keep answers short and clear."

while True:
    q = input("You: ")
    if q.lower() in ("exit", "quit"):
        break

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q},
    ]

    # print(msgs)

    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # print(text)
    inputs = tok(text, return_tensors="pt")
    # print(inputs)
    out = model.generate(**inputs, max_new_tokens=256)
    # print(out)
    # print(tok.decode(out))
  
    print("Qwen:", tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))