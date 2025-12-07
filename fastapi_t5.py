# fastapi_t5.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os

# ------------------------------
# 1. Input schema
# ------------------------------
class TextInput(BaseModel):
    text: str

# ------------------------------
# 2. Initialize FastAPI
# ------------------------------
app = FastAPI(title="T5 Text Simplification API")

# ------------------------------
# 3. Load tokenizer and model
# ------------------------------
MODEL_PATH = r"F:\Project\GPU\NLP\t5_small_simplifier"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model path not found: {MODEL_PATH}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()  # set to evaluation mode

# ------------------------------
# 4. Simplify function
# ------------------------------
def simplify(text: str) -> str:
    if not text.strip():
        return ""

    input_text = "simplify: " + text  # prefix for T5 fine-tuning

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=256
    ).to(device)

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=128,
        num_beams=5,
        early_stopping=True
    )

    simplified_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return simplified_text

# ------------------------------
# 5. API endpoint
# ------------------------------
@app.post("/simplify")
def simplify_text(input_data: TextInput):
    if not input_data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    simplified = simplify(input_data.text)
    return {"simplified": simplified}

# ------------------------------
# 6. Run server:
# python -m uvicorn fastapi_t5:app --host 127.0.0.1 --port 8000 --reload
# ------------------------------
