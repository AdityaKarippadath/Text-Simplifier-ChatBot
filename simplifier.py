from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_PATH = "./t5_small_simplifier"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def simplify(text: str) -> str:
    input_text = "simplify: " + text

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=256
    ).to(device)

    output_ids = model.generate(
        inputs["input_ids"],
        num_beams=5,
        max_length=128,
        early_stopping=True
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
