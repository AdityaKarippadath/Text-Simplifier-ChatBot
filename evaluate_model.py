# evaluate_model.py
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import Dataset
import evaluate
import textstat
from tqdm import tqdm
import os

# -----------------------------
# Paths (use forward slashes or raw strings)
# -----------------------------
MODEL_PATH = r"F:/Project/GPU/NLP/t5_small_simplifier"
DATASET_PATH = r"F:/Project/GPU/NLP/wikilarge"

# -----------------------------
# Load model & tokenizer
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# -----------------------------
# Load WikiLarge test set
# -----------------------------
def load_split(complex_path, simple_path):
    with open(complex_path, "r", encoding="utf-8") as f:
        complex_lines = [line.strip() for line in f]
    with open(simple_path, "r", encoding="utf-8") as f:
        simple_lines = [line.strip() for line in f]
    return Dataset.from_dict({"input_text": complex_lines, "target_text": simple_lines})

test_dataset = load_split(
    os.path.join(DATASET_PATH, "wiki.full.aner.test.src"),
    os.path.join(DATASET_PATH, "wiki.full.aner.test.dst")
)

# -----------------------------
# Inference function
# -----------------------------
def simplify(text: str) -> str:
    input_text = "simplify: " + text
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=256
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            inputs["input_ids"],
            num_beams=5,
            max_length=128,
            early_stopping=True
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# -----------------------------
# Initialize metrics
# -----------------------------
sari_metric = evaluate.load("sari")
bleu_metric = evaluate.load("bleu")

predictions = []
references = []
sari_inputs = []

# -----------------------------
# Generate predictions
# -----------------------------
print("Generating predictions on test set...")
for example in tqdm(test_dataset):
    src = example["input_text"]
    tgt = example["target_text"]

    pred = simplify(src)

    predictions.append(pred)
    references.append([tgt])       # BLEU expects list of references
    sari_inputs.append((src, [tgt], pred))

# -----------------------------
# Compute BLEU
# -----------------------------
bleu_score = bleu_metric.compute(predictions=predictions, references=references)["bleu"]

# -----------------------------
# Compute SARI
# -----------------------------
sari_scores = []
for complex_sent, refs, pred_sent in sari_inputs:
    score = sari_metric.compute(
        sources=[complex_sent],
        predictions=[pred_sent],
        references=[refs]
    )["sari"]  # <- updated key
    sari_scores.append(score)
avg_sari = sum(sari_scores) / len(sari_scores)

# -----------------------------
# Compute FKGL readability
# -----------------------------
fkgl_scores = [textstat.flesch_kincaid_grade(pred) for pred in predictions]
avg_fkgl = sum(fkgl_scores) / len(fkgl_scores)

# -----------------------------
# Print results
# -----------------------------
print("\n====== Evaluation on WikiLarge Test Set ======")
print(f"SARI Score:  {avg_sari:.2f}")
print(f"BLEU Score:  {bleu_score:.4f}")
print(f"FKGL Score:  {avg_fkgl:.2f}")
print("==============================================")
