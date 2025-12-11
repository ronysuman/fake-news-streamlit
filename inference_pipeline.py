
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = torch.device("cpu")
repo_id = "acemindsassignment/fake-news-distilbert"
token = None  # If your model is private, set token here or use HF_TOKEN env var

tokenizer = AutoTokenizer.from_pretrained(repo_id, use_auth_token=token)
model = AutoModelForSequenceClassification.from_pretrained(repo_id, use_auth_token=token)
model.to(device)
model.eval()

softmax = torch.nn.Softmax(dim=-1)

def predict_label(text, max_length=256):
    if not isinstance(text, str):
        text = str(text)
    enc = tokenizer(text, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    probs = softmax(logits).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    score = float(probs[pred])
    return {
        "prediction": pred,
        "confidence": score,
        "probabilities": probs.tolist()
    }
