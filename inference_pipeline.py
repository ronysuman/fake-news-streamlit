
import torch
import numpy as np
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

device = torch.device("cpu")
tokenizer = DistilBertTokenizerFast.from_pretrained("tokenizer")
model = DistilBertForSequenceClassification.from_pretrained("model")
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
