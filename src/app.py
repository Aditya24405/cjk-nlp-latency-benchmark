import time
import torch
import fugashi
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

app = FastAPI()

tagger = fugashi.Tagger()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "izumi-lab/electra-small-japanese-discriminator"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()

class Query(BaseModel):
    sentence: str

@app.post("/parse/mecab")
def parse_mecab(query: Query):
    start = time.perf_counter()
    tokens = [{"surface": w.surface, "lemma": w.feature.lemma} for w in tagger(query.sentence)]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}

@app.post("/parse/transformer")
def parse_transformer(query: Query):
    start = time.perf_counter()
    with torch.no_grad():
        inputs = tokenizer(query.sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
        _ = model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[1:-1]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}