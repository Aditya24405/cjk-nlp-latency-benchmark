import time
import torch
import jieba
from kiwipiepy import Kiwi
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

app = FastAPI()

jieba.initialize()
kiwi = Kiwi()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

zh_name = "hfl/chinese-electra-180g-small-discriminator"
zh_tokenizer = AutoTokenizer.from_pretrained(zh_name)
zh_model = AutoModel.from_pretrained(zh_name).to(device)
zh_model.eval()

ko_name = "monologg/koelectra-small-v3-discriminator"
ko_tokenizer = AutoTokenizer.from_pretrained(ko_name)
ko_model = AutoModel.from_pretrained(ko_name).to(device)
ko_model.eval()

class Query(BaseModel):
    sentence: str

@app.post("/parse/jieba")
def parse_jieba(query: Query):
    start = time.perf_counter()
    tokens = jieba.lcut(query.sentence)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}

@app.post("/parse/zh_transformer")
def parse_zh_transformer(query: Query):
    start = time.perf_counter()
    with torch.no_grad():
        inputs = zh_tokenizer(query.sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
        _ = zh_model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    tokens = zh_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[1:-1]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}

@app.post("/parse/kiwi")
def parse_kiwi(query: Query):
    start = time.perf_counter()
    tokens = [{"form": t.form, "tag": t.tag} for t in kiwi.tokenize(query.sentence)]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}

@app.post("/parse/ko_transformer")
def parse_ko_transformer(query: Query):
    start = time.perf_counter()
    with torch.no_grad():
        inputs = ko_tokenizer(query.sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
        _ = ko_model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    tokens = ko_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[1:-1]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}