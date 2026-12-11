import time
import numpy as np
import torch
import fugashi
import jieba
import onnxruntime as ort
from kiwipiepy import Kiwi
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

app = FastAPI()

tagger = fugashi.Tagger()
jieba.initialize()
kiwi = Kiwi()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ja_name = "izumi-lab/electra-small-japanese-discriminator"
ja_tokenizer = AutoTokenizer.from_pretrained(ja_name)
ja_model = AutoModel.from_pretrained(ja_name).to(device)
ja_model.eval()
ja_ort = ort.InferenceSession("onnx_models/ja_electra_int8.onnx", providers=["CPUExecutionProvider"])

zh_name = "hfl/chinese-electra-180g-small-discriminator"
zh_tokenizer = AutoTokenizer.from_pretrained(zh_name)
zh_model = AutoModel.from_pretrained(zh_name).to(device)
zh_model.eval()
zh_ort = ort.InferenceSession("onnx_models/zh_electra_int8.onnx", providers=["CPUExecutionProvider"])

ko_name = "monologg/koelectra-small-v3-discriminator"
ko_tokenizer = AutoTokenizer.from_pretrained(ko_name)
ko_model = AutoModel.from_pretrained(ko_name).to(device)
ko_model.eval()
ko_ort = ort.InferenceSession("onnx_models/ko_electra_int8.onnx", providers=["CPUExecutionProvider"])

class Query(BaseModel):
    sentence: str

class HybridQuery(BaseModel):
    sentence: str
    escalate: bool = False

@app.post("/parse/mecab")
def parse_mecab(query: Query):
    start = time.perf_counter()
    tokens = [word.surface for word in tagger(query.sentence)]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}

@app.post("/parse/ja_transformer")
def parse_ja_transformer(query: Query):
    start = time.perf_counter()
    with torch.no_grad():
        inputs = ja_tokenizer(query.sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
        _ = ja_model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    tokens = ja_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[1:-1]
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"tokens": tokens, "compute_ms": elapsed_ms}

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

def run_onnx_int8(session, tokenizer, text):
    inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=128)
    session.run(
        None,
        {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        },
    )
    return tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[1:-1]

@app.post("/parse/hybrid/ja")
def parse_hybrid_ja(query: HybridQuery):
    start = time.perf_counter()
    lexical_tokens = [word.surface for word in tagger(query.sentence)]
    contextual_tokens = run_onnx_int8(ja_ort, ja_tokenizer, query.sentence) if query.escalate else None
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"lexical_tokens": lexical_tokens, "escalated": query.escalate, "contextual_tokens": contextual_tokens, "compute_ms": elapsed_ms}

@app.post("/parse/hybrid/zh")
def parse_hybrid_zh(query: HybridQuery):
    start = time.perf_counter()
    lexical_tokens = jieba.lcut(query.sentence)
    contextual_tokens = run_onnx_int8(zh_ort, zh_tokenizer, query.sentence) if query.escalate else None
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"lexical_tokens": lexical_tokens, "escalated": query.escalate, "contextual_tokens": contextual_tokens, "compute_ms": elapsed_ms}

@app.post("/parse/hybrid/ko")
def parse_hybrid_ko(query: HybridQuery):
    start = time.perf_counter()
    lexical_tokens = [{"form": t.form, "tag": t.tag} for t in kiwi.tokenize(query.sentence)]
    contextual_tokens = run_onnx_int8(ko_ort, ko_tokenizer, query.sentence) if query.escalate else None
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"lexical_tokens": lexical_tokens, "escalated": query.escalate, "contextual_tokens": contextual_tokens, "compute_ms": elapsed_ms}