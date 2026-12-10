import time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

zh_sentences = pd.read_csv(r"D:\Coding\Research language\zh_sentences.csv")["sentence"].dropna().astype(str).tolist()
ko_sentences = pd.read_csv(r"D:\Coding\Research language\ko_sentences.csv")["sentence"].dropna().astype(str).tolist()

def bench_transformer(model_name, sentences, label):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    subset = sentences[:1000]
    total_tokens = 0
    with torch.no_grad():
        warmup = tokenizer(subset[0], return_tensors="pt").to(device)
        _ = model(**warmup)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for s in subset:
            inputs = tokenizer(s, return_tensors="pt", truncation=True, max_length=128).to(device)
            _ = model(**inputs)
            total_tokens += inputs["input_ids"].shape[1] - 2
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
    sec = end - start
    print(f"{label} ({device}) -> Total: {sec:.4f}s | Avg: {(sec/len(subset))*1000:.4f} ms | Throughput: {len(subset)/sec:.2f} sent/s | Avg Tokens: {total_tokens/len(subset):.2f}")

bench_transformer("hfl/chinese-electra-180g-small-discriminator", zh_sentences, "ELECTRA-Small (ZH)")
bench_transformer("monologg/koelectra-small-v3-discriminator", ko_sentences, "KoELECTRA-Small (KO)")