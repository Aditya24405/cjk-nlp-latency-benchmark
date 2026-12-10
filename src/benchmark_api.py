import time
import statistics
import requests
import pandas as pd

df = pd.read_csv(r"D:\Coding\Research language\master_sentences.csv")
sentences = df["sentence"].dropna().astype(str).tolist()[:200]

def test_endpoint(url, label):
    latencies = []
    requests.post(url, json={"sentence": sentences[0]})
    for s in sentences:
        start = time.perf_counter()
        resp = requests.post(url, json={"sentence": s})
        resp.raise_for_status()
        latencies.append((time.perf_counter() - start) * 1000)
    latencies.sort()
    avg_ms = statistics.mean(latencies)
    p95_ms = latencies[int(len(latencies) * 0.95)]
    max_ms = max(latencies)
    print(f"{label} -> Avg: {avg_ms:.2f} ms | P95: {p95_ms:.2f} ms | Max: {max_ms:.2f} ms")

test_endpoint("http://127.0.0.1:8000/parse/mecab", "MeCab API")
test_endpoint("http://127.0.0.1:8000/parse/transformer", "Transformer API")