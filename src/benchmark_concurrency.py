import asyncio
import time
import numpy as np
import pandas as pd
import httpx

BASE_URL = "http://127.0.0.1:8000"
CONCURRENCY_LEVELS = [1, 5, 10, 25, 50]
REQUESTS_PER_USER = 20

ENDPOINTS = {
    "JA_MeCab": ("ja_sentences.csv", "/parse/mecab"),
    "JA_ELECTRA": ("ja_sentences.csv", "/parse/ja_transformer"),
    "ZH_Jieba": ("zh_sentences.csv", "/parse/jieba"),
    "ZH_ELECTRA": ("zh_sentences.csv", "/parse/zh_transformer"),
    "KO_Kiwi": ("ko_sentences.csv", "/parse/kiwi"),
    "KO_KoELECTRA": ("ko_sentences.csv", "/parse/ko_transformer"),
}


def load_sentences(csv_path, count):
    df = pd.read_csv(csv_path)
    return df.iloc[:, 0].dropna().astype(str).tolist()[:count]


async def worker(client, url, sentences, latencies, errors):
    for text in sentences:
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, json={"sentence": text})
            if resp.status_code == 200:
                latencies.append((time.perf_counter() - t0) * 1000.0)
            else:
                errors.append(resp.status_code)
        except Exception:
            errors.append(-1)


async def run_load_test(url, sentences, concurrency):
    latencies = []
    errors = []
    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(30.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        await client.post(url, json={"sentence": sentences[0]})
        t_start = time.perf_counter()
        tasks = [
            worker(client, url, sentences[:REQUESTS_PER_USER], latencies, errors)
            for _ in range(concurrency)
        ]
        await asyncio.gather(*tasks)
        total_time = time.perf_counter() - t_start

    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    max_ms = float(np.max(latencies)) if latencies else 0.0
    rps = len(latencies) / total_time if total_time > 0 else 0.0
    return avg_ms, p95_ms, max_ms, rps, len(errors)


async def main():
    header = f"{'Endpoint':<14} | {'Users':>5} | {'Avg (ms)':>8} | {'P95 (ms)':>8} | {'Max (ms)':>8} | {'Req/s':>8} | {'Err':>3}"
    print(header)
    print("-" * len(header))

    for name, (csv_path, route) in ENDPOINTS.items():
        sentences = load_sentences(csv_path, REQUESTS_PER_USER + 5)
        url = f"{BASE_URL}{route}"
        for users in CONCURRENCY_LEVELS:
            avg_ms, p95_ms, max_ms, rps, err = await run_load_test(url, sentences, users)
            print(f"{name:<14} | {users:>5} | {avg_ms:8.2f} | {p95_ms:8.2f} | {max_ms:8.2f} | {rps:8.2f} | {err:>3}")
        print("-" * len(header))


if __name__ == "__main__":
    asyncio.run(main())