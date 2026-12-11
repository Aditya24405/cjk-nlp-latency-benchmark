import time
import numpy as np
import pandas as pd
import requests

BASE_URL = "http://127.0.0.1:8000"
ESCALATION_RATES = [0.0, 0.25, 0.50, 0.75, 1.0]
N_REQUESTS = 200

LANGS = {
    "JA_Hybrid": ("ja_sentences.csv", "/parse/hybrid/ja"),
    "ZH_Hybrid": ("zh_sentences.csv", "/parse/hybrid/zh"),
    "KO_Hybrid": ("ko_sentences.csv", "/parse/hybrid/ko"),
}


def load_sentences(csv_path, count):
    df = pd.read_csv(csv_path)
    return df.iloc[:, 0].dropna().astype(str).tolist()[:count]


def main():
    header = f"{'Endpoint':<12} | {'Escalate %':>10} | {'Avg (ms)':>8} | {'P95 (ms)':>8} | {'Max (ms)':>8}"
    print(header)
    print("-" * len(header))

    session = requests.Session()
    for name, (csv_path, route) in LANGS.items():
        sentences = load_sentences(csv_path, N_REQUESTS)
        url = f"{BASE_URL}{route}"
        session.post(url, json={"sentence": sentences[0], "escalate": True})

        for rate in ESCALATION_RATES:
            latencies = []
            step = int(round(1.0 / rate)) if rate > 0 else 0
            for idx, text in enumerate(sentences):
                if rate == 0.0:
                    esc = False
                elif rate == 1.0:
                    esc = True
                elif rate == 0.75:
                    esc = (idx % 4 != 0)
                else:
                    esc = (idx % step == 0)

                t0 = time.perf_counter()
                resp = session.post(url, json={"sentence": text, "escalate": esc})
                resp.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000.0)

            avg_ms = float(np.mean(latencies))
            p95_ms = float(np.percentile(latencies, 95))
            max_ms = float(np.max(latencies))
            print(f"{name:<12} | {int(rate * 100):>9}% | {avg_ms:8.2f} | {p95_ms:8.2f} | {max_ms:8.2f}")
        print("-" * len(header))


if __name__ == "__main__":
    main()