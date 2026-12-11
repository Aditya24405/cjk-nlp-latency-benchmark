import os
import numpy as np
import pandas as pd
import onnxruntime as ort
from transformers import AutoTokenizer

MODELS = {
    "JA": ("ja_sentences.csv", "izumi-lab/electra-small-japanese-discriminator"),
    "ZH": ("zh_sentences.csv", "hfl/chinese-electra-180g-small-discriminator"),
    "KO": ("ko_sentences.csv", "monologg/koelectra-small-v3-discriminator"),
}

N_SAMPLES = 1000
MAX_LEN = 128
ONNX_DIR = "onnx_models"


def load_sentences(csv_path, limit):
    df = pd.read_csv(csv_path)
    return df.iloc[:, 0].dropna().astype(str).tolist()[:limit]


def cosine_sim(a, b):
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def main():
    header = f"{'Lang':<6} | {'Mean CosSim':>11} | {'P05 CosSim':>10} | {'Min CosSim':>10} | {'Mean MAE':>10}"
    print(header)
    print("-" * len(header))

    for lang, (csv_path, model_name) in MODELS.items():
        sentences = load_sentences(csv_path, N_SAMPLES)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        fp32_path = os.path.join(ONNX_DIR, f"{lang.lower()}_electra_fp32.onnx")
        int8_path = os.path.join(ONNX_DIR, f"{lang.lower()}_electra_int8.onnx")

        sess_fp32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
        sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

        sims = []
        maes = []
        for s in sentences:
            inputs = tokenizer(s, return_tensors="np", max_length=MAX_LEN, truncation=True)
            feed = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            out_fp32 = sess_fp32.run(None, feed)[0]
            out_int8 = sess_int8.run(None, feed)[0]

            sims.append(cosine_sim(out_fp32, out_int8))
            maes.append(float(np.mean(np.abs(out_fp32 - out_int8))))

        mean_sim = float(np.mean(sims))
        p05_sim = float(np.percentile(sims, 5))
        min_sim = float(np.min(sims))
        mean_mae = float(np.mean(maes))
        print(f"{lang:<6} | {mean_sim:11.6f} | {p05_sim:10.6f} | {min_sim:10.6f} | {mean_mae:10.6f}")


if __name__ == "__main__":
    main()