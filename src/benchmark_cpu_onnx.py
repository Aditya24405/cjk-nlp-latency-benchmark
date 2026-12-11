import os
import time
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, AutoModel

MODELS = {
    "JA": ("ja_sentences.csv", "izumi-lab/electra-small-japanese-discriminator"),
    "ZH": ("zh_sentences.csv", "hfl/chinese-electra-180g-small-discriminator"),
    "KO": ("ko_sentences.csv", "monologg/koelectra-small-v3-discriminator"),
}

N_SAMPLES = 1000
N_WARMUP = 20
MAX_LEN = 128
ONNX_DIR = "onnx_models"
os.makedirs(ONNX_DIR, exist_ok=True)


def load_sentences(csv_path, limit):
    df = pd.read_csv(csv_path)
    return df.iloc[:, 0].dropna().astype(str).tolist()[:limit]


def export_and_quantize(model, tokenizer, lang):
    fp32_path = os.path.join(ONNX_DIR, f"{lang.lower()}_electra_fp32.onnx")
    int8_path = os.path.join(ONNX_DIR, f"{lang.lower()}_electra_int8.onnx")

    dummy = tokenizer(
        "test",
        return_tensors="pt",
        max_length=MAX_LEN,
        truncation=True,
    )
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        fp32_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "last_hidden_state": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=14,
    )

    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=QuantType.QInt8,
    )
    return fp32_path, int8_path


def bench_pytorch_cpu(model, tokenizer, sentences):
    for s in sentences[:N_WARMUP]:
        inputs = tokenizer(s, return_tensors="pt", max_length=MAX_LEN, truncation=True)
        with torch.no_grad():
            model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    latencies = []
    for s in sentences:
        inputs = tokenizer(s, return_tensors="pt", max_length=MAX_LEN, truncation=True)
        t0 = time.perf_counter()
        with torch.no_grad():
            model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def bench_onnx_cpu(onnx_path, tokenizer, sentences):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for s in sentences[:N_WARMUP]:
        inputs = tokenizer(s, return_tensors="np", max_length=MAX_LEN, truncation=True)
        sess.run(
            None,
            {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            },
        )

    latencies = []
    for s in sentences:
        inputs = tokenizer(s, return_tensors="np", max_length=MAX_LEN, truncation=True)
        t0 = time.perf_counter()
        sess.run(
            None,
            {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            },
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def summarize(lang, runtime, latencies):
    avg_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    max_ms = float(np.max(latencies))
    tps = 1000.0 / avg_ms
    print(f"{lang} | {runtime:<18} | Avg: {avg_ms:6.2f} ms | P95: {p95_ms:6.2f} ms | Max: {max_ms:6.2f} ms | {tps:6.2f} sent/s")


def main():
    print(f"CPU Threads (PyTorch): {torch.get_num_threads()}")
    print("-" * 92)
    for lang, (csv_path, model_name) in MODELS.items():
        sentences = load_sentences(csv_path, N_SAMPLES)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()

        fp32_path, int8_path = export_and_quantize(model, tokenizer, lang)

        pt_lat = bench_pytorch_cpu(model, tokenizer, sentences)
        summarize(lang, "PyTorch FP32 (CPU)", pt_lat)

        ort_fp32_lat = bench_onnx_cpu(fp32_path, tokenizer, sentences)
        summarize(lang, "ONNX FP32 (CPU)", ort_fp32_lat)

        ort_int8_lat = bench_onnx_cpu(int8_path, tokenizer, sentences)
        summarize(lang, "ONNX INT8 (CPU)", ort_int8_lat)
        print("-" * 92)


if __name__ == "__main__":
    main()