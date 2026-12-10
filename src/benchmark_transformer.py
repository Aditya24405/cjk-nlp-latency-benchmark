import time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "izumi-lab/electra-small-japanese-discriminator"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()

df = pd.read_csv(r"D:\Coding\Research language\master_sentences.csv")
sentences = df["sentence"].dropna().astype(str).tolist()[:1000]

total_tokens = 0
with torch.no_grad():
    warmup = tokenizer(sentences[0], return_tensors="pt").to(device)
    _ = model(**warmup)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
        outputs = model(**inputs)
        total_tokens += inputs["input_ids"].shape[1] - 2

    if device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()

total_seconds = end_time - start_time
avg_latency_ms = (total_seconds / len(sentences)) * 1000
throughput = len(sentences) / total_seconds
avg_tokens = total_tokens / len(sentences)

print(f"Device Used: {device}")
print(f"Total Sentences Tested: {len(sentences)}")
print(f"Total Time: {total_seconds:.4f} seconds")
print(f"Average Latency: {avg_latency_ms:.4f} ms/sentence")
print(f"Throughput: {throughput:.2f} sentences/sec")
print(f"Average Tokens/Sentence: {avg_tokens:.2f}")