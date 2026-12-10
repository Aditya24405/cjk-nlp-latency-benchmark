import time
import pandas as pd
import fugashi

df = pd.read_csv(r"D:\Coding\Research language\master_sentences.csv")
sentences = df["sentence"].dropna().astype(str).tolist()

tagger = fugashi.Tagger()

total_tokens = 0
start_time = time.perf_counter()

for sentence in sentences:
    tokens = tagger(sentence)
    total_tokens += len(tokens)

end_time = time.perf_counter()

total_seconds = end_time - start_time
avg_latency_ms = (total_seconds / len(sentences)) * 1000
throughput = len(sentences) / total_seconds
avg_tokens = total_tokens / len(sentences)

print(f"Total Sentences: {len(sentences)}")
print(f"Total Time: {total_seconds:.4f} seconds")
print(f"Average Latency: {avg_latency_ms:.4f} ms/sentence")
print(f"Throughput: {throughput:.2f} sentences/sec")
print(f"Average Tokens/Sentence: {avg_tokens:.2f}")