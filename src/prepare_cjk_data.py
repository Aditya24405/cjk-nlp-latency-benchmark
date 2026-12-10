import os
import pandas as pd
from datasets import load_dataset

folder_path = r"D:\Coding\Research language"
target_count = 25666

def fetch_and_save(config_name, lang_key, output_filename):
    print(f"Downloading {config_name}...")
    ds = load_dataset("Helsinki-NLP/opus-100", config_name, split="train", streaming=True)
    seen = set()
    sentences = []
    for row in ds:
        text = row["translation"][lang_key].strip()
        if 4 <= len(text) <= 80 and text not in seen:
            seen.add(text)
            sentences.append(text)
        if len(sentences) >= target_count:
            break
    out_path = os.path.join(folder_path, output_filename)
    pd.DataFrame({"sentence": sentences}).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(sentences)} unique sentences to {output_filename}")

fetch_and_save("en-zh", "zh", "zh_sentences.csv")
fetch_and_save("en-ko", "ko", "ko_sentences.csv")