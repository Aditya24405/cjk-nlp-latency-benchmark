import pandas as pd
import re
import os

folder_path = r"D:\Coding\Research language"

def clean_sentence(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\[sound:[^\]]+\]', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    return text.strip()

records = []

files_to_process = {
    "Core 2k_6k Optimized Japanese Vocabulary with Sound Part 01.txt": (8, 11),
    "Japanese Core Vocab.txt": (9, 10),
    "JPDB 30k.txt": (6, None)
}

for filename, cols in files_to_process.items():
    filepath = os.path.join(folder_path, filename)
    
    if os.path.exists(filepath):
        print(f"Found and processing: {filename}...")
        # Added comment='#' to ignore Anki metadata headers
        df = pd.read_csv(filepath, sep="\t", header=None, comment='#', on_bad_lines="skip")
        for _, row in df.iterrows():
            jp_idx, en_idx = cols
            jp = clean_sentence(row[jp_idx]) if len(row) > jp_idx else ""
            en = clean_sentence(row[en_idx]) if en_idx is not None and len(row) > en_idx else ""
            if jp:
                records.append({"source": filename, "sentence": jp, "translation": en})
    else:
        print(f"Missing (skipping): {filename}")

master_df = pd.DataFrame(records)

if not master_df.empty:
    master_df = master_df.drop_duplicates(subset=["sentence"])
    master_df = master_df[master_df["sentence"].str.len() > 1]
    master_df.to_csv(os.path.join(folder_path, "master_sentences.csv"), index=False, encoding="utf-8-sig")
    print(f"\nSuccess! Total cleaned sentences extracted: {len(master_df)}")
else:
    print("\nFailure: No data extracted.")