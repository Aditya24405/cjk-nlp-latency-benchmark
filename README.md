# Context-Aware NLP Pipelines for Real-Time Language Learning: Evaluating Lightweight Transformers vs. Dictionary Parsers Across CJK Scripts

**Author:** Aditya Vashistha  
**Affiliation:** Department of Computer Science and Engineering (Data Science), IES IPS Academy, Indore, India  
**Contact:** adityavashistha24405@gmail.com  

## Overview
This repository contains the benchmarking code, FastAPI deployment harness, figures, and manuscript for our cross-lingual systems study evaluating traditional dictionary/statistical parsers (**MeCab**, **Jieba**, **Kiwi**) against GPU-accelerated **ELECTRA-Small** transformers across **76,998 unique CJK sentences** (25,666 per language).

### Key Findings
- **Latency-Gap Collapse:** While isolated neural inference is **51.0x–394.8x** slower than traditional parsers in memory, fixed HTTP transport and JSON serialization overhead (~1.35–3.59 ms) compress the end-to-end FastAPI gap to **3.35x** (JA), **5.46x** (ZH), and **4.87x** (KO).
- **Real-Time HCI Compliance:** Across all three languages, 95th-percentile transformer API latencies remained between **14.31 ms and 17.31 ms**—more than **5.7x faster** than the 100 ms threshold for instantaneous user feedback (Nielsen, 1993).

## Benchmark Summary

| Language | Parser / Model | Local Avg (ms) | Raw Gap | FastAPI Avg (ms) | FastAPI P95 (ms) | API Gap (Avg) |
|---|---|---|---|---|---|---|
| Japanese (JA) | MeCab (`unidic-lite`) | 0.0197 | — | 3.10 | 5.33 | — |
| Japanese (JA) | `izumi-lab/electra-small-japanese-discriminator` | 7.7774 | 394.8x | 10.38 | 15.59 | **3.35x** |
| Chinese (ZH) | Jieba (`0.42.1`) | 0.0451 | — | 2.12 | 2.92 | — |
| Chinese (ZH) | `hfl/chinese-electra-180g-small-discriminator` | 7.9803 | 176.9x | 11.57 | 17.31 | **5.46x** |
| Korean (KO) | Kiwi (`kiwipiepy 0.25.1`) | 0.1792 | — | 2.15 | 2.80 | — |
| Korean (KO) | `monologg/koelectra-small-v3-discriminator` | 9.1312 | 51.0x | 10.48 | 14.31 | **4.87x** |

![Latency-Gap Collapse](paper/figures/fig1_latency_gap_collapse.png)
![FastAPI HCI Budget](paper/figures/fig2_fastapi_hci_budget.png)

## Hardware & Environment
- **CPU:** Intel Core i7-13650HX
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **RAM:** 24 GB DDR5
- **Software:** Windows 11, Python 3.10, PyTorch (CUDA), Hugging Face `transformers==4.48.3`, FastAPI, Uvicorn

## Reproduction Steps
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
