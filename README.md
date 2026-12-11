# Context-Aware NLP Pipelines for Real-Time Language Learning: Evaluating Lightweight Transformers vs. Dictionary Parsers Across CJK Scripts

**Author:** Aditya Vashistha  
**Affiliation:** Department of Computer Science and Engineering (Data Science), IES IPS Academy, Indore, India  
**Contact:** adityavashistha24405@gmail.com  

**Co-Author:** Faizan Ahmed Khan <br>
**Affiliation:** Department of Computer Science and Engineering (Data Science), IES IPS Academy, Indore, India <br>
**Contact:** faizanahmedk09@gmail.com

[![License: MIT](https://img.shields.io/badge/License-MIT-1B365D.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-0D9488.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-0F766E.svg)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8_CPU-B45309.svg)](https://onnxruntime.ai/)

---

## Overview

Spaced Repetition Software (SRS) and Computer-Assisted Language Learning (CALL) platforms for Chinese, Japanese, and Korean (CJK) rely heavily on dictionary-based morphological analyzers and word segmenters (**MeCab**, **Jieba**, and **Kiwi**) for sub-millisecond local speed, while avoiding lightweight neural transformers (**ELECTRA-Small** family) due to assumptions around inference latency and dedicated GPU costs.

This repository provides the code, benchmark suites, 300-DPI figures, and journal manuscript (`paper/CJK_NLP_Pipeline_Research_Manuscript_v3.docx`) for a cross-lingual systems study across **76,998 unique sentences** (**25,666 per language**) drawn from sanitized Japanese Anki spaced repetition decks and length-matched Chinese and Korean **OPUS-100** corpora, evaluated on an **Intel Core i7-13650HX** CPU (14 threads) and **NVIDIA GeForce RTX 4060** Laptop GPU (8 GB VRAM).

---

## Key Contributions & Empirical Highlights

* **HTTP Overhead Collapses the Latency Gap:** Isolated PyTorch CUDA transformer inference (`7.78–9.13 ms`) is **51.0x–394.8x** slower than traditional local parsers (`0.02–0.18 ms`), but fixed TCP/HTTP and JSON serialization overhead in FastAPI compresses the end-to-end API gap to **3.35x–5.46x** (P95: **14.31–17.31 ms**, well below the **100 ms** HCI threshold).
* **CPU ONNX INT8 Beats GPU at Batch Size 1:** Dynamic INT8 quantization via ONNX Runtime on CPU delivers **1.24–1.91 ms** per sentence (**522.38–803.46 sent/s**)—**4.07x to 7.36x faster** than PyTorch CUDA GPU execution—removing the need for GPU servers for single-sentence interactive queries.
* **Representational Fidelity Across Scripts:** Across `1,000` sentences per language, FP32-vs-INT8 hidden-state mean cosine similarity reaches **0.999389** (JA, MAE `0.001085`) and **0.991874** (KO, MAE `0.047107`), with **0.947707** (ZH, MAE `0.130673`).
* **10-User Concurrency Compliance:** On a single Uvicorn worker (`0` HTTP errors), all six CJK endpoints stay below **100 ms P95** up to **10 concurrent users** before shared HTTP queueing saturation sets in between 10 and 25 users.
* **Sub-6 ms Two-Tier CPU Hybrid Pipeline:** Pairing deterministic dictionary tokenization (Tier 1) with conditional ONNX INT8 ELECTRA-Small escalation (Tier 2) keeps end-to-end latency at **3.97–4.68 ms** average (**5.32–5.58 ms P95**) even at **100% neural escalation**.

![Two-Tier CPU-Only Hybrid CJK NLP Pipeline](paper/figures/fig1_system_architecture.png)

---

## Benchmark Results

### 1. Hardware & Runtime Ablation and INT8 Quantization Fidelity ($N = 1,000$)

| Language | PyTorch CUDA (GPU) Avg | PyTorch FP32 (CPU) Avg / P95 | ONNX FP32 (CPU) Avg / P95 | ONNX INT8 (CPU) Avg / P95 | INT8 Throughput | INT8 vs. GPU Speedup | Mean CosSim (FP32 vs. INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Japanese (JA)** | `7.78 ms` | `11.81 / 16.09 ms` | `2.74 / 3.18 ms` | **`1.91 / 2.05 ms`** | **`522.38 sent/s`** | **`4.07x faster`** | **`0.999389`** |
| **Chinese (ZH)** | `7.98 ms` | `10.72 / 13.29 ms` | `2.46 / 4.23 ms` | **`1.49 / 2.88 ms`** | **`669.30 sent/s`** | **`5.36x faster`** | `0.947707` |
| **Korean (KO)** | `9.13 ms` | `10.64 / 12.13 ms` | `2.25 / 3.17 ms` | **`1.24 / 1.93 ms`** | **`803.46 sent/s`** | **`7.36x faster`** | **`0.991874`** |

![Latency-Gap Collapse](paper/figures/fig2_latency_gap_collapse.png)

![CPU ONNX Quantization and Representational Fidelity](paper/figures/fig3_cpu_onnx_quantization.png)

### 2. Multi-User Concurrency Scaling (Single Uvicorn Worker, 0 Errors)

| Endpoint | 1 User (Avg / P95 / RPS) | 5 Users (Avg / P95 / RPS) | 10 Users (Avg / P95 / RPS) | 25 Users (Avg / P95 / RPS) | 50 Users (Avg / P95 / RPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **JA_MeCab** | `2.64 / 3.67 / 378.9` | `10.52 / 19.25 / 442.4` | **`20.97 / 53.39 / 410.9`** | `84.64 / 251.70 / 268.3` | `175.17 / 554.29 / 253.0` |
| **JA_ELECTRA** | `17.74 / 21.46 / 56.4` | `39.83 / 52.45 / 124.6` | **`79.50 / 90.53 / 124.1`** | `641.66* / 1972.71* / 37.4` | `419.85 / 483.38 / 117.6` |
| **ZH_Jieba** | `2.40 / 2.87 / 416.9` | `8.92 / 16.08 / 522.6` | **`21.94 / 53.86 / 386.9`** | `90.91 / 290.00 / 253.6` | `181.08 / 557.56 / 248.2` |
| **ZH_ELECTRA** | `15.54 / 19.43 / 64.3` | `37.15 / 42.93 / 132.4` | **`76.52 / 93.48 / 129.1`** | `191.29 / 217.96 / 128.9` | `393.26 / 465.81 / 125.5` |
| **KO_Kiwi** | `2.70 / 3.51 / 370.5` | `9.35 / 16.37 / 499.1` | **`21.89 / 62.40 / 393.5`** | `86.70 / 293.16 / 261.1` | `182.52 / 541.62 / 242.3` |
| **KO_KoELECTRA** | `15.80 / 18.99 / 63.3` | `39.01 / 50.78 / 125.9` | **`77.96 / 88.82 / 126.8`** | `195.32 / 252.50 / 126.2` | `415.82 / 530.15 / 118.6` |

*\*Transient OS/GPU scheduling spike during the 25-user Japanese transformer run.*

### 3. Two-Tier CPU Hybrid Pipeline Escalation Sweep ($N = 200$ requests/language)

| Endpoint | 0% Escalation (Avg / P95) | 25% Escalation (Avg / P95) | 50% Escalation (Avg / P95) | 75% Escalation (Avg / P95) | 100% Escalation (Avg / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **JA_Hybrid** | `1.57 / 2.59 ms` | `2.61 / 5.34 ms` | `3.32 / 5.16 ms` | `4.06 / 5.35 ms` | **`4.68 / 5.53 ms`** |
| **ZH_Hybrid** | `3.49* / 19.31* ms` | `2.33 / 4.59 ms` | `2.91 / 4.78 ms` | `3.67 / 5.69 ms` | **`3.97 / 5.32 ms`** |
| **KO_Hybrid** | `1.76 / 2.47 ms` | `2.61 / 4.85 ms` | `3.08 / 5.00 ms` | `3.69 / 5.64 ms` | **`4.00 / 5.58 ms`** |

*\*Brief cold-cache/OS jitter at the start of the 0% Chinese sweep.*

![Concurrency Saturation and Hybrid Escalation](paper/figures/fig4_concurrency_and_hybrid.png)

---

## Repository Structure

```text
cjk-nlp-latency-benchmark/
├── paper/
│   ├── CJK_NLP_Pipeline_Research_Manuscript_v3.docx
│   └── figures/
│       ├── fig1_system_architecture.png
│       ├── fig2_latency_gap_collapse.png
│       ├── fig3_cpu_onnx_quantization.png
│       └── fig4_concurrency_and_hybrid.png
├── src/
│   ├── app_cjk.py
│   ├── benchmark_cpu_onnx.py
│   ├── benchmark_quantization_fidelity.py
│   ├── benchmark_concurrency.py
│   └── benchmark_hybrid.py
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## Hardware & Environment
- **CPU:** Intel Core i7-13650HX
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **RAM:** 24 GB DDR5
- **Software:** Windows 11, Python 3.10, PyTorch (CUDA), Hugging Face `transformers==4.48.3`, FastAPI, Uvicorn


  

