# Gemma 4 31B LoRA Fine-Tuning — Results & Latency Analytics
**Date:** 2026-11-13  
**Adapter:** `/storage/ice1/9/2/stanaz3/gemma_finetuned/gemma4_lora_20261030_054006`  
**Test set:** hard (N=27)
**Pipeline:** Page-by-Page Decomposition | `<turn|>` Termination Active

## Summary

| Metric | Zero-Shot | Fine-Tuned | Δ |
|--------|-----------|------------|---|
| Median CER | 55.25% | 44.42% | -10.83pp |
| Mean CER   | 59.58% | 45.31% | -14.27pp |
| CER ≤ 10%  | — | 0.0% | — |
| CER ≤ 20%  | — | 7.4% | — |
| Mean Latency / Letter | — | 110.1 s | — |
| Median Latency / Letter | — | 96.1 s | — |
| Throughput / Page | — | 30.6 s/page | — |
| Total Inference Duration | — | 49.5 min | — |

## Per-Letter Results & Runtime (sorted by FT CER)

| Letter | Base CER | FT CER | Δ (pp) | Pages | Latency (s) | s / page |
|--------|----------|--------|--------|-------|-------------|----------|
| letter_058 | 42.0% | 16.3% | -25.6pp | 4 | 275.7s | 68.9s |
| letter_073 | 57.2% | 18.2% | -39.0pp | 4 | 223.7s | 55.9s |
| letter_017 | 27.2% | 20.3% | -6.8pp | 3 | 66.1s | 22.0s |
| letter_039 | 26.6% | 24.7% | -1.9pp | 8 | 192.1s | 24.0s |
| letter_051 | 68.2% | 25.5% | -42.8pp | 5 | 83.8s | 16.8s |
| letter_023 | 31.5% | 25.8% | -5.7pp | 4 | 60.5s | 15.1s |
| letter_085 | 24.1% | 27.6% | +3.5pp | 4 | 144.1s | 36.0s |
| letter_040 | 29.6% | 28.8% | -0.8pp | 6 | 157.1s | 26.2s |
| letter_037 | 40.0% | 31.1% | -8.9pp | 3 | 92.9s | 31.0s |
| letter_062 | 34.1% | 31.2% | -3.0pp | 4 | 159.6s | 39.9s |
| letter_070 | 109.7% | 31.8% | -77.9pp | 2 | 59.5s | 29.7s |
| letter_001 | 40.8% | 34.0% | -6.8pp | 4 | 155.1s | 38.8s |
| letter_009 | 43.2% | 43.2% | +0.0pp | 2 | 40.4s | 20.2s |
| letter_038 | 81.5% | 44.4% | -37.0pp | 4 | 125.3s | 31.3s |
| letter_041 | 92.6% | 45.5% | -47.0pp | 3 | 103.6s | 34.5s |
| letter_046 | 53.6% | 50.2% | -3.3pp | 2 | 46.7s | 23.4s |
| letter_066 | 33.2% | 52.8% | +19.7pp | 4 | 84.3s | 21.1s |
| letter_031 | 73.6% | 53.7% | -19.9pp | 5 | 96.1s | 19.2s |
| letter_025 | 55.2% | 54.3% | -1.0pp | 2 | 103.6s | 51.8s |
| letter_026 | 56.0% | 61.2% | +5.2pp | 2 | 108.4s | 54.2s |
| letter_032 | 112.4% | 61.2% | -51.2pp | 2 | 43.8s | 21.9s |
| letter_002 | 63.9% | 67.8% | +3.9pp | 3 | 89.6s | 29.9s |
| letter_080 | 38.1% | 68.0% | +29.9pp | 4 | 74.1s | 18.5s |
| letter_024 | 73.7% | 68.7% | -5.1pp | 2 | 121.8s | 60.9s |
| letter_086 | 71.0% | 73.8% | +2.8pp | 2 | 22.9s | 11.5s |
| letter_028 | 119.8% | 74.0% | -45.9pp | 5 | 29.2s | 5.8s |
| letter_022 | 110.0% | 89.4% | -20.6pp | 4 | 212.2s | 53.1s |
