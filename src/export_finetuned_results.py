#!/usr/bin/env python3
"""
Export fine-tuning evaluation results to a dated results folder with:
- JSON summary
- Excel workbook (base vs. fine-tuned comparison)
- PNG comparison chart
- Markdown QA report

Usage: python export_finetuned_results.py --eval-json /path/to/finetuned_eval_YYYY-MM-DD.json
"""
import os, json, argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", required=True)
    args = parser.parse_args()

    with open(args.eval_json) as f:
        data = json.load(f)

    ts = datetime.now().strftime("%Y-%m-%d")
    out_dir = Path(f"/storage/ice1/9/2/stanaz3/historical_ocr_results_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    records = data["records"]
    df = pd.DataFrame(records)
    df["cer_delta_pct"] = df["cer_delta"] * 100

    # Excel
    xlsx_path = out_dir / f"finetuned_comparison_{ts}.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Per-Letter Results", index=False)
        # Summary sheet
        summary_rows = [
            ("Metric", "Base Zero-Shot", "Fine-Tuned", "Δ"),
            ("Median CER", f"{data['base_median_cer']:.2%}", f"{data['ft_median_cer']:.2%}",
             f"{(data['ft_median_cer'] - data['base_median_cer'])*100:+.2f}pp"),
            ("Mean CER", f"{data['base_mean_cer']:.2%}", f"{data['ft_mean_cer']:.2%}",
             f"{(data['ft_mean_cer'] - data['base_mean_cer'])*100:+.2f}pp"),
            ("CER ≤ 10%", "", f"{data['ft_le10_pct']}%", ""),
            ("CER ≤ 20%", "", f"{data['ft_le20_pct']}%", ""),
            ("Mean Latency / Letter", "", f"{data.get('mean_letter_latency_s', 'N/A')} s", ""),
            ("Median Latency / Letter", "", f"{data.get('median_letter_latency_s', 'N/A')} s", ""),
            ("Throughput / Page", "", f"{data.get('mean_page_latency_s', 'N/A')} s/page", ""),
            ("Total Inference Duration", "", f"{data.get('total_inference_time_s', 0)/60:.1f} min", ""),
        ]
        pd.DataFrame(summary_rows[1:], columns=summary_rows[0]).to_excel(
            writer, sheet_name="Summary", index=False)
    print(f"Excel → {xlsx_path}")

    # Bar chart: base vs fine-tuned CER per letter
    df_sorted = df.dropna(subset=["ft_cer","base_cer"]).sort_values("base_cer")
    fig, axes = plt.subplots(3, 1, figsize=(16, 14))
    fig.suptitle("Gemma 4 31B: Zero-Shot vs. LoRA Fine-Tuned Benchmark & Latency Analytics", fontsize=14, fontweight="bold")

    x = np.arange(len(df_sorted))
    w = 0.4
    ax = axes[0]
    ax.bar(x - w/2, df_sorted["base_cer"]*100, w, label="Zero-Shot", color="#ef4444", alpha=0.8)
    ax.bar(x + w/2, df_sorted["ft_cer"]*100, w, label="Fine-Tuned", color="#22c55e", alpha=0.8)
    ax.axhline(10, color="black", linestyle="--", linewidth=1, label="10% CER target")
    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted["letter_id"].str.replace("letter_",""), rotation=90, fontsize=7)
    ax.set_ylabel("CER (%)")
    ax.set_title(f"Per-Letter CER (N={len(df_sorted)})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    delta = df_sorted["cer_delta_pct"]
    colors = ["#22c55e" if d < 0 else "#ef4444" for d in delta]
    ax2.bar(x, delta, color=colors, alpha=0.8)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_sorted["letter_id"].str.replace("letter_",""), rotation=90, fontsize=7)
    ax2.set_ylabel("CER Δ (pp)")
    ax2.set_title("Fine-Tuned vs. Base CER Improvement (green=better)")
    ax2.grid(axis="y", alpha=0.3)

    ax3 = axes[2]
    latencies = df_sorted["ft_latency_s"] if "ft_latency_s" in df_sorted.columns else np.zeros(len(df_sorted))
    ax3.bar(x, latencies, color="#3b82f6", alpha=0.8, label="Inference Time (s)")
    if "sec_per_page" in df_sorted.columns:
        ax3.plot(x, df_sorted["sec_per_page"], color="#f59e0b", marker="o", linewidth=1.5, label="Seconds / Page")
    ax3.set_xticks(x)
    ax3.set_xticklabels(df_sorted["letter_id"].str.replace("letter_",""), rotation=90, fontsize=7)
    ax3.set_ylabel("Time (seconds)")
    ax3.set_title("Per-Letter Inference Latency & Page Processing Speed")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart_path = out_dir / f"finetuned_comparison_{ts}.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Chart → {chart_path}")

    # Markdown report 
    md = f"""# Gemma 4 31B LoRA Fine-Tuning — Results & Latency Analytics
**Date:** {ts}  
**Adapter:** `{data['adapter']}`  
**Test set:** {data['test_set']} (N={data['n_evaluated']})
**Pipeline:** Page-by-Page Decomposition | `<turn|>` Termination Active

## Summary

| Metric | Zero-Shot | Fine-Tuned | Δ |
|--------|-----------|------------|---|
| Median CER | {data['base_median_cer']:.2%} | {data['ft_median_cer']:.2%} | {(data['ft_median_cer']-data['base_median_cer'])*100:+.2f}pp |
| Mean CER   | {data['base_mean_cer']:.2%} | {data['ft_mean_cer']:.2%} | {(data['ft_mean_cer']-data['base_mean_cer'])*100:+.2f}pp |
| CER ≤ 10%  | — | {data['ft_le10_pct']}% | — |
| CER ≤ 20%  | — | {data['ft_le20_pct']}% | — |
| Mean Latency / Letter | — | {data.get('mean_letter_latency_s', 'N/A')} s | — |
| Median Latency / Letter | — | {data.get('median_letter_latency_s', 'N/A')} s | — |
| Throughput / Page | — | {data.get('mean_page_latency_s', 'N/A')} s/page | — |
| Total Inference Duration | — | {data.get('total_inference_time_s', 0)/60:.1f} min | — |

## Per-Letter Results & Runtime (sorted by FT CER)

| Letter | Base CER | FT CER | Δ (pp) | Pages | Latency (s) | s / page |
|--------|----------|--------|--------|-------|-------------|----------|
"""
    for r in sorted(records, key=lambda x: (x['ft_cer'] or 9)):
        b  = f"{r['base_cer']:.1%}" if r["base_cer"] is not None else "—"
        ft = f"{r['ft_cer']:.1%}" if r["ft_cer"] is not None else "—"
        d  = f"{r['cer_delta']*100:+.1f}pp" if r["cer_delta"] is not None else "—"
        pg = r.get("page_count", "—")
        lat = f"{r.get('ft_latency_s', '—')}s"
        s_pg = f"{r.get('sec_per_page', '—')}s"
        md += f"| {r['letter_id']} | {b} | {ft} | {d} | {pg} | {lat} | {s_pg} |\n"

    md_path = out_dir / f"finetuned_qa_report_{ts}.md"
    md_path.write_text(md)
    print(f"Report → {md_path}")

    # Create/update zip (ONLY stats & metrics, exclude raw transcriptions)
    import zipfile
    zip_path = Path(f"/storage/ice1/9/2/stanaz3/historical_ocr_results_{ts}.zip")
    metric_exts = {".xlsx", ".png", ".md", ".json"}
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in metric_exts and not f.name.endswith("_pred.txt"):
                zf.write(f, f.relative_to(out_dir.parent))
    print(f"Zip → {zip_path}")

if __name__ == "__main__":
    main()

