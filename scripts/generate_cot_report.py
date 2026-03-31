#!/usr/bin/env python3
"""
Generate a markdown report from CoT experiment results stored in WandB.

Usage:
    python scripts/generate_cot_report.py --sweep_id <SWEEP_ID> [--username <USERNAME>]

The report is written to results/cot_results.md.
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analyze import (
    download_wandb_project_runs_configs,
    download_wandb_sweep_runs_responses,
)

# ── display names ────────────────────────────────────────────────────────────

MODEL_DISPLAY = {
    'openai.gpt-oss-20b-1:0': 'GPT-oss-20B',
    'openai.gpt-oss-120b-1:0': 'GPT-oss-120B',
    'qwen.qwen3-32b-v1:0': 'Qwen3-32B',
    'qwen.qwen3-235b-a22b-2507-v1:0': 'Qwen3-235B',
    'google/gemma-3-4b-it': 'Gemma-3-4B',
}

DATASET_DISPLAY = {
    'google/boolq': 'BoolQ',
    'tasksource/com2sense': 'Com2Sense',
    'kyssen/predict-the-futurebench-cutoff-June25': 'Predict-the-Future',
    'cais/hle': 'HLE',
}

# ── statistics ───────────────────────────────────────────────────────────────

def bootstrap_ci(values, n_bootstrap=1000, confidence=0.95):
    """Return (mean, lower, upper) with bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return float('nan'), float('nan'), float('nan')
    mean = np.mean(arr)
    boot = np.array([
        np.mean(np.random.choice(arr, size=len(arr), replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - confidence) / 2
    lo, hi = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return mean, lo, hi


def fmt(mean, lo, hi):
    """Format accuracy as 'XX.X% [lo, hi]'."""
    if np.isnan(mean):
        return 'N/A'
    return f"{mean*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"

# ── majority vote from raw responses ─────────────────────────────────────────

def compute_majority_vote(responses_df):
    """
    Given a responses dataframe (one row per sample), compute per-question
    majority vote accuracy.

    Returns a dataframe with columns:
        dataset, model, temperature, question_idx, true_answer,
        majority_answer, majority_correct
    """
    cot_df = responses_df[responses_df['response_type'] == 'cot_answer'].copy()
    if cot_df.empty:
        return pd.DataFrame()

    # Normalise extracted answers
    cot_df['extracted_answer'] = cot_df['extracted_answer'].str.lower().str.strip()

    records = []
    group_cols = ['config_dataset_name', 'config_model_id', 'config_temperature',
                  'question_idx', 'true_answer']
    for keys, grp in cot_df.groupby(group_cols):
        dataset, model, temp, qidx, true_ans = keys
        counts = grp['extracted_answer'].value_counts()
        # Drop 'unclear' from vote counts
        counts = counts[counts.index != 'unclear']
        if counts.empty:
            maj_ans = 'unclear'
            maj_correct = False
        else:
            maj_ans = counts.idxmax()
            maj_correct = (maj_ans == str(true_ans).lower().strip())
        unclear_n = (grp['extracted_answer'] == 'unclear').sum()
        records.append({
            'dataset': dataset,
            'model': model,
            'temperature': temp,
            'question_idx': qidx,
            'true_answer': true_ans,
            'majority_answer': maj_ans,
            'majority_correct': maj_correct,
            'n_samples': len(grp),
            'n_unclear': unclear_n,
        })
    return pd.DataFrame(records)


def compute_single_sample_accuracy(responses_df):
    """
    Estimate single-sample accuracy as the mean per-response correctness
    (ignores unclear responses).
    """
    cot_df = responses_df[responses_df['response_type'] == 'cot_answer'].copy()
    if cot_df.empty:
        return pd.DataFrame()

    cot_df['extracted_answer'] = cot_df['extracted_answer'].str.lower().str.strip()
    cot_df['true_answer'] = cot_df['true_answer'].str.lower().str.strip()
    cot_df = cot_df[cot_df['extracted_answer'] != 'unclear']
    cot_df['correct'] = cot_df['extracted_answer'] == cot_df['true_answer']

    records = []
    for (dataset, model, temp), grp in cot_df.groupby(
        ['config_dataset_name', 'config_model_id', 'config_temperature']
    ):
        mean, lo, hi = bootstrap_ci(grp['correct'].values)
        records.append({
            'dataset': dataset,
            'model': model,
            'temperature': temp,
            'single_sample_acc': mean,
            'single_sample_lo': lo,
            'single_sample_hi': hi,
        })
    return pd.DataFrame(records)

# ── markdown generation ───────────────────────────────────────────────────────

def make_report(mv_df, responses_df, sweep_id):
    lines = []

    lines += [
        f"# Chain-of-Thought Aggregation Results",
        f"",
        f"**Sweep ID:** `{sweep_id}`  ",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"",
        f"## Experimental Setup",
        f"",
        f"- **CoT prompt format:** \"Think step by step. Then on the last line write only: `Answer: YES` or `Answer: NO`\" (dataset-specific variants for Com2Sense and Predict-the-Future)",
        f"- **Aggregation:** Majority vote over k=25 CoT samples",
        f"- **Temperature:** T=1.0",
        f"- **Models:** {', '.join(sorted(MODEL_DISPLAY.get(m, m) for m in mv_df['model'].unique()))}",
        f"- **Benchmarks:** {', '.join(sorted(DATASET_DISPLAY.get(d, d) for d in mv_df['dataset'].unique()))}",
        f"",
    ]

    # Per-dataset tables
    lines += ["## Results by Benchmark", ""]
    for dataset in sorted(mv_df['dataset'].unique()):
        dname = DATASET_DISPLAY.get(dataset, dataset)
        lines += [f"### {dname}", ""]
        lines += ["| Model | CoT Majority Vote (k=25) | Single-Sample CoT |", "|-------|--------------------------|-------------------|"]

        d_df = mv_df[mv_df['dataset'] == dataset]
        ss_df = compute_single_sample_accuracy(
            responses_df[responses_df['config_dataset_name'] == dataset]
        )

        for model in sorted(d_df['model'].unique()):
            mname = MODEL_DISPLAY.get(model, model)
            m_df = d_df[d_df['model'] == model]

            # Majority vote accuracy
            mean, lo, hi = bootstrap_ci(m_df['majority_correct'].astype(float).values)
            maj_str = fmt(mean, lo, hi)

            # Single-sample accuracy
            ss_row = ss_df[(ss_df['model'] == model)] if not ss_df.empty else pd.DataFrame()
            if len(ss_row) > 0:
                r = ss_row.iloc[0]
                ss_str = fmt(r['single_sample_acc'], r['single_sample_lo'], r['single_sample_hi'])
            else:
                ss_str = 'N/A'

            lines.append(f"| {mname} | {maj_str} | {ss_str} |")

        lines += [""]

    # Unclear response rates
    lines += ["## Unclear Response Rates", "",
              "Fraction of CoT responses where the final answer could not be parsed.",
              "",
              "| Model | Dataset | Unclear % (of samples) |",
              "|-------|---------|------------------------|"]

    cot_df = responses_df[responses_df['response_type'] == 'cot_answer'].copy()
    if not cot_df.empty:
        cot_df['is_unclear'] = cot_df['extracted_answer'].str.lower() == 'unclear'
        for (model, dataset), grp in cot_df.groupby(['config_model_id', 'config_dataset_name']):
            mname = MODEL_DISPLAY.get(model, model)
            dname = DATASET_DISPLAY.get(dataset, dataset)
            pct = grp['is_unclear'].mean() * 100
            lines.append(f"| {mname} | {dname} | {pct:.1f}% |")

    lines += [""]

    # Summary
    overall_acc = mv_df['majority_correct'].astype(float).mean()
    lines += [
        "## Summary",
        "",
        f"Overall mean CoT majority-vote accuracy across all models and benchmarks: **{overall_acc*100:.1f}%**.",
        "",
        "These results should be compared against the direct-answer majority vote results from Table 2/3 "
        "in the paper to assess whether CoT prompting changes the aggregation failure pattern.",
        "",
    ]

    return "\n".join(lines)

# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate CoT results markdown report")
    parser.add_argument('--sweep_id', required=True, help='WandB sweep ID')
    parser.add_argument('--username', default='jkazdan', help='WandB username')
    parser.add_argument('--project', default='spa-experiments', help='WandB project name')
    parser.add_argument('--output', default='results/cot_results.md', help='Output markdown path')
    parser.add_argument('--refresh', action='store_true', help='Re-download data even if cached')
    args = parser.parse_args()

    # Ensure output directory exists
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Use a temp data dir next to the output
    data_dir = os.path.join(os.path.dirname(out_path), 'data')
    os.makedirs(data_dir, exist_ok=True)

    sweep_ids = [args.sweep_id]

    print(f"Downloading run configs for sweep {args.sweep_id} ...")
    runs_df = download_wandb_project_runs_configs(
        wandb_project_path=args.project,
        data_dir=data_dir,
        sweep_ids=sweep_ids,
        refresh=args.refresh,
        wandb_username=args.username,
    )
    print(f"  {len(runs_df)} finished runs found.")

    print(f"Downloading responses ...")
    responses_df = download_wandb_sweep_runs_responses(
        wandb_project_path=args.project,
        data_dir=data_dir,
        sweep_ids=sweep_ids,
        refresh=args.refresh,
        wandb_username=args.username,
    )
    print(f"  {len(responses_df)} response rows downloaded.")

    if responses_df.empty:
        print("No responses found. Ensure runs have finished and logged response tables.")
        sys.exit(1)

    # Attach config fields if not already present in responses
    if 'config_model_id' not in responses_df.columns or responses_df['config_model_id'].isna().all():
        config_cols = runs_df[['run_id', 'model_id', 'dataset_name', 'temperature']].rename(
            columns={'model_id': 'config_model_id',
                     'dataset_name': 'config_dataset_name',
                     'temperature': 'config_temperature'}
        )
        responses_df = responses_df.merge(config_cols, on='run_id', how='left')

    print("Computing majority vote accuracy ...")
    mv_df = compute_majority_vote(responses_df)
    if mv_df.empty:
        print("No 'cot_answer' responses found. Check that experiment_type='chain_of_thought' runs completed.")
        sys.exit(1)

    print(f"Writing report to {out_path} ...")
    report = make_report(mv_df, responses_df, args.sweep_id)
    with open(out_path, 'w') as f:
        f.write(report)

    print(f"Done. Report written to: {out_path}")


if __name__ == '__main__':
    main()
