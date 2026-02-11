"""
Generate LaTeX tables and comparison figures from evaluation metrics.

Reads metrics from results/metrics/ and generates:
1. LaTeX tables for thesis (single-task, multi-task, cross-model comparison)
2. CSV summaries for easy inspection

Usage:
    python evaluation/generate_tables.py
    python evaluation/generate_tables.py --metrics-dir results/metrics --output-dir results/figures
"""

import argparse
import glob
import json
import os


def load_all_metrics(metrics_dir):
    """Load all metric JSON files from directory."""
    results = {}
    pattern = os.path.join(metrics_dir, "*_metrics.json")
    for filepath in sorted(glob.glob(pattern)):
        name = os.path.basename(filepath).replace("_metrics.json", "")
        with open(filepath, "r") as f:
            results[name] = json.load(f)
    return results


def parse_experiment_name(name):
    """Parse experiment name into components.

    Example: 'qwen2.5-3b_grounding_qlora' -> {model: 'Qwen2.5-VL-3B', task: 'grounding', method: 'qlora'}
    """
    model_map = {
        "qwen2.5-3b": "Qwen2.5-VL-3B",
        "qwen2.5-7b": "Qwen2.5-VL-7B",
        "qwen3-2b": "Qwen3-VL-2B",
        "qwen3-4b": "Qwen3-VL-4B",
        "qwen3-8b": "Qwen3-VL-8B",
        "qwen3-32b": "Qwen3-VL-32B",
    }

    parts = name.split("_")
    model_key = parts[0] if parts else ""
    task = parts[1] if len(parts) > 1 else ""
    method = parts[2] if len(parts) > 2 else ""

    return {
        "model": model_map.get(model_key, model_key),
        "model_key": model_key,
        "task": task,
        "method": method,
    }


def escape_latex(text):
    """Escape special LaTeX characters."""
    replacements = {
        "_": "\\_",
        "%": "\\%",
        "&": "\\&",
        "#": "\\#",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def fmt(value, decimals=4):
    """Format a numeric value for the table, handling None/inf."""
    if value is None:
        return "--"
    if value == float("inf"):
        return "$\\infty$"
    return f"{value:.{decimals}f}"


def bold_best(values, higher_is_better=True):
    """Return formatted values with the best one bolded."""
    if not values or all(v is None for v in values):
        return [fmt(v) for v in values]

    numeric = [(i, v) for i, v in enumerate(values) if v is not None and v != float("inf")]
    if not numeric:
        return [fmt(v) for v in values]

    if higher_is_better:
        best_idx = max(numeric, key=lambda x: x[1])[0]
    else:
        best_idx = min(numeric, key=lambda x: x[1])[0]

    formatted = []
    for i, v in enumerate(values):
        s = fmt(v)
        if i == best_idx and s != "--":
            s = f"\\textbf{{{s}}}"
        formatted.append(s)
    return formatted


def generate_grounding_table(results, method="qlora"):
    """Generate LaTeX table for grounding results across models.

    Uses Talk2Car official metrics: AP50 (primary), AP50..95 (mAP), Mean IoU.
    Includes Talk2Car leaderboard baselines for comparison.
    """
    # Talk2Car leaderboard baselines (AP50 only, from leaderboard.md)
    baselines = [
        ("VORAV", 77.70),
        ("FA", 73.51),
        ("Stacked VLBert", 71.00),
        ("Vilbert (Base)", 68.90),
        ("VL-Bert (Base)", 63.10),
    ]

    models = [
        ("qwen2.5-3b", "Qwen2.5-VL-3B"),
        ("qwen2.5-7b", "Qwen2.5-VL-7B"),
        ("qwen3-2b", "Qwen3-VL-2B"),
        ("qwen3-4b", "Qwen3-VL-4B"),
        ("qwen3-8b", "Qwen3-VL-8B"),
        ("qwen3-32b", "Qwen3-VL-32B"),
    ]

    rows = []
    ap50_vals = []
    ap50_95_vals = []
    miou_vals = []

    for model_key, model_name in models:
        exp_name = f"{model_key}_grounding_{method}"
        m = results.get(exp_name, {}).get("grounding", {})

        ap50 = m.get("AP50")
        ap50_95 = m.get("AP50_95")
        miou = m.get("mean_iou")

        # AP50 is stored as fraction (0-1), convert to percentage for table
        if ap50 is not None:
            ap50 = ap50 * 100
        if ap50_95 is not None:
            ap50_95 = ap50_95 * 100
        if miou is not None:
            miou = miou * 100

        ap50_vals.append(ap50)
        ap50_95_vals.append(ap50_95)
        miou_vals.append(miou)
        rows.append(model_name)

    ap50_fmt = bold_best(ap50_vals, higher_is_better=True)
    ap50_95_fmt = bold_best(ap50_95_vals, higher_is_better=True)
    miou_fmt = bold_best(miou_vals, higher_is_better=True)

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{Visual Grounding Results on Talk2Car ({method.upper()})}}",
        f"\\label{{tab:grounding_{method}}}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & AP50 (\\%) & AP50..95 (\\%) & Mean IoU (\\%) \\\\",
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{Talk2Car Leaderboard Baselines}} \\\\",
    ]

    # Add baselines (AP50 only)
    for name, ap50 in baselines:
        lines.append(f"{escape_latex(name)} & {ap50:.2f} & -- & -- \\\\")

    lines.append("\\midrule")
    lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{Ours ({method.upper()})}}}} \\\\")

    for i, model_name in enumerate(rows):
        lines.append(
            f"{escape_latex(model_name)} & {ap50_fmt[i]} & {ap50_95_fmt[i]} & {miou_fmt[i]} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(lines)


def generate_vqa_table(results, method="qlora"):
    """Generate LaTeX table for VQA results across models."""
    models = [
        ("qwen2.5-3b", "Qwen2.5-VL-3B"),
        ("qwen2.5-7b", "Qwen2.5-VL-7B"),
        ("qwen3-2b", "Qwen3-VL-2B"),
        ("qwen3-4b", "Qwen3-VL-4B"),
        ("qwen3-8b", "Qwen3-VL-8B"),
        ("qwen3-32b", "Qwen3-VL-32B"),
    ]

    rows = []
    em_vals = []
    bleu_vals = []
    rouge_vals = []

    for model_key, model_name in models:
        exp_name = f"{model_key}_vqa_{method}"
        m = results.get(exp_name, {}).get("vqa", {})

        em = m.get("exact_match")
        bleu = m.get("BLEU-4")
        rouge = m.get("ROUGE-L")

        em_vals.append(em)
        bleu_vals.append(bleu)
        rouge_vals.append(rouge)
        rows.append(model_name)

    em_fmt = bold_best(em_vals, higher_is_better=True)
    bleu_fmt = bold_best(bleu_vals, higher_is_better=True)
    rouge_fmt = bold_best(rouge_vals, higher_is_better=True)

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{VQA Results (LingoQA, {method.upper()})}}",
        f"\\label{{tab:vqa_{method}}}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & Exact Match & BLEU-4 & ROUGE-L \\\\",
        "\\midrule",
    ]

    for i, model_name in enumerate(rows):
        lines.append(f"{escape_latex(model_name)} & {em_fmt[i]} & {bleu_fmt[i]} & {rouge_fmt[i]} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(lines)


def generate_trajectory_table(results, method="qlora"):
    """Generate LaTeX table for trajectory results across models."""
    models = [
        ("qwen2.5-3b", "Qwen2.5-VL-3B"),
        ("qwen2.5-7b", "Qwen2.5-VL-7B"),
        ("qwen3-2b", "Qwen3-VL-2B"),
        ("qwen3-4b", "Qwen3-VL-4B"),
        ("qwen3-8b", "Qwen3-VL-8B"),
        ("qwen3-32b", "Qwen3-VL-32B"),
    ]

    rows = []
    ade1_vals = []
    ade3_vals = []
    fde3_vals = []

    for model_key, model_name in models:
        exp_name = f"{model_key}_trajectory_{method}"
        m = results.get(exp_name, {}).get("trajectory", {})

        ade1 = m.get("ADE_1s")
        ade3 = m.get("ADE_3s")
        fde3 = m.get("FDE_3s")

        ade1_vals.append(ade1)
        ade3_vals.append(ade3)
        fde3_vals.append(fde3)
        rows.append(model_name)

    # Lower is better for trajectory errors
    ade1_fmt = bold_best(ade1_vals, higher_is_better=False)
    ade3_fmt = bold_best(ade3_vals, higher_is_better=False)
    fde3_fmt = bold_best(fde3_vals, higher_is_better=False)

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{Trajectory Prediction Results (CoVLA, {method.upper()})}}",
        f"\\label{{tab:trajectory_{method}}}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & ADE@1s (m) & ADE@3s (m) & FDE@3s (m) \\\\",
        "\\midrule",
    ]

    for i, model_name in enumerate(rows):
        lines.append(f"{escape_latex(model_name)} & {ade1_fmt[i]} & {ade3_fmt[i]} & {fde3_fmt[i]} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(lines)


def generate_multitask_comparison_table(results, method="qlora"):
    """Generate LaTeX table comparing single-task vs multi-task performance."""
    models = [
        ("qwen2.5-3b", "Qwen2.5-VL-3B"),
        ("qwen2.5-7b", "Qwen2.5-VL-7B"),
        ("qwen3-2b", "Qwen3-VL-2B"),
        ("qwen3-4b", "Qwen3-VL-4B"),
        ("qwen3-8b", "Qwen3-VL-8B"),
        ("qwen3-32b", "Qwen3-VL-32B"),
    ]

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{Single-Task vs Multi-Task Comparison ({method.upper()})}}",
        f"\\label{{tab:singlevsmulti_{method}}}",
        "\\resizebox{\\textwidth}{!}{",
        "\\begin{tabular}{l|cc|cc|cc}",
        "\\toprule",
        " & \\multicolumn{2}{c|}{Grounding (AP50)} & \\multicolumn{2}{c|}{VQA (ROUGE-L)} & \\multicolumn{2}{c}{Trajectory (ADE@3s)} \\\\",
        "Model & Single & Multi & Single & Multi & Single & Multi \\\\",
        "\\midrule",
    ]

    for model_key, model_name in models:
        # Single-task metrics
        sg = results.get(f"{model_key}_grounding_{method}", {}).get("grounding", {})
        sv = results.get(f"{model_key}_vqa_{method}", {}).get("vqa", {})
        st = results.get(f"{model_key}_trajectory_{method}", {}).get("trajectory", {})

        # Multi-task metrics
        mt = results.get(f"{model_key}_multitask_{method}", {})
        mg = mt.get("grounding", {})
        mv = mt.get("vqa", {})
        mtr = mt.get("trajectory", {})

        sg_val = fmt(sg.get("AP50"))
        mg_val = fmt(mg.get("AP50"))
        sv_val = fmt(sv.get("ROUGE-L"))
        mv_val = fmt(mv.get("ROUGE-L"))
        st_val = fmt(st.get("ADE_3s"))
        mt_val = fmt(mtr.get("ADE_3s"))

        lines.append(
            f"{escape_latex(model_name)} & {sg_val} & {mg_val} & "
            f"{sv_val} & {mv_val} & {st_val} & {mt_val} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])

    return "\n".join(lines)


def generate_csv_summary(results, output_dir):
    """Generate CSV files for easy inspection."""
    rows = []
    for exp_name, metrics in sorted(results.items()):
        info = parse_experiment_name(exp_name)
        row = {
            "experiment": exp_name,
            "model": info["model"],
            "task": info["task"],
            "method": info["method"],
        }

        if "grounding" in metrics:
            g = metrics["grounding"]
            row["grounding_AP50"] = g.get("AP50", "")
            row["grounding_AP50_95"] = g.get("AP50_95", "")
            row["grounding_miou"] = g.get("mean_iou", "")

        if "vqa" in metrics:
            v = metrics["vqa"]
            row["vqa_em"] = v.get("exact_match", "")
            row["vqa_bleu4"] = v.get("BLEU-4", "")
            row["vqa_rougeL"] = v.get("ROUGE-L", "")

        if "trajectory" in metrics:
            t = metrics["trajectory"]
            row["traj_ade1s"] = t.get("ADE_1s", "")
            row["traj_ade3s"] = t.get("ADE_3s", "")
            row["traj_fde3s"] = t.get("FDE_3s", "")

        rows.append(row)

    if not rows:
        return

    # Write CSV
    csv_file = os.path.join(output_dir, "all_results.csv")
    fieldnames = sorted(set().union(*(r.keys() for r in rows)))
    # Put key columns first
    priority = ["experiment", "model", "task", "method"]
    fieldnames = priority + [f for f in fieldnames if f not in priority]

    import csv
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV summary saved to: {csv_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from metrics")
    parser.add_argument("--metrics-dir", type=str, default="results/metrics",
                        help="Directory with metric JSON files")
    parser.add_argument("--output-dir", type=str, default="results/figures",
                        help="Output directory for generated tables")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    results = load_all_metrics(args.metrics_dir)
    if not results:
        print(f"No metric files found in {args.metrics_dir}/")
        print("Run evaluation first: python evaluation/eval_all.py --all")
        return

    print(f"Loaded metrics for {len(results)} experiments")

    # Generate tables for each method
    for method in ["qlora", "lora_bf16"]:
        # Check if any results exist for this method
        if not any(method in name for name in results):
            continue

        print(f"\nGenerating tables for method: {method}")

        # Grounding table
        table = generate_grounding_table(results, method)
        filepath = os.path.join(args.output_dir, f"table_grounding_{method}.tex")
        with open(filepath, "w") as f:
            f.write(table)
        print(f"  Grounding table: {filepath}")

        # VQA table
        table = generate_vqa_table(results, method)
        filepath = os.path.join(args.output_dir, f"table_vqa_{method}.tex")
        with open(filepath, "w") as f:
            f.write(table)
        print(f"  VQA table: {filepath}")

        # Trajectory table
        table = generate_trajectory_table(results, method)
        filepath = os.path.join(args.output_dir, f"table_trajectory_{method}.tex")
        with open(filepath, "w") as f:
            f.write(table)
        print(f"  Trajectory table: {filepath}")

        # Single vs Multi comparison
        table = generate_multitask_comparison_table(results, method)
        filepath = os.path.join(args.output_dir, f"table_single_vs_multi_{method}.tex")
        with open(filepath, "w") as f:
            f.write(table)
        print(f"  Single vs Multi table: {filepath}")

    # CSV summary
    generate_csv_summary(results, args.output_dir)

    print(f"\nAll tables saved to: {args.output_dir}/")
    print("Include in LaTeX with: \\input{results/figures/table_grounding_qlora.tex}")


if __name__ == "__main__":
    main()
