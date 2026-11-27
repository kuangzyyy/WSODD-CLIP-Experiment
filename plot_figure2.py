"""Redraw paper Figure 2 from the two CLIP test prediction files."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results = Path(__file__).resolve().parent / "results"
    models = {
        "CLIP ViT-B/32": results / "clip_b32_test.csv",
        "CLIP ViT-B/16": results / "clip_b16_test.csv",
    }
    classes = ["vessel", "person", "rubbish", "bridge", "rock"]
    labels = ["船舶", "人员", "漂浮垃圾", "桥梁", "岩石"]
    columns = ["correct", "cross_entropy"]
    summaries = {}
    for model, path in models.items():
        predictions = pd.read_csv(path, usecols=["true_label", *columns])
        summaries[model] = predictions.groupby("true_label")[columns].mean().loc[classes]

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), layout="constrained")
    fig.suptitle("两种 CLIP 模型在五类海上目标上的分类表现", fontsize=16)
    positions = np.arange(len(classes))
    width = 0.34
    panels = [
        ("correct", 100, "(a) 各类别分类准确率", "准确率（%）", 112, "%.1f", "upper right"),
        ("cross_entropy", 1, "(b) 各类别平均交叉熵", "平均交叉熵（bit）", 3.5, "%.2f", "upper left"),
    ]
    for ax, (column, scale, title, unit, upper_limit, number_format, legend) in zip(axes, panels):
        for index, ((model, summary), hatch) in enumerate(zip(summaries.items(), ("////", "...."))):
            bars = ax.bar(
                positions + (index - 0.5) * width,
                summary[column] * scale,
                width=width,
                color="white",
                edgecolor="black",
                hatch=hatch,
                label=model,
            )
            ax.bar_label(bars, fmt=number_format, padding=2, fontsize=8)
        ax.set(title=title, ylabel=unit, ylim=(0, upper_limit))
        ax.set_xticks(positions, labels)
        ax.legend(loc=legend, frameon=False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "figure2_by_class.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
