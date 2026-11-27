"""Redraw paper Figure 1 from the two CLIP test prediction files."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results = Path(__file__).resolve().parent / "results"
    models = {
        "ViT-B/32": results / "clip_b32_test.csv",
        "ViT-B/16": results / "clip_b16_test.csv",
    }
    columns = ["correct", "cross_entropy"]
    summary = pd.DataFrame({
        model: pd.read_csv(path, usecols=columns).mean()
        for model, path in models.items()
    })

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    fig.suptitle("两种 CLIP 模型在 WSODD 测试集上的整体表现", fontsize=16)
    panels = [
        (summary.loc["correct"] * 100, "(a) 整体分类准确率", "准确率（%）", 70, "%.2f"),
        (summary.loc["cross_entropy"], "(b) 平均交叉熵", "平均交叉熵（bit）", 2, "%.4f"),
    ]
    for ax, (values, title, unit, upper_limit, number_format) in zip(axes, panels):
        bars = ax.bar(values.index, values, width=0.58, color="white", edgecolor="black")
        for bar, hatch in zip(bars, ("////", "....")):
            bar.set_hatch(hatch)
        ax.bar_label(bars, fmt=number_format, padding=3)
        ax.set(title=title, ylabel=unit, ylim=(0, upper_limit))
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "figure1_overall.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
