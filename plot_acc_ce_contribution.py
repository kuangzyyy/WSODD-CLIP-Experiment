
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

labels = ["vessel", "person", "rubbish", "bridge", "rock"]
names = ["船舶", "人员", "漂浮垃圾", "桥梁", "岩石"]

models = {
    "CLIP ViT-B/32": "results/clip_b32_test.csv",
    "CLIP ViT-B/16": "results/clip_b16_test.csv"
}

output = Path("results/figures")
output.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 1, figsize=(11, 10))

x = np.arange(len(labels))
width = 0.30

records = []

for ax, (model, path) in zip(axes, models.items()):

    data = pd.read_csv(path)

    accuracy = []
    correct_values = []
    wrong_values = []

    for label, name in zip(labels, names):

        sub = data[data["true_label"] == label].copy()

        sub["ce"] = -np.log2(
            np.clip(sub["true_probability"], 1e-12, 1)
        )

        correct = sub[sub["true_label"] == sub["pred_label"]]
        wrong = sub[sub["true_label"] != sub["pred_label"]]

        n = len(sub)

        assert n == 377

        acc = len(correct) / n * 100
        correct_ce = correct["ce"].sum() / n
        wrong_ce = wrong["ce"].sum() / n

        accuracy.append(acc)
        correct_values.append(correct_ce)
        wrong_values.append(wrong_ce)

        records.append({
            "模型": model,
            "类别": name,
            "准确率": acc,
            "正确样本贡献": correct_ce,
            "错误样本贡献": wrong_ce,
            "平均交叉熵": correct_ce + wrong_ce
        })

    accuracy = np.array(accuracy)
    correct_values = np.array(correct_values)
    wrong_values = np.array(wrong_values)

    total = correct_values + wrong_values

    ax2 = ax.twinx()

    # 左侧柱子：准确率
    ax.bar(
        x - width / 2,
        accuracy,
        width=width,
        color="white",
        edgecolor="black",
        linewidth=1.3
    )

    # 右侧柱子：正确样本交叉熵贡献
    ax2.bar(
        x + width / 2,
        correct_values,
        width=width,
        color="#d9d9d9",
        edgecolor="black",
        hatch="//"
    )

    # 右侧柱子：错误样本交叉熵贡献
    ax2.bar(
        x + width / 2,
        wrong_values,
        bottom=correct_values,
        width=width,
        color="#737373",
        edgecolor="black",
        hatch=".."
    )

    for i in range(len(labels)):

        # 准确率数值
        ax.text(
            x[i] - width / 2,
            accuracy[i] + 1.5,
            f"{accuracy[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10
        )

        # 整体交叉熵数值
        ax2.text(
            x[i] + width / 2,
            total[i] + 0.05,
            f"{total[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=10
        )

        # 正确样本贡献数值
        if correct_values[i] >= 0.13:
            ax2.text(
                x[i] + width / 2,
                correct_values[i] / 2,
                f"{correct_values[i]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.9,
                    pad=1
                )
            )

        # 错误样本贡献数值
        if wrong_values[i] >= 0.13:
            ax2.text(
                x[i] + width / 2,
                correct_values[i] + wrong_values[i] / 2,
                f"{wrong_values[i]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.9,
                    pad=1
                )
            )

    ax.set_xticks(x, names)

    ax.set_ylabel("准确率（%）", fontsize=12)
    ax2.set_ylabel("交叉熵（bit）", fontsize=12)

    ax.set_ylim(0, 110)
    ax2.set_ylim(0, 3.5)

    ax.set_yticks(np.arange(0, 101, 20))
    ax2.set_yticks(np.arange(0, 3.6, 0.5))

    ax.set_title(model, fontsize=14, pad=12)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    ax.set_axisbelow(True)

legend_items = [
    Patch(
        facecolor="white",
        edgecolor="black",
        label="准确率"
    ),
    Patch(
        facecolor="#d9d9d9",
        edgecolor="black",
        hatch="//",
        label="正确样本的交叉熵贡献"
    ),
    Patch(
        facecolor="#737373",
        edgecolor="black",
        hatch="..",
        label="错误样本的交叉熵贡献"
    )
]

fig.legend(
    handles=legend_items,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=12
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    output / "accuracy_ce_contribution.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    output / "accuracy_ce_contribution.pdf",
    bbox_inches="tight"
)

result = pd.DataFrame(records)

result.to_csv(
    output / "accuracy_ce_contribution.csv",
    index=False,
    encoding="utf-8-sig"
)

print(result.to_string(index=False))

print("\n图片生成完成！")

plt.show()
