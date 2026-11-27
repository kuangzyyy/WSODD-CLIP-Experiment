
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

data = pd.read_csv("results/clip_b32_test.csv")

labels = ["rubbish", "bridge"]
names = ["漂浮垃圾", "桥梁"]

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

    correct_ce = correct["ce"].sum() / n
    wrong_ce = wrong["ce"].sum() / n

    correct_values.append(correct_ce)
    wrong_values.append(wrong_ce)

    print("\n类别：", name)
    print("样本总数：", n)
    print("预测正确数量：", len(correct))
    print("预测错误数量：", len(wrong))
    print("准确率：", round(len(correct) / n * 100, 4))
    print("正确样本平均交叉熵：", round(correct["ce"].mean(), 4))
    print("错误样本平均交叉熵：", round(wrong["ce"].mean(), 4))
    print("正确样本交叉熵贡献：", round(correct_ce, 4))
    print("错误样本交叉熵贡献：", round(wrong_ce, 4))
    print("整体平均交叉熵：", round(correct_ce + wrong_ce, 4))

    print("真实类别概率低于0.1的数量：",
          (sub["true_probability"] < 0.1).sum())

    print("真实类别概率低于0.01的数量：",
          (sub["true_probability"] < 0.01).sum())

correct_values = np.array(correct_values)
wrong_values = np.array(wrong_values)
total_values = correct_values + wrong_values

x = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(6, 4.8))

ax.bar(
    x,
    correct_values,
    width=0.5,
    color="#d9d9d9",
    edgecolor="black",
    hatch="//",
    label="正确样本的贡献"
)

ax.bar(
    x,
    wrong_values,
    bottom=correct_values,
    width=0.5,
    color="#737373",
    edgecolor="black",
    hatch="..",
    label="错误样本的贡献"
)

for i in range(len(labels)):
    ax.text(
        x[i],
        correct_values[i] / 2,
        f"{correct_values[i]:.4f}",
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85)
    )

    ax.text(
        x[i],
        correct_values[i] + wrong_values[i] / 2,
        f"{wrong_values[i]:.4f}",
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85)
    )

    ax.text(
        x[i],
        total_values[i] + 0.04,
        f"{total_values[i]:.4f}",
        ha="center",
        va="bottom"
    )

ax.set_xticks(x, names)
ax.set_ylabel("交叉熵（bit）")
ax.set_xlabel("真实类别")
ax.set_title("CLIP ViT-B/32")
ax.set_ylim(0, max(total_values) * 1.2)
ax.legend(frameon=False, loc="upper center", ncol=2)

fig.tight_layout()

output = Path("results/figures")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / "ce_contribution.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    output / "ce_contribution.pdf",
    bbox_inches="tight"
)

print("\n图片生成完成！")

plt.show()
