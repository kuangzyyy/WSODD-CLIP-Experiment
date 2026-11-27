from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

output = Path("results/figures")
output.mkdir(parents=True, exist_ok=True)

p = np.linspace(0.001, 1, 2000)
h = -np.log2(p)

fig, ax = plt.subplots(figsize=(6, 4))

ax.plot(p, h, color="black", linewidth=2)

ax.set_xlabel("真实类别概率", fontsize=12)
ax.set_ylabel("交叉熵（bit）", fontsize=12)

ax.set_xlim(0, 1)
ax.set_ylim(0, 10)

ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_yticks(np.arange(0, 11, 2))

ax.tick_params(labelsize=11)
ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.3)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    output / "log_sensitivity_simple.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    output / "log_sensitivity_simple.pdf",
    bbox_inches="tight"
)

plt.show()