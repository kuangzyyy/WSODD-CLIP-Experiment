# WSODD–CLIP 分类实验

本实验使用 CLIP ViT-B/32 和 ViT-B/16 对 WSODD 中的五类水面目标进行分类，比较准确率和交叉熵。

## 脚本说明

- [`prepare_dataset.py`](prepare_dataset.py) 读取 WSODD 标注，裁剪目标，划分预实验集和测试集，并生成样本清单 `samples_5class.csv`。
- [`run_clip.py`](run_clip.py) 用两个 CLIP 模型进行零样本分类，计算准确率和交叉熵。运行 `python run_clip.py --split test` 会将测试结果保存到 `results/`。
- [`plot_figure1.py`](plot_figure1.py) 读取测试结果，绘制图 1 的整体准确率和平均交叉熵对比。
- [`plot_figure2.py`](plot_figure2.py) 读取测试结果，绘制图 2 的五类目标准确率和平均交叉熵对比。
- [`plot_log_sensitivity.py`](plot_log_sensitivity.py) 绘制论文图 3，展示模型分配给真实类别的概率与单样本交叉熵的关系。
- [`plot_acc_ce_contribution.py`](plot_acc_ce_contribution.py) 读取两个模型的测试结果并绘制论文图 4，比较各类的准确率，以及预测正确和预测错误的样本对平均交叉熵的各自贡献。
- [`plot_ce_contribution.py`](plot_ce_contribution.py) 复核正文中 ViT-B/32 对漂浮垃圾和桥梁的对比，输出误判数量、误判样本的平均交叉熵和交叉熵贡献。

图 1 和图 2 的脚本根据论文重绘版重建。先用 `python run_clip.py --split test` 生成测试结果，再运行这两个脚本，图片会保存到 `results/figures/`。
