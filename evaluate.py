"""评估与失败样例分析（LSTM 时序项目第 6 步）

在 fold 1（80 条，训练全程未参与）上：
  1. 总准确率与逐类准确率
  2. 混淆矩阵：哪些类在被谁吃掉
  3. 失败样例：取"最有把握却错了"的前几条，与预测类的参考样本并排画 log-Mel。
     画图用原始（未标准化）特征——人读的是 log 功率，不是 z 分数。

运行：python evaluate.py（需先跑 train.py 生成 experiments/lstm_esc10.pt）
输出：experiments/confusion_matrix.png、experiments/failure_cases.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

from dataset import CACHE_PATH, load_split
from model import LSTMSoundClassifier

EXPERIMENTS_DIR = Path(__file__).parent / "experiments"
CKPT_PATH = EXPERIMENTS_DIR / "lstm_esc10.pt"
CM_PATH = EXPERIMENTS_DIR / "confusion_matrix.png"
FAIL_PATH = EXPERIMENTS_DIR / "failure_cases.png"
NUM_FAILURES = 4  # 展示的失败样例数；80 条评估集错例通常在 15-30 条之间
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_logmel(ax: plt.Axes, feat: np.ndarray, title: str) -> None:
    """单张 log-Mel 谱图：横轴时间帧，纵轴 Mel 带，亮度是 log 功率

    feat 是 [T, F]，imshow 惯例是 [行, 列] = [纵轴, 横轴]，
    所以传 feat.T 把时间转到横轴；origin="lower" 让低频带在下面（符合直觉）。
    """
    ax.imshow(feat.T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("时间帧（10 ms/帧）")
    ax.set_ylabel("Mel 频带（64）")


def main() -> None:
    # ---- 重建模型并载入训练好的权重 ----
    # weights_only=False 显式声明：ckpt 含 class_names 列表；文件是 train.py 本机生成，可信
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    # **ckpt["config"] 把字典解包成关键字参数：
    # LSTMSoundClassifier(input_dim=64, hidden_dim=128, ...) ——结构与训练时逐项一致
    model = LSTMSoundClassifier(**ckpt["config"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])  # 权重灌进对应层
    model.eval()  # 评估模式

    split = load_split()
    class_names = split.class_names

    # ---- 推理：80 条评估集一次前向（数据量小，不必分 batch）----
    with torch.no_grad():
        logits = model(torch.from_numpy(split.x_eval).to(DEVICE))  # [80, 10] 原始得分
        # softmax 把每行 logits 变成和为 1 的概率分布：
        # probs[i, c] = 模型认为第 i 条属于类 c 的概率
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)  # 每行概率最大者的下标 = 预测类别 [80]
    y_true = split.y_eval  # 真实标签 [80]

    accuracy = (preds == y_true).mean()
    print(f"fold 1 准确率：{accuracy:.1%}（{int((preds == y_true).sum())}/{len(y_true)}）")

    # ---- 逐类准确率：总准确率会掩盖"某类全军覆没"的情况 ----
    per_class = []
    for c in range(len(class_names)):
        mask = y_true == c  # 挑出该类的所有评估样本
        per_class.append((class_names[c], (preds[mask] == c).mean()))
    print("逐类准确率（从差到好）：")
    for name, cls_acc in sorted(per_class, key=lambda item: item[1]):
        print(f"  {name:<16} {cls_acc:.0%}")

    # ---- 混淆矩阵：cm[真实 i, 预测 j] = 真实 i 被判成 j 的条数 ----
    # 对角线 = 判对的；非对角线的亮格 = 系统性混淆（不是随机错，是"认错人"）
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for true_label, pred_label in zip(y_true, preds):
        cm[true_label, pred_label] += 1

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(cm, cmap="Blues")  # 数字越大颜色越深
    ax.set_xticks(range(n), class_names, rotation=45, ha="right")  # 列 = 预测，斜排防重叠
    ax.set_yticks(range(n), class_names)  # 行 = 真实
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    for i in range(n):
        for j in range(n):
            if cm[i, j]:  # 0 不标，图面干净
                # 深底配白字、浅底配黑字，保证任何格子都可读
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(image)  # 右侧色条：颜色深浅 ↔ 条数
    ax.set_title(f"混淆矩阵（fold 1，准确率 {accuracy:.1%}）")
    fig.tight_layout()
    fig.savefig(CM_PATH, dpi=150)
    plt.close(fig)
    print(f"混淆矩阵已保存：{CM_PATH}")

    # ---- 最混淆的类对：把对角线（判对的）清零，剩下的最大格就是重灾区 ----
    mistakes = cm.copy()
    np.fill_diagonal(mistakes, 0)
    # argsort 只会升序，[::-1] 反转成降序；unravel_index 把拍平的下标还原成 (行, 列)
    top_pairs = np.dstack(np.unravel_index(np.argsort(mistakes, axis=None)[::-1], cm.shape))[0][:5]
    print("最混淆的类对（真实 → 预测）：")
    for true_label, pred_label in top_pairs:
        if mistakes[true_label, pred_label] == 0:  # 后面全 0 就不用再列了
            break
        print(f"  {class_names[true_label]} → {class_names[pred_label]}：{mistakes[true_label, pred_label]} 条")

    # ---- 失败样例：错得最"自信"的几条最有分析价值 ----
    wrong_indices = np.where(preds != y_true)[0]  # 所有错例在评估集中的行号
    if len(wrong_indices) == 0:
        print("没有失败样例。")
        return
    # 每条错例的"自信度" = 它在预测类上的概率；越大说明模型错得越笃定
    confidence = probs[wrong_indices, preds[wrong_indices]]
    selected = wrong_indices[np.argsort(confidence)[::-1]][:NUM_FAILURES]  # 按自信度降序取前几条

    cache = np.load(CACHE_PATH, allow_pickle=True)  # 同 dataset.py：字符串数组需要 pickle
    raw_features = cache["features"]  # 未标准化的 log-Mel，画图可读
    filenames = cache["filenames"].astype(str)
    categories = cache["categories"].astype(str)

    print(f"\n失败样例（共 {len(wrong_indices)} 条，展示错得最自信的 {len(selected)} 条）：")
    # 每行两列：左 = 被错分的样本，右 = 预测类的一条参考样本，肉眼对比像在哪
    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 3.4 * n_rows), squeeze=False)
    for row, idx in enumerate(selected):
        true_name, pred_name = class_names[y_true[idx]], class_names[preds[idx]]
        cache_idx = int(split.eval_indices[idx])  # 评估集行号 → 缓存 400 行中的原始行号
        conf = probs[idx, preds[idx]]
        print(f"  {filenames[cache_idx]}：真实 {true_name} → 预测 {pred_name}（置信 {conf:.0%}）")

        plot_logmel(axes[row][0], raw_features[cache_idx],
                    f"错例：真实 {true_name} → 预测 {pred_name}（置信 {conf:.0%}）\n{filenames[cache_idx]}")
        ref_idx = int(np.where(categories == pred_name)[0][0])  # 预测类的第一条做视觉参照
        plot_logmel(axes[row][1], raw_features[ref_idx],
                    f"预测类 {pred_name} 的参考样本\n{filenames[ref_idx]}")

    fig.suptitle("失败样例：左列是被错分的样本，右列是预测类的参考", y=1.0)
    fig.tight_layout()
    fig.savefig(FAIL_PATH, dpi=150)
    plt.close(fig)
    print(f"失败样例图已保存：{FAIL_PATH}")


if __name__ == "__main__":
    main()
