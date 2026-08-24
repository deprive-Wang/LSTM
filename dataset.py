"""数据集构建（LSTM 时序项目第 3 步）

处理链条：

  data/esc50/cache/esc10_logmel.npz   features [400,501,64]，features.py 的缓存
    → 按 fold 划分                     fold 1 评估 / fold 2-5 训练，保持官方顺序不洗牌
    → 类别名 → 标签 0..9                ESC-10 的原始 target 不保证连续，统一重映射
    → per-Mel 带标准化                  统计量只来自训练 fold，防止评估集分布渗入管线

本文件既是可运行脚本（main 只做校验打印），也是被导入的模块：
train.py / evaluate.py 会 from dataset import load_split, make_loader，
复用同一套划分与标准化逻辑——保证"训练时数据怎么处理，评估时就怎么处理"。

运行：python dataset.py（只做划分与标准化校验，不训练）
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# Windows 控制台默认 GBK，中文 print 会乱码/报错，统一切到 UTF-8
sys.stdout.reconfigure(encoding="utf-8")

# ---- 常量集中定义：改参数只看这一处 ----
CACHE_PATH = Path(__file__).parent / "data" / "esc50" / "cache" / "esc10_logmel.npz"
EVAL_FOLD = 1  # 官方约定：fold 1 评估 / fold 2-5 训练；换 fold 可以，重新洗牌不行
STANDARDIZE_EPS = 1e-6  # 加在方差上：个别 Mel 带在训练集上可能几乎没有变化，除以极小 std 会放大噪声
BATCH_SIZE = 32  # 每个批次的样本数：320 条训练数据切成 10 个 batch
SHUFFLE_SEED = 42  # 训练集 batch 洗牌的种子：只打乱批内组合顺序，不动 fold 划分


@dataclass
class SplitData:
    """标准化后的训练/评估数据 + 回溯失败样例所需的原始行号

    用 dataclass 而不是裸 tuple 返回：字段有名字，调用方写 split.x_train
    而不是 result[0]；返回值一多，tuple 的位置就会记混。
    """

    x_train: np.ndarray  # [320, 501, 64] float32，已标准化
    y_train: np.ndarray  # [320] int64，取值 0..9
    x_eval: np.ndarray  # [80, 501, 64] float32，用训练 fold 的统计量标准化
    y_eval: np.ndarray  # [80] int64
    class_names: list[str]  # 标签 i 对应的类别名；由 sorted(类别名) 的下标决定，稳定可复现
    eval_indices: np.ndarray  # 评估样本在缓存 400 行中的原始行号（evaluate.py 画失败样例用）


def load_split() -> SplitData:
    """读缓存 → fold 划分 → 类别重映射 → 训练 fold 统计量标准化

    每次调用都重新读盘计算（400 条数据很小，不值得做全局缓存变量），
    好处是 train.py 和 evaluate.py 拿到的数据保证出自同一套逻辑。
    """
    # categories/filenames 是 object 数组（存的是字符串），np.load 默认禁用
    # pickle 加载 object 数组，需显式打开；缓存是 features.py 自己生成的本地文件，可信
    cache = np.load(CACHE_PATH, allow_pickle=True)
    features = cache["features"]  # [400, 501, 64] log-Mel 特征，未标准化
    folds = cache["folds"]  # [400] 每条音频的官方 fold 编号（1..5）
    categories = cache["categories"].astype(str)  # [400] 类名字符串，如 "dog"

    # ESC-50 的 target 是全部 50 类的编号（0..49），ESC-10 子集只占其中 10 个
    # 值、不保证连续。CrossEntropyLoss 要求标签恰好是 0..9，所以按"类别名排序"
    # 重映射：排序保证任何机器上跑出的映射都一致，不依赖 csv 的行顺序
    class_names = sorted(set(categories.tolist()))
    name_to_label = {name: i for i, name in enumerate(class_names)}
    labels = np.array([name_to_label[c] for c in categories], dtype=np.int64)

    # 布尔掩码做划分：folds == 1 得到 [400] 个 True/False，True 即评估样本。
    # 只"挑行"、不改变行的相对顺序——官方 fold 的样本顺序原样保留
    eval_mask = folds == EVAL_FOLD
    eval_indices = np.where(eval_mask)[0]  # True 所在行号，升序数组
    train_indices = np.where(~eval_mask)[0]  # ~ 表示按位取反：False 变 True

    x_train_raw = features[train_indices]  # 布尔取行：[320, 501, 64]
    x_eval_raw = features[eval_indices]  # [80, 501, 64]

    # ---- 标准化：z = (x - mean) / std ----
    # 目的：不同 Mel 带的 log 功率量级差异大，标准化后各带都在 0 附近、
    # 方差 1，梯度下降对不同权重"一视同仁"，收敛更稳。
    # 关键纪律：统计量只来自训练 fold。评估集是"考试卷"，用全量数据算
    # mean/std 等于考前偷看了考卷的分布——这就是数据泄漏。
    # axis=(0, 1)：沿"样本维 × 时间维"聚合，剩下 Mel 带维 → [64]，
    # 即每个 Mel 频带配一个均值/标准差（不是每帧一个，也不是每条音频一个）
    mean = x_train_raw.mean(axis=(0, 1))
    std = np.sqrt(x_train_raw.var(axis=(0, 1)) + STANDARDIZE_EPS)

    x_train = ((x_train_raw - mean) / std).astype(np.float32)
    # 评估集套用同一套 mean/std：训练时模型学到的输入分布是什么样，
    # 考试时的输入就必须长什么样
    x_eval = ((x_eval_raw - mean) / std).astype(np.float32)

    return SplitData(
        x_train=x_train,
        y_train=labels[train_indices],
        x_eval=x_eval,
        y_eval=labels[eval_indices],
        class_names=class_names,
        eval_indices=eval_indices,
    )


def make_loader(x: np.ndarray, y: np.ndarray, is_train: bool) -> DataLoader:
    """numpy 数组 → TensorDataset → DataLoader（按批吐数据）

    TensorDataset 把 x 和 y 按行配对成 (样本, 标签)；
    DataLoader 负责切 batch、洗牌、逐批产出 torch.Tensor。
    训练集洗牌：让每个 epoch 的 batch 组合不同，模型见不到固定顺序；
    评估集不洗牌：结果行号与 eval_indices 一一对应，失败样例能对回原文件。
    """
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    if is_train:
        generator = torch.Generator().manual_seed(SHUFFLE_SEED)  # 固定洗牌种子 → 实验可复现
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)


def main() -> None:
    """校验打印：确认划分规模、类别映射、标准化数值是否符合预期"""
    split = load_split()
    print(f"训练集 {split.x_train.shape} / 评估集 {split.x_eval.shape}（fold {EVAL_FOLD}）")
    print(f"类别映射（标签 → 名称）：{dict(enumerate(split.class_names))}")
    # bincount 统计每个标签出现次数：官方 fold 是按类平衡切分的，
    # 40 条/类 × 4/5 训练 = 每类 32，× 1/5 评估 = 每类 8
    print(f"每类训练条数：{np.bincount(split.y_train)}（应各 32）")
    print(f"每类评估条数：{np.bincount(split.y_eval)}（应各 8）")

    # 校验标准化是否做对了：训练集逐带（仍沿样本×时间聚合）算出来的
    # mean 应≈0、std 应≈1——这就是标准化的定义。评估集允许偏离 0：
    # 它被"训练 fold 的"统计量变换，如果它也精确等于 0/1，
    # 反而说明有人偷懒用了全量数据的统计量（泄漏）
    train_band_mean = split.x_train.mean(axis=(0, 1))
    train_band_std = split.x_train.std(axis=(0, 1))
    eval_band_mean = split.x_eval.mean(axis=(0, 1))
    print(f"训练集逐带 mean [{train_band_mean.min():.4f}, {train_band_mean.max():.4f}]（应≈0）")
    print(f"训练集逐带 std  [{train_band_std.min():.4f}, {train_band_std.max():.4f}]（应≈1）")
    print(f"评估集逐带 mean [{eval_band_mean.min():.4f}, {eval_band_mean.max():.4f}]（允许偏离 0）")


if __name__ == "__main__":
    main()
