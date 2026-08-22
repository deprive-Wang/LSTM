"""log-Mel 特征提取管线（LSTM 时序项目第 2 步）

本项目要写清的"特征怎么提"完整链条：

  waveform [80000 采样]          原始时域信号，5.000 秒 × 16 kHz
    → 分帧加窗 STFT               窗 25 ms = 400 点，跳步 10 ms = 160 点
    → 幅度谱平方 → 功率谱          每帧能量在频率轴上怎么分布
    → Mel 滤波（64 带）            按感知刻度压缩频率轴（低频细、高频粗）
    → log 压缩                    功率动态范围跨多个数量级，log 拉开低能量细节
    → log-Mel [T=501, F=64]       帧级谱包络特征，就是 LSTM 看到的全部输入

之后（dataset/model 阶段）：LSTM 沿 T 逐帧扫描 [T, F]，隐藏状态 h_t 累积
帧间演化，取最后隐状态送线性分类头。要能讲清：LSTM 不是"从波形自动提一切
特征"，它看到的只是这 501 帧 × 64 带的谱包络。

运行：python features.py
  1) 提取 esc10 全部 400 条 → 缓存 data/cache/esc10_logmel.npz（训练时直接读缓存）
  2) 每个类别画一张 log-Mel 示例图 → experiments/logmel_per_class.png
"""
import sys
import time
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")  # 只存图不弹窗，命令行/无界面环境必须
# Windows 自带微软雅黑；matplotlib 默认 DejaVu Sans 没有中文字形，不设会画成方块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(__file__).parent / "data" / "esc50"
AUDIO_DIR = DATA_DIR / "audio"
META_CSV = DATA_DIR / "meta" / "esc50.csv"
CACHE_PATH = DATA_DIR / "cache" / "esc10_logmel.npz"
PLOT_PATH = Path(__file__).parent / "experiments" / "logmel_per_class.png"

# ---- 前端参数：每个值都有明确理由，不是拍脑袋 ----
TARGET_SR = 16_000  # 统一采样率；环境声能量集中在低频，16 kHz 够用，也是 AST 的标准前端
N_FFT = 400         # 窗长 25 ms × 16 kHz = 400 点：一帧内信号近似平稳的基本假设
HOP_LENGTH = 160    # 跳步 10 ms × 16 kHz = 160 点：每秒 100 帧，5 秒 → 501 帧
N_MELS = 64         # 64 个 Mel 频带：400 条数据的小任务上够用，比 128 省参数
FMAX = 8_000        # 16 kHz 采样的 Nyquist 频率，再高也没有信息
EPS = 1e-6          # log 的防零下限
FIXED_LEN = TARGET_SR * 5  # 80000：ESC-50 恰好每条 5.000 秒，重采样后仍精确等长


def load_waveform(wav_path: Path) -> np.ndarray:
    """wav → float32 单声道 [-1,1] → 重采样 16 kHz → 定长 80000 采样"""
    y, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if y.shape[1] > 1:
        y = y.mean(axis=1)  # 下混：多声道取平均；ESC-50 实测单声道，这行是防御
    else:
        y = y[:, 0]
    if sr != TARGET_SR:
        # 220500 × 16000/44100 = 80000，整除，无长度损失
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    if len(y) < FIXED_LEN:  # 短音频补零（ESC-50 不会触发，防御换数据集的场景）
        y = np.pad(y, (0, FIXED_LEN - len(y)))
    return y[:FIXED_LEN]


def compute_logmel(y: np.ndarray) -> np.ndarray:
    """waveform [80000] → log-Mel [T=501, F=64]，float32"""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmax=FMAX,
    )  # 功率谱 [F=64, T=501]，librosa 惯例频率维在前
    logmel = np.log(mel + EPS)
    # 转置成 [T, F]：时间维在前。LSTM 的输入就是 (batch, time, feature)
    return logmel.T.astype(np.float32)


def extract_all() -> tuple[np.ndarray, pd.DataFrame]:
    """提取 esc10 全部 400 条，返回 ([400,501,64], esc10 元数据表)"""
    meta = pd.read_csv(META_CSV)
    esc10 = meta[meta["esc10"]].reset_index(drop=True)

    feats = []
    t0 = time.perf_counter()
    for row in esc10.itertuples(index=False):
        feats.append(compute_logmel(load_waveform(AUDIO_DIR / row.filename)))
    X = np.stack(feats)
    print(f"提取 {len(X)} 条耗时 {time.perf_counter() - t0:.1f}s")
    return X, esc10


def plot_examples(X: np.ndarray, categories: np.ndarray, filenames: np.ndarray) -> None:
    """每类取第一条，画 2×5 网格：横轴时间帧（10 ms/帧），纵轴 Mel 带"""
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cat_list = categories.tolist()
    unique_cats = sorted(set(cat_list))

    fig, axes = plt.subplots(2, 5, figsize=(18, 6))
    for ax, cat in zip(axes.flat, unique_cats):
        i = cat_list.index(cat)  # 该类别在缓存中的第一条
        ax.imshow(X[i].T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
        ax.set_title(f"{cat}\n{filenames[i]}", fontsize=9)
        ax.set_xlabel("时间帧（10 ms/帧，共 501）")
        ax.set_ylabel("Mel 频带（64）")
    fig.suptitle("ESC-10 每类一条 log-Mel 示例：横向时间、纵向频率、亮度是 log 功率")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"示例图已保存：{PLOT_PATH}")


def main() -> None:
    X, esc10 = extract_all()
    print(f"特征张量 shape：{X.shape} = [N, T, F]，dtype {X.dtype}")
    print(f"数值范围：min {X.min():.2f} / max {X.max():.2f} / mean {X.mean():.3f}")
    print("（dataset 阶段将用训练 fold 的 per-Mel 带均值/方差做标准化）")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        features=X,
        folds=esc10["fold"].to_numpy(),
        targets=esc10["target"].to_numpy(),
        categories=esc10["category"].to_numpy(),
        filenames=esc10["filename"].to_numpy(),
    )
    size_mb = CACHE_PATH.stat().st_size / 1e6
    print(f"缓存已写入：{CACHE_PATH}（{size_mb:.1f} MB，后续训练直接读它，不再碰 wav）")

    plot_examples(X, esc10["category"].to_numpy(), esc10["filename"].to_numpy())


if __name__ == "__main__":
    main()
