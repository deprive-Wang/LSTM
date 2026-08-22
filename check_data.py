"""ESC-50 数据检查（LSTM 时序项目第 1 步）

原则：提特征之前先看清数据的真实结构，不凭印象假设。
本脚本核对：esc10 子集规模、fold 分布、类别分布、文件是否齐全，
以及采样率/声道/时长/位深是否与官方说明一致。

运行：python check_data.py
"""
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

# Windows 控制台默认 GBK，中文 print 可能乱码/报错，统一切 UTF-8
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(__file__).parent / "data" / "esc50"
AUDIO_DIR = DATA_DIR / "audio"
META_CSV = DATA_DIR / "meta" / "esc50.csv"


def main() -> None:
    meta = pd.read_csv(META_CSV)
    print(f"meta/esc50.csv 共 {len(meta)} 条，列：{list(meta.columns)}")
    print(meta.head(3).to_string(index=False))
    print()

    # esc10 子集：官方标记的 10 类环境声，本项目只用这 400 条
    esc10 = meta[meta["esc10"]].reset_index(drop=True)
    print(f"esc10 == True 子集：{len(esc10)} 条（预期 400）")

    fold_counts = esc10["fold"].value_counts().sort_index()
    print(f"各 fold 条数：\n{fold_counts.to_string()}")
    print(f"每个 fold 是否都为 80 条：{set(fold_counts) == {80}}")

    cat_counts = esc10["category"].value_counts()
    print(f"类别数：{len(cat_counts)}（预期 10），每类条数集合：{set(cat_counts)}（预期 {{40}}）")
    print(f"类别清单：{sorted(cat_counts.index)}")
    print()

    # 文件齐全性；sf.info 只读文件头不加载样本，400 条也很快
    missing = [f for f in esc10["filename"] if not (AUDIO_DIR / f).exists()]
    print(f"缺失音频文件：{len(missing)} 条（预期 0）")

    sample_rates, channels, subtypes = set(), set(), set()
    durations = []
    for f in esc10["filename"]:
        info = sf.info(AUDIO_DIR / f)
        sample_rates.add(info.samplerate)
        channels.add(info.channels)
        subtypes.add(info.subtype)
        durations.append(info.duration)
    print(f"采样率：{sample_rates}（预期 {{44100}}）")
    print(f"声道数：{channels}（预期 {{1}} 单声道）")
    print(f"位深：{subtypes}（预期 PCM_16）")
    print(f"时长 min/max：{min(durations):.3f} / {max(durations):.3f} 秒（预期恰好 5.000）")
    print()

    # 教学闭环的划分：fold 1 做评估，fold 2-5 做训练。
    # 官方协议是 leave-one-fold-out 5 折；本项目只跑 1 折教学闭环，
    # 结果不当作 ESC-10 正式 benchmark，也绝不重新洗牌——
    # 同一条源录音的多个切片被官方约束在同一 fold 内，重排会造成跨 fold 泄漏。
    n_eval = int((esc10["fold"] == 1).sum())
    n_train = int((esc10["fold"] != 1).sum())
    print(f"教学划分：fold 1 评估 {n_eval} 条 / fold 2-5 训练 {n_train} 条")


if __name__ == "__main__":
    main()
