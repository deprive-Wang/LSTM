# LSTM 时序项目（ESC-10 环境声分类）

## 项目定位

暑期计划中的"架构补课"项目（LoRA/QLoRA SFT 之后、ViT + ResNet-50 之前，约 2-3 天，本地执行）。总计划见 `../暑期计划.md`。

核心目标不是"跑通代码"，而是达到老师标准：跟着序列分类代码实现，**写清特征怎么提**——能讲清 LSTM 看到的只是 501 帧 × 64 带的 log-Mel 谱包络，而非原始波形。交付物：可运行脚本、特征说明、准确率和失败样例。

## 当前进度

- 第 1 步已完成：`check_data.py` 核对 ESC-10 数据（400 条、10 类、5 fold、44.1 kHz 单声道 PCM16、恰好 5.000 秒）。
- 第 2 步已完成：`features.py` 提取全部 log-Mel 特征并缓存到 `data/esc50/cache/esc10_logmel.npz`（`features [400,501,64]` float32 + folds/targets/categories/filenames），每类示例图在 `experiments/logmel_per_class.png`。
- 第 3-6 步已完成（2026-08-24）：`dataset.py`（fold 划分 + 类别重映射 + 训练 fold 统计量标准化）、`model.py`（单层 LSTM 128 隐状态 + 线性头，参数量 100,618）、`train.py`（单 batch 过拟合检查 + 60 轮固定训练）、`evaluate.py`（混淆矩阵 + 失败样例）。fold 1 准确率 66.2%（53/80），最差类 chainsaw 0%（主要被 sea_waves 吃掉）。产物：`experiments/lstm_esc10.pt`、`train_curves.png`、`confusion_matrix.png`、`failure_cases.png`。
- 实验文档已完成：`实验文档.md` 说明 501×64 log-Mel 特征链、LSTM 与 Transformer 自注意力的对照、实验结果和失败样例归因。
- 注意：ESC-10 原始 target 不连续，`dataset.py` 用 sorted(类别名) 重映射为 0..9；npz 缓存含 object 数组，`np.load` 需 `allow_pickle=True`。

## 运行环境与命令

- **Python 必须用** `E:\miniconda\envs\lstm_audio\python.exe`（3.11.16，librosa 0.11.0、torch 2.5.1+cu121 且本机 CUDA 可用）。ZCode 全局默认的 codex-runtime Python 没有这些依赖，不要用它跑本项目。
- 在项目根目录执行：
  - 数据检查：`E:\miniconda\envs\lstm_audio\python.exe check_data.py`
  - 特征提取与缓存：`E:\miniconda\envs\lstm_audio\python.exe features.py`
  - 划分/标准化校验：`E:\miniconda\envs\lstm_audio\python.exe dataset.py`
  - 模型 shape 校验：`E:\miniconda\envs\lstm_audio\python.exe model.py`
  - 训练：`E:\miniconda\envs\lstm_audio\python.exe train.py`
  - 评估：`E:\miniconda\envs\lstm_audio\python.exe evaluate.py`
- 训练直接读 `data/esc50/cache/esc10_logmel.npz`，不要再碰 wav 原件；重跑 `features.py` 仅在明确需要重建缓存时进行。

## 数据规则（不可违反）

- **划分固定为 fold 1 评估 / fold 2-5 训练，绝不重新洗牌**：同一源录音的多个切片被官方约束在同一 fold 内，重排会造成跨 fold 泄漏。本划分是教学闭环，结果不当作 ESC-10 正式 benchmark。
- 标准化必须用**训练 fold 的 per-Mel 带均值/方差**（`features.py` 末尾已注明此约定），不能用全量数据的统计量。

## 特征管线参数（已定，改动需有明确理由）

`features.py` 中的前端参数都有教学理由：`TARGET_SR=16000`、`N_FFT=400`（25 ms 窗）、`HOP_LENGTH=160`（10 ms 步 → 5 秒 501 帧）、`N_MELS=64`、`FMAX=8000`（Nyquist）、`EPS=1e-6`、`FIXED_LEN=80000`。特征形状约定 `[T, F]`（时间维在前），与 LSTM 输入 `(batch, time, feature)` 对齐；librosa 原生是 `[F, T]`，注意转置。

## 代码约定

- 每个脚本顶部写中文模块 docstring：说明是第几步、完整处理链条、运行方式和输出。
- Windows 控制台默认 GBK，脚本入口统一 `sys.stdout.reconfigure(encoding="utf-8")`。
- matplotlib 必须 `matplotlib.use("Agg")` 并设置 `Microsoft YaHei` 字体（默认 DejaVu Sans 无中文字形）。
- 路径用 `pathlib`；图表等实验输出统一放 `experiments/`。
- 注释解释设计动机和边界取舍（如防御性下混、补零），不复述代码。
- 后续新脚本沿用 `check_data.py`、`features.py` 的结构：常量大写集中定义、`main()` 入口、类型注解。

## 目录与仓库注意

- 项目根目录是 Git 仓库；`data/esc50/` 是克隆的 ESC-50 官方数据集仓库（自带 `.git`、`tests/`），只当数据源用，不要修改或在其中跑 git 命令。
- `.gitignore` 已排除 `data/`、`experiments/`、`__pycache__/`；`experiments/` 是实验输出目录，可再生，不是长期资产。
- 修改前先读对应脚本顶部 docstring 和 `实验文档.md`；跨数据处理、模型结构或评估逻辑的改动要同步更新实验文档。
