"""模型定义（LSTM 时序项目第 4 步）

结构：nn.LSTM 沿 T=501 逐帧扫描 64 维 log-Mel 帧
  → 取最后隐状态 h_n（顺序看完全部 501 帧后的整段"总结表示"）
  → 线性层映射到 10 类 logits。

为什么取 h_n 而不是对 output 做平均：分类需要的是整段音频的总括表示，
最后一步隐状态已经顺序累积了全部帧的信息；单层单向时 output[:, -1] 与
h_n[0] 是同一个东西，main() 会实际验证这一点。

运行：python model.py（只做 shape 自检，不训练）
"""
import sys

import torch
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")

# ---- 结构超参数：小数据任务刻意保持小模型 ----
INPUT_DIM = 64  # 每帧特征维度 = Mel 带数（与 features.py 的 N_MELS 对应）
HIDDEN_DIM = 128  # 隐状态宽度：400 条数据的小任务，128 够表达又不易过拟合
NUM_CLASSES = 10  # ESC-10 类别数
NUM_LAYERS = 1  # 单层：门机制与隐状态演化是教学焦点；多层时层间 dropout 才有意义


class LSTMSoundClassifier(nn.Module):
    """log-Mel [B, T, F] → 10 类 logits

    PyTorch 自定义模型的固定套路（跟小土堆课程里一致的写法）：
    __init__ 里声明"有哪些层"，forward 里写"数据怎么流过这些层"。
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_classes: int = NUM_CLASSES,
        num_layers: int = NUM_LAYERS,
    ) -> None:
        # 默认参数取自顶部常量；显式传参可以覆盖——
        # evaluate.py 从 checkpoint 读回配置时就是靠这些参数名重建模型
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,  # 每个输入时间步的维度：64（一个 Mel 帧）
            hidden_size=hidden_dim,  # 隐状态 h_t 的维度：128
            num_layers=num_layers,  # LSTM 堆叠层数；1 = 单层
            batch_first=True,  # 输入形状约定为 (batch, time, feature)，
            # 与特征的 [T, F] 布局对齐；不设的话是 (time, batch, feature)，容易踩坑
        )
        # 分类头：把 128 维隐状态映射到 10 个类别的原始得分（logits）
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 501, 64] —— batch 里每条音频是 501 帧 × 64 带
        #
        # LSTM 逐帧循环 501 步：第 t 步吃进第 t 帧和上一步的隐状态，
        # 吐出新的 h_t / c_t。返回三样东西：
        #   output [B, 501, 128]：每一步上层 h_t 的完整序列（每个时间步都有）
        #   h_n    [层数, B, 128]：最后一步（t=501）各层的隐状态
        #   c_n    [层数, B, 128]：最后一步的细胞状态（LSTM 的"长期记忆带"）
        output, (h_n, c_n) = self.lstm(x)
        # 分类只要"看完全部帧之后"的总括表示：
        # h_n[-1] = 最上层 LSTM 在最后一步的隐状态（多层时只有最上层接了全程信息）
        logits = self.head(h_n[-1])  # [B, 128] → [B, 10]
        return logits


def main() -> None:
    """shape 自检：用随机假数据过一遍前向，打印每个张量的形状"""
    torch.manual_seed(42)  # 固定随机种子 → randn 生成的假数据可复现
    model = LSTMSoundClassifier()
    x = torch.randn(8, 501, INPUT_DIM)  # 假 batch：8 条 × 501 帧 × 64 带

    with torch.no_grad():  # 只做前向不训练，不需要记录梯度 → 省内存也更快
        logits = model(x)  # 走完整前向（LSTM + 分类头）
        output, (h_n, c_n) = model.lstm(x)  # 单独调用 LSTM 层，拿到中间量做展示

    print(f"输入 {tuple(x.shape)} → logits {tuple(logits.shape)}")
    print(f"LSTM 输出：output {tuple(output.shape)} / h_n {tuple(h_n.shape)} / c_n {tuple(c_n.shape)}")
    # 单层单向时 output 的最后一步就是 h_n 的第 0 层——同一个数。
    # 用 allclose（带容差的浮点相等）而不是 ==：浮点运算顺序不同会有 1e-7 级误差
    is_close = torch.allclose(output[:, -1], h_n[0], atol=1e-6)
    print(f"单层单向时 output[:, -1] == h_n[0]：{is_close}（多层时只有 h_n[-1] 对应最后一步）")
    # numel = number of elements：所有参数张量的元素总数。
    # 320 条训练样本下 10 万参数规模适中——参数远多于样本时更容易过拟合
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量 {n_params:,}（320 条训练样本下规模适中）")


if __name__ == "__main__":
    main()
