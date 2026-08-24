"""训练脚本（LSTM 时序项目第 5 步）

流程：
  1. 单 batch 过拟合检查：32 条样本反复学，loss 压不到接近 0 说明前向/损失/反传有 bug
  2. 全量训练：fold 2-5 共 320 条，固定轮数训练到底
  3. 每轮在 fold 1 上记录准确率，只画曲线观察，不做提前停止或选模型
     （用评估集结果指导训练决策，等于把它掺进训练，数字会偏乐观）

运行：python train.py
输出：experiments/lstm_esc10.pt（权重+配置）、experiments/train_curves.png
"""
import sys
import time
from pathlib import Path

import matplotlib
import torch
from torch import nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")  # 只存图不弹窗，命令行/无界面环境必须
# Windows 自带微软雅黑；matplotlib 默认 DejaVu Sans 没有中文字形，不设会画成方块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False  # 负号显示修复（中文字体的老问题）
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

# 本目录下的兄弟模块：直接按模块名导入（运行 .py 时脚本所在目录自动进 sys.path）
from dataset import load_split, make_loader
from model import LSTMSoundClassifier

EXPERIMENTS_DIR = Path(__file__).parent / "experiments"
CKPT_PATH = EXPERIMENTS_DIR / "lstm_esc10.pt"
CURVE_PATH = EXPERIMENTS_DIR / "train_curves.png"

SEED = 42
LR = 1e-3  # 学习率：Adam 默认量级；400 条的小任务不需要调参花样
EPOCHS = 60  # 固定轮数；曲线会显示何时开始过拟合，这正是要观察的现象
OVERFIT_STEPS = 400  # 单 batch 检查步数：32 条样本应能被完全记住
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 本机有 GPU 就用


def overfit_single_batch() -> bool:
    """管线自检（冒烟测试）：一个 batch 反复学到 100% 才继续全量训练

    原理：模型有 10 万参数，记忆 32 条样本绰绰有余。如果几百步后
    loss 还压不下去，说明问题不在"学不动"，而在管线本身有 bug
    （数据形状错、loss 接错、梯度没回传等）——先修管线再谈训练。
    """
    split = load_split()
    # next(iter(loader)) 取第一个 batch：iter 把 DataLoader 变成迭代器，
    # next 吐出第一个 (x, y) 元组，x [32,501,64]、y [32]
    x, y = next(iter(make_loader(split.x_train, split.y_train, is_train=True)))
    x, y = x.to(DEVICE), y.to(DEVICE)

    model = LSTMSoundClassifier().to(DEVICE)  # 检查用全新模型，不带污染
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    model.train()  # 切换训练模式（本模型没有 dropout/batchnorm，实为惯例）
    final_loss = 0.0
    for _ in range(OVERFIT_STEPS):
        # —— 下面五行是 PyTorch 训练的"标准五步"，之后到处都是它 ——
        optimizer.zero_grad()  # 1) 清空上一步残留的梯度（PyTorch 默认累加，不清会越滚越大）
        loss = loss_fn(model(x), y)  # 2) 前向算预测 + 用损失函数对比真实标签
        loss.backward()  # 3) 反向传播：算出每个参数对 loss 的梯度
        optimizer.step()  # 4) 优化器按梯度和学习率更新参数
        # （5 是观察：把 loss 从计算图里取出来变成 Python 数字）
        final_loss = loss.item()  # .item()：单元素张量 → Python float，不带梯度

    with torch.no_grad():  # 检查阶段只推理不训练，禁用梯度记录
        acc = (model(x).argmax(dim=1) == y).float().mean().item()
        # argmax(dim=1)：每行 logits 取最大值下标 = 预测类别；
        # == y 得 [True/False]，转 float 后取均值 = 答对比例
    passed = acc == 1.0 and final_loss < 0.1
    print(f"[单 batch 过拟合检查] {OVERFIT_STEPS} 步后 loss {final_loss:.4f} / acc {acc:.0%} → {'PASS' if passed else 'FAIL'}")
    return passed


@torch.no_grad()  # 装饰器：整个函数内不建计算图（评估不需要梯度，省内存提速）
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """在给定数据上算 (平均 loss, 准确率)，全程不更新参数"""
    model.eval()  # 切换评估模式（对无 dropout/batchnorm 的模型同样是惯例）
    loss_fn = nn.CrossEntropyLoss(reduction="sum")  # sum：batch 内 loss 求和而非求平均，
    # 因为最后一个 batch 可能不足 32 条，先加总再除以总条数才公平
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        total_loss += loss_fn(logits, y).item()
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()  # numel = 该 batch 的样本条数
    return total_loss / total, correct / total


def main() -> None:
    torch.manual_seed(SEED)  # 固定模型初始化与洗牌的随机性 → 结果可复现
    split = load_split()
    train_loader = make_loader(split.x_train, split.y_train, is_train=True)
    eval_loader = make_loader(split.x_eval, split.y_eval, is_train=False)

    if not overfit_single_batch():
        sys.exit("单 batch 检查未通过，停止训练，先排查管线再回来")

    model = LSTMSoundClassifier().to(DEVICE)
    # Adam：自适应学习率的优化器，对学习率不敏感，小任务首选；
    # 要训练的参数通过 model.parameters() 一并交给它
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # CrossEntropyLoss = log_softmax + NLLLoss 的合体：
    # 输入是"原始 logits"，模型末尾不需要也不应该再接 softmax
    loss_fn = nn.CrossEntropyLoss()

    # 用字典收每轮指标，最后统一画曲线
    history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "eval_acc": []}
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:  # 一个 epoch = 把 320 条按 batch 全过一遍（10 个 batch）
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)  # 默认 reduction="mean"：batch 内平均 loss
            loss.backward()
            optimizer.step()
            # batch 平均 loss × 条数 = 该 batch 的 loss 总量，累加后再除总条数
            # 才是真正的"每样本平均"（最后一个 batch 可能只有 16 条）
            running_loss += loss.item() * y.numel()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.numel()

        # 每轮在 fold 1 上量一次：只记录画曲线，不做任何训练决策
        # （拿它挑最好的轮次保存 = 变相用考试卷刷题，数字会虚高）
        eval_loss, eval_acc = evaluate(model, eval_loader)
        history["train_loss"].append(running_loss / total)
        history["train_acc"].append(correct / total)
        history["eval_acc"].append(eval_acc)
        if epoch == 1 or epoch % 10 == 0:  # 每 10 轮打一行，刷屏没有信息量
            print(f"epoch {epoch:3d} | train loss {history['train_loss'][-1]:.4f} | train acc {history['train_acc'][-1]:.0%} | eval acc {eval_acc:.0%}")

    print(f"训练完成：{EPOCHS} 轮耗时 {time.perf_counter() - t0:.1f}s")
    print(f"最终 train acc {history['train_acc'][-1]:.0%} / eval acc {history['eval_acc'][-1]:.0%}（全程最高 eval acc {max(history['eval_acc']):.0%}，仅观察用）")

    # ---- 保存 checkpoint：存"参数字典"而不是整个 model 对象 ----
    # state_dict 只含权重张量，加载时先按 config 重建结构再灌权重；
    # 直接 torch.save(model) 会绑死类定义的代码路径，迁移/重构就坏
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {  # 结构参数随权重一起存，evaluate.py 无需硬编码就能重建
                "input_dim": model.lstm.input_size,
                "hidden_dim": model.lstm.hidden_size,
                "num_classes": model.head.out_features,
                "num_layers": model.lstm.num_layers,
            },
            "class_names": split.class_names,  # 标签 → 类别名 的映射也存进去
        },
        CKPT_PATH,
    )
    print(f"模型已保存：{CKPT_PATH}")

    # ---- 画曲线：左图 loss 看收敛，右图两条 acc 看过拟合的"张口" ----
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    ax_loss.plot(history["train_loss"])
    ax_loss.set_title("训练 loss")
    ax_loss.set_xlabel("epoch")
    ax_acc.plot(history["train_acc"], label="train acc")
    ax_acc.plot(history["eval_acc"], label="eval acc")  # 两条线的间距 = 过拟合程度
    ax_acc.set_title("准确率")
    ax_acc.set_xlabel("epoch")
    ax_acc.legend()
    fig.suptitle("ESC-10 教学闭环：fold 2-5 训练 / fold 1 评估")
    fig.tight_layout()  # 自动调边距，防止标题重叠
    fig.savefig(CURVE_PATH, dpi=150)
    plt.close(fig)  # 用完关掉，长脚本里不关会累积内存
    print(f"曲线已保存：{CURVE_PATH}")


if __name__ == "__main__":
    main()
