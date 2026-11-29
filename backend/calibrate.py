"""逻辑回归校准器：把"相似度"换成"成功率"。

不依赖第三方库——纯标准库手写梯度下降。理由：
- 项目依赖只有 fastapi / uvicorn / requests，为一个两百行的模型引入 numpy/sklearn 不划算；
- 系数可读、过程可复现，方便写进论文；
- 样本量几百到几千，纯 Python 训练足够快（毫秒级）。

数据要求：≥ MIN_TRAIN 条带 outcome 标签的切片。
不足时训练拒绝执行，系统自动退回 matcher.judge() 里的规则判定。
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable, Sequence

MODEL_FILE = Path(__file__).resolve().parent.parent / "data" / "calibration.json"

MIN_TRAIN = 50          # 低于这个数不训练（2 条数据拟合出来的系数没有意义）
EPOCHS = 2000
LEARNING_RATE = 0.5
L2 = 1e-3

# 预测时用到的特征，顺序必须与训练完全一致
FEATURES = (
    "coverage",       # 切片所需条件被满足的比例
    "precision",      # 用户条件被用上的比例
    "jaccard",        # 交并比
    "core_ok",        # 核心条件是否齐备
    "missing_ratio",  # 缺口占所需条件的比例
    "group_span",     # 命中的条件覆盖了几个组（0~1）
)

# 概率阈值（替代原来手写的覆盖率阈值）
P_USABLE = 0.65
P_CONDITIONAL = 0.40

_MODEL_CACHE: dict = {"mtime": None, "model": None}


# --------------------------------------------------------------------------
# 特征
# --------------------------------------------------------------------------
def features_of(result: dict) -> list[float]:
    """从一条匹配结果里取特征。训练和预测必须走同一个函数。"""
    shared = [c for c in (result.get("shared") or []) if c]
    missing = result.get("missing") or []
    need_n = max(1, len(shared) + len(missing))
    groups = {c[0] for c in shared}
    return [
        float(result.get("coverage") or 0.0),
        float(result.get("precision") or 0.0),
        float(result.get("jaccard") or 0.0),
        1.0 if result.get("core_ok") else 0.0,
        len(missing) / need_n,
        len(groups) / 5.0,
    ]


# --------------------------------------------------------------------------
# 模型 IO
# --------------------------------------------------------------------------
def load_model(path: Path | str | None = None) -> dict | None:
    """读取模型；文件不存在或损坏返回 None（调用方退规则判定）。"""
    path = Path(path) if path else MODEL_FILE
    if not path.exists():
        return None

    mtime = path.stat().st_mtime
    if _MODEL_CACHE["mtime"] == mtime and _MODEL_CACHE["model"] is not None:
        return _MODEL_CACHE["model"]

    try:
        model = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not model.get("weights") or len(model["weights"]) != len(FEATURES):
        return None

    _MODEL_CACHE.update({"mtime": mtime, "model": model})
    return model


def save_model(model: dict, path: Path | str | None = None) -> Path:
    path = Path(path) if path else MODEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    _MODEL_CACHE.update({"mtime": path.stat().st_mtime, "model": model})
    return path


# --------------------------------------------------------------------------
# 预测
# --------------------------------------------------------------------------
def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def predict_proba(model: dict, features: Sequence[float]) -> float:
    z = model["intercept"] + sum(w * x for w, x in zip(model["weights"], features))
    return _sigmoid(z)


def predict(result: dict, path: Path | str | None = None) -> float | None:
    """给定一条匹配结果，返回成功率；没有模型时返回 None。"""
    model = load_model(path)
    if model is None:
        return None
    return round(predict_proba(model, features_of(result)), 4)


# --------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------
def train(
    X: list[list[float]],
    y: list[int],
    *,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    l2: float = L2,
) -> dict:
    """批量梯度下降 + L2；按类别频率做加权，避免"全是成功样本"时系数塌掉。"""
    if not X or len(X) != len(y):
        raise ValueError("训练数据为空或 X/y 长度不一致")

    n, d = len(X), len(X[0])
    n_pos = sum(1 for v in y if v == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"样本只有一个类别（成功 {n_pos} / 失败 {n_neg}），无法训练——"
            "需要至少若干条 outcome=fail 的切片"
        )

    # 类别均衡：失败样本少时给更高权重
    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * n_neg)
    weights = [0.0] * d
    intercept = 0.0

    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for xi, yi in zip(X, y):
            p = _sigmoid(intercept + sum(w * x for w, x in zip(weights, xi)))
            cw = w_pos if yi == 1 else w_neg
            err = (p - yi) * cw
            for j in range(d):
                grad_w[j] += err * xi[j]
            grad_b += err

        for j in range(d):
            weights[j] -= lr * (grad_w[j] / n + l2 * weights[j])
        intercept -= lr * grad_b / n

    probs = [_sigmoid(intercept + sum(w * x for w, x in zip(weights, xi))) for xi in X]
    return {
        "features": list(FEATURES),
        "weights": [round(w, 6) for w in weights],
        "intercept": round(intercept, 6),
        "n_samples": n,
        "n_success": n_pos,
        "n_fail": n_neg,
        "auc": round(auc(y, probs), 4),
        "log_loss": round(log_loss(y, probs), 4),
        "thresholds": {"usable": P_USABLE, "conditional": P_CONDITIONAL},
    }


def auc(y: Sequence[int], probs: Sequence[float]) -> float:
    """AUC = 随机取一正一负，正样本得分更高的概率（秩和法）。"""
    pairs = sorted(zip(probs, y), key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1

    n_pos = sum(1 for v in y if v == 1)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def log_loss(y: Sequence[int], probs: Sequence[float]) -> float:
    eps = 1e-12
    total = 0.0
    for yi, p in zip(y, probs):
        p = min(1 - eps, max(eps, p))
        total += -(yi * math.log(p) + (1 - yi) * math.log(1 - p))
    return total / len(y)


# --------------------------------------------------------------------------
# 用切片库构造训练集
# --------------------------------------------------------------------------
def build_training_set(slices: list[dict], seed: int = 7) -> tuple[list[list[float]], list[int]]:
    """把"切片 + 成败标签"变成"特征 + 标签"。

    没有真实查询日志，所以用**留出抽样**模拟用户：
    对每条切片，随机抽它 1~n 个条件当作"用户已知的信息"，
    标签沿用该切片的历史结果。

    这是个明确的假设：用户掌握的条件数与其成败独立。
    等有了真实对话日志，应该换成"真实查询 → 用户反馈"的样本。
    """
    from matcher import score_slice  # 延迟导入，避免与 matcher 循环依赖

    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []

    for item in slices:
        outcome = _outcome_of(item)
        if outcome not in {"success", "fail", "failure", "conditional"}:
            continue
        need = list(item.get("condition_group") or [])
        if len(need) < 2:
            continue

        label = 1 if outcome == "success" else 0
        for k in range(1, len(need) + 1):
            for _ in range(2):  # 每个 k 抽两次，增加样本多样性
                query = set(rng.sample(need, k))
                scored = score_slice(query, item)
                if scored is None:
                    continue
                X.append(features_of(scored))
                y.append(label)

    return X, y


def _outcome_of(item: dict) -> str | None:
    for case in item.get("cases") or []:
        if case.get("outcome"):
            return str(case["outcome"]).lower()
    return None


# --------------------------------------------------------------------------
# 命令行：train / status
# --------------------------------------------------------------------------
def main(argv: Iterable[str] | None = None) -> int:
    import sys

    try:
        from . import matcher
    except ImportError:
        import matcher

    args = list(argv if argv is not None else sys.argv[1:])
    slices = matcher.load_slices()
    labeled = [s for s in slices if _outcome_of(s)]

    if args and args[0] == "status":
        model = load_model()
        print(f"切片 {len(slices)} 条，其中有 outcome 标签的 {len(labeled)} 条")
        print(f"训练门槛 {MIN_TRAIN} 条")
        if model:
            print(f"已加载模型：{model['n_samples']} 样本，AUC {model['auc']}")
            for name, w in zip(model["features"], model["weights"]):
                print(f"  {name:<14} {w:+.4f}")
            print(f"  {'intercept':<14} {model['intercept']:+.4f}")
        else:
            print("尚未训练（系统当前走规则判定）")
        return 0

    if len(labeled) < MIN_TRAIN:
        print(f"拒绝训练：只有 {len(labeled)} 条带标签切片，需要 ≥ {MIN_TRAIN}。")
        print("系统继续使用规则判定。补齐数据后重跑：python -m calibrate")
        return 1

    X, y = build_training_set(slices)
    print(f"训练集：{len(X)} 个样本（成功 {sum(y)} / 失败 {len(y) - sum(y)}）")
    model = train(X, y)
    path = save_model(model)
    print(f"已保存 {path}")
    print(f"训练集 AUC {model['auc']}，log-loss {model['log_loss']}")
    for name, w in zip(model["features"], model["weights"]):
        print(f"  {name:<14} {w:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
