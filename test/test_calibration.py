"""逻辑回归校准器的单元测试（合成数据，不碰真实切片库）。"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import calibrate  # noqa: E402
import matcher  # noqa: E402

PASSED = 0
FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED
    if cond:
        PASSED += 1
    else:
        FAILED.append(f"{name}  {detail}")


# --------------------------------------------------------------------------
# 1. 训练：覆盖率越高越容易成功
# --------------------------------------------------------------------------
def make_dataset(n: int = 300, seed: int = 0):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        cov = rng.random()
        core = 1.0 if rng.random() > 0.5 else 0.0
        feats = [cov, cov * 0.9, cov * 0.5, core, 1 - cov, cov * 0.6]
        label = 1 if (cov > 0.6 and core) else 0
        if rng.random() < 0.1:               # 10% 噪声
            label = 1 - label
        X.append(feats)
        y.append(label)
    return X, y


def test_train():
    X, y = make_dataset()
    model = calibrate.train(X, y, epochs=800)

    check("训练：返回全部特征名", model["features"] == list(calibrate.FEATURES),
          str(model["features"]))
    check("训练：AUC 明显高于随机", model["auc"] > 0.85, str(model["auc"]))
    check("训练：覆盖率系数为正", model["weights"][0] > 0, str(model["weights"]))
    check("训练：log-loss 有限", 0 < model["log_loss"] < 1, str(model["log_loss"]))

    hi = calibrate.predict_proba(model, [1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    lo = calibrate.predict_proba(model, [0.0, 0.0, 0.0, 0.0, 1.0, 0.2])
    check("预测：高覆盖 > 低覆盖", hi > lo, f"{hi:.3f} vs {lo:.3f}")
    check("预测：输出在 0~1 之间", 0 <= lo <= 1 and 0 <= hi <= 1, f"{lo:.3f},{hi:.3f}")

    # 只有一个类别时必须拒绝训练，而不是给出一堆废系数
    try:
        calibrate.train([[0.5] * 6] * 10, [1] * 10)
        ok = False
    except ValueError:
        ok = True
    check("训练：单类别时拒绝", ok)


# --------------------------------------------------------------------------
# 2. 特征提取
# --------------------------------------------------------------------------
def test_features():
    result = {
        "coverage": 0.75, "precision": 1.0, "jaccard": 0.75,
        "core_ok": True, "shared": ["P3-1", "R1-1"], "missing": ["E2-1", "N2-3"],
    }
    feats = calibrate.features_of(result)
    check("特征：维度正确", len(feats) == len(calibrate.FEATURES), str(len(feats)))
    check("特征：coverage 原样", feats[0] == 0.75, str(feats[0]))
    check("特征：core_ok 转成 1", feats[3] == 1.0, str(feats[3]))
    check("特征：缺口比例 2/(2+2)=0.5", feats[4] == 0.5, str(feats[4]))
    check("特征：跨组数 2/5=0.4", abs(feats[5] - 0.4) < 1e-9, str(feats[5]))


# --------------------------------------------------------------------------
# 3. 训练集构造
# --------------------------------------------------------------------------
def test_build_training_set():
    slices = [
        {"condition_group": ["P3-1", "E2-1", "R1-1"], "core_conditions": [],
         "cases": [{"label": "甲", "outcome": "success"}], "strategies": [], "resources": []},
        {"condition_group": ["E3-1", "E4-1", "E1-1"], "core_conditions": [],
         "cases": [{"label": "乙", "outcome": "fail"}], "strategies": [], "resources": []},
    ]
    for s in slices:
        s.update({"id": "x", "unknown_conditions": [], "task_type": None,
                  "industry": None, "source": None})

    X, y = calibrate.build_training_set(slices)
    check("构造：有样本产生", len(X) > 0, str(len(X)))
    check("构造：正负样本都有", 0 < sum(y) < len(y), f"{sum(y)}/{len(y)}")
    check("构造：特征维度一致", all(len(row) == len(calibrate.FEATURES) for row in X))


# --------------------------------------------------------------------------
# 4. 与判定器集成
# --------------------------------------------------------------------------
def test_judge_integration():
    slices = matcher.load_slices()
    if not slices:
        check("集成：跳过（切片库为空）", True)
        return
    need = slices[0]["condition_group"]
    results = matcher.match(need, slices=slices)

    # 没有模型 → 走规则
    original = calibrate.load_model
    calibrate._MODEL_CACHE.update({"mtime": None, "model": None})
    calibrate.load_model = lambda path=None: None
    try:
        verdict = matcher.judge(results, need)
        check("判定：无模型时走规则", verdict["basis"] == "rules", str(verdict["basis"]))
        check("判定：无模型时无概率", verdict["probability"] is None, str(verdict["probability"]))

        # 有模型 → 走概率
        model = {
            "features": list(calibrate.FEATURES),
            "weights": [3.0, 1.0, 0.5, 1.0, -2.0, 0.5],
            "intercept": -1.0,
            "n_samples": 100, "n_success": 60, "n_fail": 40,
            "auc": 0.9, "log_loss": 0.3,
        }
        calibrate.load_model = lambda path=None: model
        verdict2 = matcher.judge(results, need)
        check("判定：有模型时走概率", verdict2["basis"] == "calibrated", str(verdict2["basis"]))
        check("判定：给出概率", verdict2["probability"] is not None, str(verdict2["probability"]))
    finally:
        calibrate.load_model = original
        calibrate._MODEL_CACHE.update({"mtime": None, "model": None})


if __name__ == "__main__":
    test_train()
    test_features()
    test_build_training_set()
    test_judge_integration()

    print(f"通过 {PASSED} 项" + (f"，失败 {len(FAILED)} 项" if FAILED else ""))
    for f in FAILED:
        print("  FAIL:", f)
    sys.exit(0 if not FAILED else 1)
