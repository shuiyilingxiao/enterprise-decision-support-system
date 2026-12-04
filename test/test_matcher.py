"""matcher.py 的单元测试（不依赖 pytest，直接 python tests/test_matcher.py 运行）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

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
# 1. 归一化
# --------------------------------------------------------------------------
def test_normalize():
    raw = {
        "condition_group": ["p3-1", "E2-1", "e2-1", "UNKNOWN-9"],
        "strategies": ["纯文本策略", {"text": "带 ID 的策略", "id": "s-x"}],
        "cases": [{"label": "索非布韦", "year": 2011, "outcome": "success"}, "只给名字"],
    }
    item = matcher.normalize_slice(raw, index=7)

    check("归一化：ID 去重并大写", item["condition_group"] == ["P3-1", "E2-1"],
          str(item["condition_group"]))
    check("归一化：未知条件被单独标出", item["unknown_conditions"] == ["UNKNOWN-9"],
          str(item["unknown_conditions"]))
    check("归一化：字符串策略转成 dict", len(item["strategies"]) == 2, str(item["strategies"]))
    check("归一化：策略有稳定 ID", all(s["id"] for s in item["strategies"]), str(item["strategies"]))
    check("归一化：缺 id 时自动补", item["id"] == "slice-0007", item["id"])
    check("归一化：字符串案例也能吃", item["cases"][1]["label"] == "只给名字",
          str(item["cases"]))


# --------------------------------------------------------------------------
# 2. 读取
# --------------------------------------------------------------------------
def test_load():
    slices = matcher.load_slices()
    check("读取：至少 1 条切片", len(slices) >= 1, f"共 {len(slices)} 条")
    check("读取：每条都有 condition_group", all(s["condition_group"] for s in slices))

    empty = matcher.load_slices(ROOT / "data" / "不存在的文件.jsonl")
    check("读取：文件不存在返回空列表", empty == [], str(empty))


# --------------------------------------------------------------------------
# 3. 匹配
# --------------------------------------------------------------------------
def test_match():
    slices = matcher.load_slices()
    first = slices[0]
    need = first["condition_group"]

    results = matcher.match(need)
    check("匹配：完全命中时排第一", results and results[0]["id"] == first["id"],
          str([r["id"] for r in results]))
    check("匹配：完全命中覆盖率 100%", results and results[0]["coverage"] == 1.0,
          str(results[0]["coverage"] if results else None))
    check("匹配：完全命中无缺口", results and results[0]["missing"] == [],
          str(results[0]["missing"] if results else None))

    partial = matcher.match(need[:2])
    check("匹配：只给一半条件仍能命中", partial and partial[0]["id"] == first["id"],
          str([r["id"] for r in partial]))
    check("匹配：缺口计算正确", partial and set(partial[0]["missing"]) == set(need[2:]),
          str(partial[0]["missing"] if partial else None))
    check("匹配：缺口带中文名", partial and len(partial[0]["missing_names"]) == len(need[2:]),
          str(partial[0]["missing_names"] if partial else None))

    none = matcher.match(["F1-1"])
    check("匹配：完全不相关时无候选", none == [] or all(r["coverage"] < 0.5 for r in none),
          str([(r["id"], r["coverage"]) for r in none]))

    check("匹配：空条件返回空", matcher.match([]) == [])
    check("匹配：top_k 生效", len(matcher.match(need, top_k=1)) <= 1)


# --------------------------------------------------------------------------
# 4. 硬约束 + 差距明细（不再做"可用/不可用"判定）
# --------------------------------------------------------------------------
def test_hard_constraints():
    slices = matcher.load_slices()
    need = slices[0]["condition_group"]

    # 没有硬约束时，与软匹配结果一致
    res = matcher.search(need)
    check("检索：无硬约束时全通过", res["excluded"] == [], str(res["excluded"]))
    check("检索：返回 matched 列表", isinstance(res["matched"], list) and res["matched"])

    # 硬约束一：用户点名必须具备的条件，案例没有 → 排除
    res2 = matcher.search(need, must_conditions=["F1-1"])
    check("硬约束：案例不含用户必选项 → 被排除",
          any(e["reason"] == "must_not_covered" for e in res2["excluded"]),
          str(res2["excluded"][:2]))
    check("硬约束：通过筛选的案例都含该必选项",
          all("F1-1" in set(r["shared"]) | set(r["missing"]) for r in res2["matched"]),
          str(len(res2["matched"])))
    check("硬约束：被排除的案例都给出了缺失项",
          all(e["missing"] for e in res2["excluded"]),
          str(len(res2["excluded"])))

    # 硬约束二：案例标为必需的条件，用户不具备 → 排除
    hard = matcher.normalize_slice({
        "id": "slice-hard",
        "condition_group": ["P3-1", "E2-1", "R1-1"],
        "required_conditions": ["R1-1"],
        "cases": [{"label": "硬约束案例", "outcome": "success"}],
    }, index=50)
    res3 = matcher.search(["P3-1", "E2-1"], slices=[hard])
    check("硬约束：案例必备条件不满足 → 被排除",
          any(e["reason"] == "required_not_met" for e in res3["excluded"]),
          str(res3["excluded"]))

    res4 = matcher.search(["P3-1", "E2-1", "R1-1"], slices=[hard])
    check("硬约束：条件齐备后进入候选", len(res4["matched"]) == 1, str(res4["excluded"]))


def test_gap_details():
    slices = matcher.load_slices()
    need = slices[0]["condition_group"]
    results = matcher.match(need, slices=slices)
    gap = matcher.gap_details(results[0])

    check("差距：条件项数量 = 满足 + 缺少",
          len(gap["conditions"]) == len(results[0]["shared"]) + len(results[0]["missing"]),
          str(len(gap["conditions"])))
    check("差距：已满足项差距为 0",
          all(x["gap"] == 0 for x in gap["conditions"] if x["status"] == "satisfied"))
    check("差距：缺少项差距为 1",
          all(x["gap"] == 1 for x in gap["conditions"] if x["status"] == "missing"))
    check("差距：条件差距率在 0~1 之间",
          gap["condition_gap_rate"] is None or 0 <= gap["condition_gap_rate"] <= 1,
          str(gap["condition_gap_rate"]))
    check("差距：可比较项计数正确",
          gap["comparable"] == len(gap["conditions"]) + len(gap["resources"]),
          str(gap["comparable"]))

    # 展示门槛：项数不足时不给百分比
    small = matcher.gap_details({"shared": ["P3-1"], "missing": [], "resources": []})
    check("差距：项数不足时不显示百分比", small["show_rates"] is False, str(small))

    # 模块里不应再有"判定"入口
    check("判定：judge 已移除", not hasattr(matcher, "judge"))


# --------------------------------------------------------------------------
# 5. 辅助
# --------------------------------------------------------------------------
def test_helpers():
    slices = matcher.load_slices()
    item = matcher.normalize_slice({**slices[0], "resources": ["资金", "并购团队"]}, index=1)
    result = matcher.score_slice(set(item["condition_group"]), item)

    gap = matcher.resource_gap(result, [])
    check("资源缺口：没提供时全部列出", gap == ["资金", "并购团队"], str(gap))
    gap2 = matcher.resource_gap(result, ["资金"])
    check("资源缺口：已提供的会被剔除", gap2 == ["并购团队"], str(gap2))

    text = matcher.explain_slice(result)
    check("解释：包含覆盖率", "覆盖率" in text, text)
    check("解释：包含案例名", "索非布韦" in text, text)


# --------------------------------------------------------------------------
# 6. 顺序：按条件表固定顺序
# --------------------------------------------------------------------------
def test_sort_ids():
    from condition import sort_ids

    check("顺序：F→N→P→R→E", sort_ids(["E7-3", "F1-1", "N2-3"]) == ["F1-1", "N2-3", "E7-3"],
          str(sort_ids(["E7-3", "F1-1", "N2-3"])))
    check("顺序：同组按序号", sort_ids(["F2-3", "F1-2", "F1-1"]) == ["F1-1", "F1-2", "F2-3"],
          str(sort_ids(["F2-3", "F1-2", "F1-1"])))
    check("顺序：去重", sort_ids(["F1-1", "f1-1", "F1-1"]) == ["F1-1"],
          str(sort_ids(["F1-1", "f1-1", "F1-1"])))
    check("顺序：丢弃未知 ID", sort_ids(["ABC-9", "F1-1", ""]) == ["F1-1"],
          str(sort_ids(["ABC-9", "F1-1", ""])))


# --------------------------------------------------------------------------
# 7. 抽取结果的归一化（用桩替代真实模型调用）
# --------------------------------------------------------------------------
def test_extract_normalize():
    import llm
    from condition import sort_ids

    original = llm._structured
    eight = ["E7-3", "F1-1", "N2-3", "P1-1", "R1-1", "F2-1", "N1-1", "P2-1"]
    try:
        llm._structured = lambda *a, **k: {
            "hits": eight,
            "summary": "测试",
            "evidence": {"F1-1": "原话一", "E7-3": "原话二", "XYZ-9": "无效ID"},
        }
        out = llm.extract_conditions("任意文本")
        check("抽取：8 个条件不被截断", len(out["hits"]) == 8, str(out["hits"]))
        check("抽取：纯 ID 数组", all(isinstance(h, str) for h in out["hits"]), str(out["hits"]))
        check("抽取：按条件表顺序", out["hits"] == sort_ids(eight), str(out["hits"]))
        check("抽取：evidence 透传", out["evidence"].get("F1-1") == "原话一", str(out["evidence"]))
        check("抽取：evidence 丢弃表外 ID", "XYZ-9" not in out["evidence"], str(out["evidence"]))
        check("抽取：没有 negated 时为空", out["negated"] == [], str(out["negated"]))

        # 对象写法也要兼容
        llm._structured = lambda *a, **k: {
            "hits": [{"id": "F1-1", "evidence": "原话"}, {"id": "N3-1"}],
        }
        obj_out = llm.extract_conditions("任意文本")
        check("抽取：兼容对象写法", obj_out["hits"] == ["F1-1", "N3-1"], str(obj_out["hits"]))

        # 没有 evidence 字段
        llm._structured = lambda *a, **k: {"hits": ["F1-1"]}
        out2 = llm.extract_conditions("任意文本")
        check("抽取：没有 evidence 也不报错", out2["evidence"] == {}, str(out2))
        check("抽取：summary 缺省为空串", out2["summary"] == "", str(out2["summary"]))

        # 模型跑飞，返回 45 条
        llm._structured = lambda *a, **k: {"hits": list(matcher.CONDITION_NAMES)}
        wild = llm.extract_conditions("任意文本")
        check("抽取：跑飞时被截到 12 条", len(wild["hits"]) == 12, str(len(wild["hits"])))

        # 否定项：解析出来，且不能同时出现在 hits 里
        llm._structured = lambda *a, **k: {
            "hits": ["F1-1"],
            "negated": ["R1-1", "F1-1", "BAD-9"],
        }
        neg = llm.extract_conditions("其实我们没有渠道问题")
        check("抽取：negated 解析正确", neg["negated"] == ["R1-1"], str(neg["negated"]))
        check("抽取：negated 里剔除 hits 中已有的", "F1-1" not in neg["negated"], str(neg["negated"]))

        # 资源抽取
        llm._structured = lambda *a, **k: {
            "hits": ["F1-1"],
            "resources": ["200 万预算", {"name": "3 人团队"}, "200 万预算", ""],
        }
        res = llm.extract_conditions("我们有 200 万预算，3 个人")
        check("抽取：资源去重并解析对象", res["resources"] == ["200 万预算", "3 人团队"],
              str(res["resources"]))

        # 行业抽取：不在候选清单里的行业要丢弃
        llm._structured = lambda *a, **k: {"hits": ["F1-1"], "industry": "航天航空"}
        ind = llm.extract_conditions("我们是航天航空的", industry_options=["光伏制造", "咖啡连锁"])
        check("抽取：编造的行业被丢弃", ind["industry"] is None, str(ind["industry"]))
    finally:
        llm._structured = original


# --------------------------------------------------------------------------
# 6. 资源组
# --------------------------------------------------------------------------
def test_resources():
    # 字符串 / 数组 / 对象 / 资源组 四种写法都要能读
    a = matcher.normalize_slice({"condition_group": ["F1-1"], "resources": "资金"}, 1)
    check("资源：单个字符串", a["resources"] == ["资金"], str(a["resources"]))

    b = matcher.normalize_slice({"condition_group": ["F1-1"], "resources": ["资金", "并购团队"]}, 2)
    check("资源：字符串数组", b["resources"] == ["资金", "并购团队"], str(b["resources"]))

    c = matcher.normalize_slice({
        "condition_group": ["F1-1"],
        "resource_group": [{"name": "资金", "amount": "5000万"}],
    }, 3)
    check("资源：对象带数量", c["resources"] == ["资金 5000万"], str(c["resources"]))

    d = matcher.normalize_slice({
        "condition_group": ["F1-1"],
        "resource_groups": {"资金": ["自有资金", "融资"], "团队": ["并购团队"]},
    }, 4)
    check("资源：按组嵌套", set(d["resources"]) == {"自有资金", "融资", "并购团队"},
          str(d["resources"]))

    e = matcher.normalize_slice({"condition_group": ["F1-1"], "resources": ["资金", "资金"]}, 5)
    check("资源：去重", e["resources"] == ["资金"], str(e["resources"]))

    # 宽松比对
    result = {"resources": ["资金", "并购团队", "冷链物流"]}
    check("缺口：完全没给 → 全部列出",
          matcher.resource_gap(result, []) == ["资金", "并购团队", "冷链物流"])
    check("缺口：给了更具体的一版也算覆盖",
          matcher.resource_gap(result, ["启动资金"]) == ["并购团队", "冷链物流"],
          str(matcher.resource_gap(result, ["启动资金"])))
    check("缺口：带空格标点也能对上",
          matcher.resource_gap({"resources": ["并购 团队"]}, ["并购团队"]) == [],
          str(matcher.resource_gap({"resources": ["并购 团队"]}, ["并购团队"])))
    check("缺口：真缺的仍然报出来",
          matcher.resource_gap(result, ["资金", "并购团队"]) == ["冷链物流"],
          str(matcher.resource_gap(result, ["资金", "并购团队"])))


# --------------------------------------------------------------------------
# 8. 切片缓存
# --------------------------------------------------------------------------
def test_cache():
    slices_a = matcher.load_slices()
    slices_b = matcher.load_slices()
    check("缓存：同一文件返回同一对象", slices_a is slices_b, f"{id(slices_a)} vs {id(slices_b)}")

    # 改一下 mtime，缓存应失效
    path = matcher.DATA_FILE
    if path.exists():
        before = slices_a
        import os
        import time as _t

        _t.sleep(0.01)
        os.utime(path, None)
        after = matcher.load_slices()
        check("缓存：文件更新后重新解析", after is not before, "仍是同一对象")


if __name__ == "__main__":
    test_normalize()
    test_load()
    test_match()
    test_hard_constraints()
    test_gap_details()
    test_helpers()
    test_resources()
    test_sort_ids()
    test_extract_normalize()
    test_cache()

    print(f"通过 {PASSED} 项" + (f"，失败 {len(FAILED)} 项" if FAILED else ""))
    for f in FAILED:
        print("  FAIL:", f)
    sys.exit(0 if not FAILED else 1)

