"""接口层测试：限流、历史上下文、条件合并。不需要启动服务。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import main  # noqa: E402

PASSED = 0
FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED
    if cond:
        PASSED += 1
    else:
        FAILED.append(f"{name}  {detail}")


# --------------------------------------------------------------------------
# 1. 滑动窗口限流
# --------------------------------------------------------------------------
def test_rate_limit():
    limit = main.RATE_LIMIT
    main._buckets.clear()

    allowed = [main.allow_request("1.2.3.4", now=1000.0 + i) for i in range(limit + 5)]
    check("限流：前 N 次放行", all(allowed[:limit]), str(allowed[:5]))
    check("限流：第 N+1 次开始拒绝", allowed[limit] is False, str(allowed[limit]))

    # 窗口滑过后恢复
    later = 1000.0 + main.RATE_WINDOW + 1
    check("限流：窗口过期后恢复", main.allow_request("1.2.3.4", now=later) is True)

    # 不同 IP 互不影响
    main._buckets.clear()
    for i in range(limit):
        main.allow_request("9.9.9.9", now=500.0 + i)
    check("限流：不同 IP 独立计数", main.allow_request("8.8.8.8", now=600.0) is True)

    # 关闭开关
    original = main.RATE_LIMIT
    main.RATE_LIMIT = 0
    try:
        check("限流：置 0 时关闭", main.allow_request("x", now=1.0) is True)
    finally:
        main.RATE_LIMIT = original
        main._buckets.clear()


# --------------------------------------------------------------------------
# 2. 会话状态：记住已确认的条件
# --------------------------------------------------------------------------
def test_conversation_state():
    main.clear_conditions("c1")
    check("状态：没记录时返回空", main.prior_conditions("c1") == [], str(main.prior_conditions("c1")))

    main.remember_conditions("c1", ["P3-1", "E2-1"])
    check("状态：能读回已记录的条件",
          main.prior_conditions("c1") == ["P3-1", "E2-1"], str(main.prior_conditions("c1")))

    main.remember_conditions("c2", ["N2-3"])
    check("状态：不同会话互不干扰", main.prior_conditions("c1") == ["P3-1", "E2-1"],
          str(main.prior_conditions("c1")))

    check("状态：空会话 ID 返回空", main.prior_conditions("") == [])

    main.clear_conditions("c1")
    check("状态：清除后为空", main.prior_conditions("c1") == [])

    # 过期
    main.remember_conditions("c3", ["F1-1"])
    main._states["c3"]["ts"] -= main.STATE_TTL + 10
    check("状态：过期自动失效", main.prior_conditions("c3") == [], str(main.prior_conditions("c3")))
    main._states.clear()


# --------------------------------------------------------------------------
# 3. 条件合并（关键词兜底路径）
# --------------------------------------------------------------------------
def test_resolve_with_history():
    original_available = main.llm.available
    main.llm.available = lambda: False        # 强制走关键词兜底
    try:
        parsed = main.resolve_conditions("市场完全没人听说过我们，客户对价格也很敏感")
        ids = parsed["conditions"]
        check("抽取：单句来源是 keyword", parsed["source"] == "keyword", parsed["source"])
        check("抽取：单句能抽出条件", len(ids) >= 1, str(ids))
        check("抽取：单句没有否定项", parsed["negated"] == [], str(parsed["negated"]))
        check("抽取：返回行业字段", "industry" in parsed, str(parsed.get("industry")))

        # 行业兜底识别
        opts = main.matcher.industries()
        check("行业：能识别长名", main.guess_industry("我们是做光伏的", opts) == "光伏制造",
              str(main.guess_industry("我们是做光伏的", opts)))
        check("行业：能识别短名", main.guess_industry("做咖啡连锁生意", opts) == "咖啡连锁",
              str(main.guess_industry("做咖啡连锁生意", opts)))
        check("行业：没提到就是 None", main.guess_industry("今天天气不错", opts) is None,
              str(main.guess_industry("今天天气不错", opts)))

        # 模拟两轮：服务端合并
        main.clear_conditions("merge-test")
        main.remember_conditions("merge-test", ids)
        ids2 = main.resolve_conditions("我们是跨行业进入的，技术工程化良率一直上不去")["conditions"]
        merged = sorted(set(ids) | set(ids2))
        main.remember_conditions("merge-test", merged)
        check("合并：第二轮条件变多", len(merged) > len(ids), f"{len(merged)} vs {len(ids)}")
        check("合并：第一轮的条件没丢", set(ids) <= set(main.prior_conditions("merge-test")),
              str(main.prior_conditions("merge-test")))
        main.clear_conditions("merge-test")
    finally:
        main.llm.available = original_available


# --------------------------------------------------------------------------
# 4. 入参模型
# --------------------------------------------------------------------------
def test_models():
    req = main.ChatReq(message="你好")
    check("入参：reset 默认 False", req.reset is False, str(req.reset))
    check("入参：mode 默认 match", req.mode == "match", req.mode)
    req2 = main.ChatReq(message="x", reset=True, history=[{"role": "user", "content": "y"}])
    check("入参：reset 可置真", req2.reset is True)


if __name__ == "__main__":
    test_rate_limit()
    test_conversation_state()
    test_resolve_with_history()
    test_models()

    print(f"通过 {PASSED} 项" + (f"，失败 {len(FAILED)} 项" if FAILED else ""))
    for f in FAILED:
        print("  FAIL:", f)
    sys.exit(0 if not FAILED else 1)
