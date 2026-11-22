"""HEIT-DSS 主服务。

三条对外链路：
- /api/analyze   对话页统一入口，按 mode 分流（match / evaluate）
- /api/match     条件 → 历史切片（纯结构化）
- /api/evaluate  战略 → 可用性判定（纯结构化）

分工：大模型只负责"理解"和"解释"（llm.py），
匹配、打分、缺口、判定全部在 matcher.py 里用规则完成。
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:  # 兼容 `cd backend && uvicorn main:app` 与 `uvicorn backend.main:app`
    from . import llm, matcher
    from .auth import router as auth_router
    from .condition import CONDITION_NAMES, GROUP_NAMES, short_name, sort_ids
    from .demo_matcher import match_conditions
    from .history import router as history_router
except ImportError:
    import llm
    import matcher
    from auth import router as auth_router
    from condition import CONDITION_NAMES, GROUP_NAMES, short_name, sort_ids
    from demo_matcher import match_conditions
    from history import router as history_router

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="HEIT-DSS", version="0.5.0")
app.include_router(auth_router)
app.include_router(history_router)


# --------------------------------------------------------------------------
# 限流：按客户端 IP 的滑动窗口
# --------------------------------------------------------------------------
# 每次 /api/analyze 最多触发两次模型调用，没有闸门的话连点几下就是几十次调用
RATE_LIMIT = int(os.environ.get("DSS_RATE_LIMIT", "20"))     # 每窗口允许的请求数，0 = 关闭
RATE_WINDOW = int(os.environ.get("DSS_RATE_WINDOW", "60"))   # 窗口长度（秒）

_buckets: dict[str, deque] = {}
_bucket_lock = threading.Lock()


def allow_request(key: str, now: float | None = None) -> bool:
    """滑动窗口计数：窗口内超过 RATE_LIMIT 次就拒绝。"""
    if RATE_LIMIT <= 0:
        return True

    now = time.monotonic() if now is None else now
    with _bucket_lock:
        bucket = _buckets.setdefault(key, deque())
        while bucket and now - bucket[0] > RATE_WINDOW:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT:
            return False
        bucket.append(now)
        return True


def rate_guard(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    if not allow_request(client):
        raise HTTPException(
            status_code=429,
            detail=f"请求太频繁了，{RATE_WINDOW} 秒内最多 {RATE_LIMIT} 次，请稍后再试",
            headers={"Retry-After": str(RATE_WINDOW)},
        )


# --------------------------------------------------------------------------
# 入参模型
# --------------------------------------------------------------------------
class ChatReq(BaseModel):
    message: str
    mode: str = "match"
    sub_mode: str | None = None
    conversation_id: str | None = None
    history: list | None = None
    reset: bool = False          # 为真时忽略历史，重新开始


class MatchReq(BaseModel):
    conditions: list[str] = Field(default_factory=list)
    text: str | None = None
    top_k: int = 3


class EvaluateReq(BaseModel):
    strategy: str
    conditions: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    top_k: int = 3


# --------------------------------------------------------------------------
# 多轮：服务端记住每个会话已确认的条件
# --------------------------------------------------------------------------
# 为什么不让模型"记住"上一轮：实测第二轮会把第一轮明确抽出的条件丢掉。
# 改成模型只抽单句、累加由集合运算完成——确定、可复现、不漂移。
STATE_TTL = 1800      # 30 分钟没动静就丢弃
MAX_STATES = 500      # 最多记多少个会话

_states: dict[str, dict] = {}
_states_lock = threading.Lock()


def prior_conditions(conversation_id: str) -> list[str]:
    """取该会话此前已确认的条件；过期或不存在返回空列表。"""
    if not conversation_id:
        return []
    now = time.time()
    with _states_lock:
        entry = _states.get(conversation_id)
        if not entry:
            return []
        if now - entry["ts"] > STATE_TTL:
            _states.pop(conversation_id, None)
            return []
        return list(entry["ids"])


def remember_conditions(conversation_id: str, ids: list[str]) -> None:
    if not conversation_id:
        return
    with _states_lock:
        if len(_states) >= MAX_STATES:
            oldest = min(_states, key=lambda k: _states[k]["ts"])
            _states.pop(oldest, None)
        _states[conversation_id] = {"ids": list(ids), "ts": time.time()}


def clear_conditions(conversation_id: str) -> None:
    with _states_lock:
        _states.pop(conversation_id, None)


# --------------------------------------------------------------------------
# 条件获取：优先模型，失败/未配置时退回本地关键词
# --------------------------------------------------------------------------
def resolve_conditions(
    text: str,
) -> tuple[list[str], str, dict[str, str], list[str]]:
    """返回 (本句条件, 来源, 原话依据, 被否定的条件)。

    evidence 是可选旁证；negated 是模型认为用户推翻了的旧条件。
    累积逻辑在 do_match 里做，这里只管"这一句说了什么"。
    """
    if llm.available():
        data = llm.extract_conditions(text)
        if data and (data["hits"] or data.get("negated")):
            valid = [h for h in data["hits"] if h in CONDITION_NAMES]
            negated = [h for h in data.get("negated", []) if h in CONDITION_NAMES]
            if valid or negated:
                return sort_ids(valid), "model", data.get("evidence") or {}, sort_ids(negated)

    return sort_ids(match_conditions(text)), "keyword", {}, []


def clean_ids(ids: list[str]) -> list[str]:
    """过滤掉条件库里不存在的 ID，并统一成条件表顺序。"""
    return sort_ids(ids)


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def render_condition_list(ids: list[str], evidence: dict[str, str] | None = None) -> str:
    """渲染条件清单；有原话依据时一并显示，方便用户纠正。"""
    if not ids:
        return "（无）"
    quotes = evidence or {}
    lines = []
    for cid in ids:
        if cid not in CONDITION_NAMES:
            continue
        line = f"- `{cid}` {CONDITION_NAMES[cid]}"
        quote = quotes.get(cid)
        if quote:
            line += f"　〔原话：{quote}〕"
        lines.append(line)
    return "\n".join(lines) or "（无）"


def render_matches(results: list[dict], limit: int = 3) -> str:
    if not results:
        return "没有找到条件重合度足够的历史切片。"
    blocks = []
    for i, r in enumerate(results[:limit], 1):
        cases = "、".join(
            f"{c.get('label') or '未命名'}"
            f"{'（' + str(c['year']) + '）' if c.get('year') else ''}"
            f"·{matcher.outcome_label(c.get('outcome'))}"
            for c in r["cases"]
        ) or "无案例标注"
        strategies = "\n".join(f"  - {s['text']}" for s in r["strategies"]) or "  - 无策略标注"
        missing = "、".join(
            f"`{cid}` {name}" for cid, name in zip(r["missing"], r["missing_names"])
        ) or "无"
        block = (
            f"### {i}. 覆盖率 {r['coverage']:.0%}｜案例：{cases}\n"
            f"{strategies}\n"
            f"- 你已覆盖：{'、'.join('`' + c + '`' for c in r['shared']) or '无'}\n"
            f"- 你还缺：{missing}"
        )
        if r.get("resources"):
            block += f"\n- 该策略所需资源：{'、'.join(r['resources'])}"
        blocks.append(block)
    return "\n\n".join(blocks)


def build_tail(results: list[dict]) -> str:
    """统一的收尾：缺口提醒 + 下一步建议。"""
    if not results:
        return (
            "\n\n---\n"
            "**下一步**：补充更多条件（资金、客户、渠道、团队、政策），"
            "或者换一种说法描述你的处境，我再匹配一次。"
        )
    return "\n\n---\n**下一步**：补充上面缺失的条件后我会重新匹配；也可以说\"换个战略\"重新评估。"


# --------------------------------------------------------------------------
# 条件匹配（工作流 B）
# --------------------------------------------------------------------------
def do_match(
    message: str, top_k: int = 3, conversation_id: str = "", reset: bool = False
) -> dict:
    if reset:
        clear_conditions(conversation_id)

    prior = prior_conditions(conversation_id)
    current, source, evidence, negated = resolve_conditions(message)

    # 累加是集合运算，不依赖模型的记忆：旧条件 ∪ 本句条件 − 被否定的
    conditions = [c for c in sort_ids(set(prior) | set(current)) if c not in set(negated)]
    new_ids = [c for c in conditions if c not in prior]
    remember_conditions(conversation_id, conditions)

    results = matcher.match(conditions, top_k=top_k)

    header = f"**条件匹配 · 累计 {len(conditions)} 个条件**"
    if source == "keyword":
        header += "（未配置大模型，使用本地关键词抽取）"

    condition_block = render_condition_list(conditions, evidence=evidence)
    body = (
        f"{header}\n\n{condition_block}\n\n"
        f"**匹配到 {len(results)} 条历史切片**\n\n{render_matches(results)}"
    )

    explained = llm.explain(
        mode="match",
        user_input=message,
        verdict=None,
        matches=results,
        extra="这是条件匹配模式：只需说明历史切片与缺口，不需要判定战略可用性。",
    )

    # 多轮状态行独立于正文：模型解释会覆盖 body，但这行必须始终可见
    status = ""
    if prior:
        bits = [f"累计 {len(conditions)} 个条件"]
        if new_ids:
            bits.append("本轮新增 " + "、".join(f"`{c}`" for c in new_ids))
        else:
            bits.append("本轮没有识别到新条件")
        status = "> " + "　|　".join(bits) + "\n\n"

    reply = status + (explained or body) + build_tail(results)

    return {
        "reply": reply,
        "hits": conditions,
        "suggestions": ["补充缺失的条件", "换个说法再试", "这些切片当年怎么落地的"],
        "demo": source == "keyword",
        "evidence": {
            "conditions": conditions,
            "new_conditions": new_ids,
            "source": source,
            "condition_evidence": evidence,
            "matches": results,
        },
    }


# --------------------------------------------------------------------------
# 战略评估（工作流 A）
# --------------------------------------------------------------------------
def do_evaluate(
    strategy: str,
    conditions: list[str] | None = None,
    resources: list[str] | None = None,
    top_k: int = 3,
) -> dict:
    user_conditions = clean_ids(conditions or [])
    structured = llm.structure_strategy(strategy, user_conditions, resources)
    source = "model"

    if structured is None:
        # 没配模型：全文关键词抽取的准确率很低，用户自述的条件优先
        source = "keyword"
        if user_conditions:
            required = list(user_conditions)
        else:
            required = match_conditions(strategy)
        structured = {
            "strategy": strategy,
            "task_type": None,
            "assumptions": [],
            "required_conditions": required,
            "required_resources": list(resources or []),
        }

    # 参与匹配的条件 = 用户自述已具备的；用户什么都没说时，才退而用推断结果。
    # 模型推断的条件可信度高，可以一起参与；关键词推断容易误伤，只用来兜底。
    if user_conditions:
        query = list(user_conditions)
        if source == "model":
            query += [c for c in structured["required_conditions"] if c not in query]
    else:
        query = list(structured["required_conditions"])
    results = matcher.match(query, top_k=top_k)
    verdict = matcher.judge(results, query)

    header = f"**战略评估：{verdict['label']}**"
    if source == "keyword":
        header += "（未配置大模型，用本地关键词推断条件）"

    best = verdict["best"]
    parts = [header, "", verdict["reason"]]

    if structured["assumptions"]:
        parts.append("\n**推断依据**")
        parts.extend(f"- {a}" for a in structured["assumptions"])

    if structured["required_conditions"]:
        parts.append("\n**这次用到的条件**")
        parts.append(render_condition_list(structured["required_conditions"]))

    if results:
        parts.append(f"\n**参照的历史切片（{len(results)} 条）**")
        parts.append(render_matches(results))

    if best:
        res_gap = matcher.resource_gap(best, resources or [])
        if res_gap:
            parts.append(f"\n**还缺的资源**：{'、'.join(res_gap)}")

    body = "\n".join(parts)

    explained = llm.explain(
        mode="evaluate",
        user_input=strategy,
        verdict=verdict,
        matches=results,
        extra="这是战略评估模式：要回答'这个战略能不能用'，并明确指出缺哪些条件。",
    )
    reply = (explained or body) + build_tail(results)

    return {
        "reply": reply,
        "hits": structured["required_conditions"],
        "suggestions": ["补充缺失条件后重评", "换一个战略", "这些历史案例的细节"],
        "demo": source == "keyword",
        "evidence": {
            "verdict": verdict,
            "structured": structured,
            "matches": results,
            "conditions": query,
            "source": source,
        },
    }


# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------
@app.post("/api/analyze", dependencies=[Depends(rate_guard)])
def analyze(req: ChatReq):
    if req.mode == "evaluate":
        return do_evaluate(req.message, top_k=3)
    return do_match(
        req.message,
        top_k=3,
        conversation_id=req.conversation_id or "",
        reset=req.reset,
    )


@app.post("/api/match", dependencies=[Depends(rate_guard)])
def api_match(req: MatchReq):
    conditions = clean_ids(req.conditions)
    evidence: dict[str, str] = {}
    if not conditions and req.text:
        conditions, _, evidence, _ = resolve_conditions(req.text)
    if not conditions:
        raise HTTPException(status_code=400, detail="请提供至少一个合法条件，或一段可识别的描述")

    results = matcher.match(conditions, top_k=req.top_k)
    return {
        "conditions": conditions,
        "condition_evidence": evidence,
        "verdict": matcher.judge(results, conditions),
        "matches": results,
    }


@app.post("/api/evaluate", dependencies=[Depends(rate_guard)])
def api_evaluate(req: EvaluateReq):
    return do_evaluate(req.strategy, req.conditions, req.resources, req.top_k)


@app.get("/api/conditions")
def api_conditions():
    """把条件库暴露给前端（分组展示、缺口提示都要用）。"""
    grouped: dict[str, list[dict]] = {}
    for cid, name in CONDITION_NAMES.items():
        grouped.setdefault(GROUP_NAMES[cid[0]], []).append(
            {"id": cid, "name": name, "short": short_name(cid)}
        )
    return {"total": len(CONDITION_NAMES), "groups": grouped}


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "version": app.version,
        "llm": llm.available(),
        "slices": len(matcher.load_slices()),
    }


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")
