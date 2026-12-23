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
    must_conditions: list[str] = Field(default_factory=list)  # 用户点名"必须具备"的条件（硬约束）
    resources: list[str] = Field(default_factory=list)
    extra_conditions: list[str] = Field(default_factory=list)  # 用户手动补充的条件描述（自由文本）
    industry: str | None = None                               # 手动指定行业；为空则自动判断


class MatchReq(BaseModel):
    conditions: list[str] = Field(default_factory=list)
    text: str | None = None
    must_conditions: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    industry: str | None = None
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


def _state(conversation_id: str) -> dict:
    """取会话状态（条件 + 资源），过期返回空。"""
    empty = {"ids": [], "resources": []}
    if not conversation_id:
        return empty
    now = time.time()
    with _states_lock:
        entry = _states.get(conversation_id)
        if not entry:
            return empty
        if now - entry["ts"] > STATE_TTL:
            _states.pop(conversation_id, None)
            return empty
        return {"ids": list(entry["ids"]), "resources": list(entry.get("resources") or [])}


def prior_conditions(conversation_id: str) -> list[str]:
    """取该会话此前已确认的条件；过期或不存在返回空列表。"""
    return _state(conversation_id)["ids"]


def prior_resources(conversation_id: str) -> list[str]:
    """取该会话此前提供的资源。"""
    return _state(conversation_id)["resources"]


def remember_conditions(
    conversation_id: str, ids: list[str], resources: list[str] | None = None
) -> None:
    if not conversation_id:
        return
    with _states_lock:
        if len(_states) >= MAX_STATES:
            oldest = min(_states, key=lambda k: _states[k]["ts"])
            _states.pop(oldest, None)
        _states[conversation_id] = {
            "ids": list(ids),
            "resources": list(resources or []),
            "ts": time.time(),
        }


def clear_conditions(conversation_id: str) -> None:
    with _states_lock:
        _states.pop(conversation_id, None)


# 上一轮匹配结果：供「看看被排除的案例」「补充缺少的条件」两条快捷指令直接用
_last: dict[str, dict] = {}
_last_lock = threading.Lock()


def remember_last(
    conversation_id: str,
    matched: list[dict],
    excluded: list[dict],
    conditions: list[str],
) -> None:
    if not conversation_id:
        return
    missing: list[str] = []
    for r in matched:
        for c in r.get("missing") or []:
            if c not in missing:
                missing.append(c)
    with _last_lock:
        if len(_last) >= MAX_STATES:
            oldest = min(_last, key=lambda k: _last[k]["ts"])
            _last.pop(oldest, None)
        _last[conversation_id] = {
            "matched": matched,
            "excluded": excluded,
            "missing": missing,
            "conditions": list(conditions),
            "ts": time.time(),
        }


def prior_last(conversation_id: str) -> dict:
    if not conversation_id:
        return {}
    now = time.time()
    with _last_lock:
        entry = _last.get(conversation_id)
        if not entry:
            return {}
        if now - entry["ts"] > STATE_TTL:
            _last.pop(conversation_id, None)
            return {}
        return entry


SUGGEST_REPLIES = {
    "看看被排除的案例": "excluded",
    "补充缺少的条件": "missing",
    "换个说法再试": "rephrase",
    "换一个方案再比": "rephrase",
}


def suggestion_reply(kind: str, conversation_id: str) -> dict:
    """处理前端快捷指令，别把「看看被排除的案例」当成用户的问题去调模型。"""
    last = prior_last(conversation_id)
    if kind == "excluded":
        excluded = last.get("excluded") or []
        if not excluded:
            text = "目前没有因为硬约束被排除的案例。"
        else:
            lines = ["下面这些案例被排除了（对不上你点名必须有的条件，或案例自身的必需条件）：", ""]
            for e in excluded[:5]:
                names = "、".join(short_name(c) for c in e["missing"])
                lines.append(f"- {e['id']}：{e['detail']}（{names}）")
            if len(excluded) > 5:
                lines.append(f"- 另外还有 {len(excluded) - 5} 条，先不一一列了")
            text = "\n".join(lines)
    elif kind == "missing":
        missing = last.get("missing") or []
        if not missing:
            text = "暂时没发现你还没提到的条件——可以再补充一点信息，或者换个说法试试。"
        else:
            names = "\n".join(f"- {CONDITION_NAMES.get(c, c)}" for c in missing)
            text = f"这些是你还没提到的：\n\n{names}\n\n补充一句（有没有都行），我再帮你比一遍。"
    else:
        text = "好的，换个说法再讲讲你的情况（现在卡在哪、手里有什么），我重新找一遍。"

    return {
        "reply": text,
        "hits": last.get("conditions") or [],
        "suggestions": ["补充缺少的条件"],
        "demo": False,
        "evidence": {
            "command": kind,
            "excluded": last.get("excluded") or [],
            "missing": last.get("missing") or [],
        },
    }


# --------------------------------------------------------------------------
# 条件获取：优先模型，失败/未配置时退回本地关键词
# --------------------------------------------------------------------------
INDUSTRY_SUFFIXES = ("制造", "服务", "平台", "连锁", "分销", "科技", "用品", "产业")


def guess_industry(text: str, options: list[str]) -> str | None:
    """关键词兜底：在文本里找行业名（或去掉后缀的短名）。"""
    for name in options:
        if name in text:
            return name
    for name in options:
        core = name
        for suffix in INDUSTRY_SUFFIXES:
            core = core.replace(suffix, "")
        if len(core) >= 2 and core in text:
            return name
    return None


def resolve_conditions(text: str) -> dict:
    """解析一句话：条件、来源、原话依据、否定项、行业。

    累积逻辑在 do_match 里做，这里只管"这一句说了什么"。
    """
    options = matcher.industries()
    model_available = llm.available()
    fallback = "unconfigured"

    if model_available:
        data = llm.extract_conditions(text, industry_options=options)
        # 调不通 / 超时 → "error"；调通了但一条都对不上 → "no_hits"
        fallback = "error" if data is None else "no_hits"
        if data and (data["hits"] or data.get("negated")):
            valid = [h for h in data["hits"] if h in CONDITION_NAMES]
            negated = [h for h in data.get("negated", []) if h in CONDITION_NAMES]
            if valid or negated:
                return {
                    "conditions": sort_ids(valid),
                    "source": "model",
                    "evidence": data.get("evidence") or {},
                    "negated": sort_ids(negated),
                    "industry": data.get("industry"),
                    "resources": data.get("resources") or [],
                }

    return {
        "conditions": sort_ids(match_conditions(text)),
        "source": "keyword",
        # 区分三种原因：没配模型 / 模型调用失败 / 模型没识别出条件
        "fallback": fallback,
        "evidence": {},
        "negated": [],
        "industry": guess_industry(text, options),
        "resources": [],
    }


def clean_ids(ids: list[str]) -> list[str]:
    """过滤掉条件库里不存在的 ID，并统一成条件表顺序。"""
    return sort_ids(ids)


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def render_condition_list(ids: list[str], evidence: dict[str, str] | None = None) -> str:
    """渲染条件清单。

    只显示中文描述，不显示 `F2-3` 这类内部编号——编号留在接口返回的
    evidence 里供追溯，界面上面向用户的内容一律用中文。
    有原话依据时一并显示，方便用户纠正。
    """
    if not ids:
        return "（无）"
    quotes = evidence or {}
    lines = []
    for cid in ids:
        if cid not in CONDITION_NAMES:
            continue
        line = f"- {CONDITION_NAMES[cid]}"
        quote = quotes.get(cid)
        if quote:
            line += f"　〔原话：{quote}〕"
        lines.append(line)
    return "\n".join(lines) or "（无）"


def _resource_mark(status: str) -> str:
    """资源状态的标记：只说你有 / 还没提到，不下"你没有"这种绝对判断。"""
    if status == "satisfied":
        return "✓ 你有"
    return "○ 还没提到"


def _case_label(r: dict) -> str:
    if not r["cases"]:
        return "未命名案例"
    label = "、".join(
        f"{c.get('label') or '未命名'}"
        f"{'（' + str(c['year']) + '）' if c.get('year') else ''}"
        for c in r["cases"]
    )
    industry = r.get("industry")
    return f"{label} · {industry}" if industry else label


def render_case(
    index: int, r: dict, resources: list[str] | None = None, focus: str = "gap"
) -> str:
    """一条案例。

    focus="case"（UC-02 检索案例）：突出当年做法和所需资源；
    focus="gap"（UC-01 差距分析）：突出逐项条件/资源差距。
    """
    gap = matcher.gap_details(r, resources)
    lines = [f"### {index}. {_case_label(r)}"]

    cond = gap["conditions"]
    met = [x for x in cond if x["status"] == "satisfied"]
    miss = [x for x in cond if x["status"] == "missing"]
    res = gap["resources"]

    if focus == "case":
        if r["strategies"]:
            lines.append("**当年做法**")
            for s in r["strategies"]:
                lines.append(f"- {s['text']}")

        if res:
            lines.append("**做这套需要的资源**")
            if all(x["status"] == "unknown" for x in res):
                lines.append("- " + "、".join(x["name"] for x in res))
            else:
                for x in res:
                    lines.append(f"- {_resource_mark(x['status'])}　{x['name']}")

        lines.append(f"**成立前提有 {len(cond)} 个，你已经提到 {len(met)} 个**")
        for x in met:
            lines.append(f"- ✓ 你提到：{CONDITION_NAMES.get(x['id'], x['name'])}")
        for x in miss:
            lines.append(f"- ○ 还没提到：{CONDITION_NAMES.get(x['id'], x['name'])}")
    else:
        lines.append(f"**条件**（已满足 {len(met)}/{len(cond)} 项）")
        for x in met:
            lines.append(f"- 已满足　{CONDITION_NAMES.get(x['id'], x['name'])}")
        for x in miss:
            lines.append(f"- 还没提到　{CONDITION_NAMES.get(x['id'], x['name'])}")

        if res:
            rmet = [x for x in res if x["status"] == "satisfied"]
            rmiss = [x for x in res if x["status"] == "missing"]
            runk = [x for x in res if x["status"] == "unknown"]
            known = len(rmet) + len(rmiss)
            lines.append(f"**资源**（已知 {known}/{len(res)} 项）")
            for x in rmet:
                lines.append(f"- 已具备　{x['name']}")
            for x in rmiss:
                lines.append(f"- 还没提到　{x['name']}")
            if runk:
                lines.append(f"- 未知　　{len(runk)} 项（你没有提供资源清单，无法判断）")

        if r["strategies"]:
            lines.append("**案例做法**")
            for s in r["strategies"]:
                lines.append(f"- {s['text']}")

    return "\n".join(lines)


def render_excluded(excluded: list[dict]) -> str:
    if not excluded:
        return ""
    lines = ["", "## 先排除的案例"]
    for e in excluded[:5]:
        names = "、".join(short_name(c) for c in e["missing"])
        lines.append(f"- {e['id']}：{e['detail']}（{names}）")
    if len(excluded) > 5:
        lines.append("- 另外还有几条，先不一一列了")
    return "\n".join(lines)


def build_report(
    title: str,
    conditions: list[str],
    evidence: dict[str, str] | None,
    matched: list[dict],
    excluded: list[dict],
    resources: list[str] | None = None,
    extra: list[str] | None = None,
    industry: str | None = None,
    industry_pool: int | None = None,
    industry_fallback: bool = False,
    focus: str = "gap",
) -> str:
    """组装报告：输入 → 硬约束结果 → 逐案例差距。不下结论。"""
    parts = [title, ""]

    parts.append("## 你提到的处境")
    parts.append(render_condition_list(conditions, evidence=evidence))
    if not conditions:
        parts.append(
            "（没太看明白你的处境——可以说说你现在的情况，比如：牌子没人知道、"
            "钱能撑多久、渠道被谁卡住、团队几个人、客户最担心什么）"
        )
    if resources:
        parts.append("## 你给的资源")
        parts.append("\n".join(f"- {r}" for r in resources))

    if extra:
        parts.extend(extra)

    parts.append("")
    parts.append("## 找到的相似案例")
    if matched:
        parts.extend(render_case(i, r, resources, focus) for i, r in enumerate(matched, 1))
    else:
        parts.append(
            "这次没找到特别贴近的案例。可以换个说法：你是做什么的、现在卡在哪、"
            "手里有什么，我再找一遍。"
        )

    tail = render_excluded(excluded)
    if tail:
        parts.append(tail)
    return "\n\n".join(p for p in parts if p)


def build_tail(matched: list[dict]) -> str:
    """已取消：不在报告末尾追加「接下来」和边界声明。"""
    return ""


PLAN_WORDS = (
    "打算", "计划", "准备", "想做", "想用", "想要", "考虑", "规划",
    "方案", "战略", "拟", "准备用", "要做",
)


def _match_hints(message: str, conditions: list[str], result: dict) -> list[str]:
    """找案例模式下的两条轻提示：像方案时指个路；行业放宽时说一声。"""
    hints: list[str] = []
    if not conditions and any(w in message for w in PLAN_WORDS):
        hints.append(
            "这句话更像是在说「打算怎么做」。可以切到底部的「🧭 战略评估」——"
            "那边会逐项比对这个方案和历史案例的差距。"
        )
    if result.get("industry_fallback"):
        hints.append(
            f"「{result.get('industry')}」这个行业里暂时没找到很贴近的案例，"
            "下面是从其他行业里找的，供参考。"
        )
    return hints


# --------------------------------------------------------------------------
# 条件匹配（工作流 B）
# --------------------------------------------------------------------------
def do_match(
    message: str,
    top_k: int = 3,
    conversation_id: str = "",
    reset: bool = False,
    must: list[str] | None = None,
    resources: list[str] | None = None,
    industry: str | None = None,
) -> dict:
    if reset:
        clear_conditions(conversation_id)

    kind = SUGGEST_REPLIES.get(message.strip())
    if kind:
        return suggestion_reply(kind, conversation_id)

    state = _state(conversation_id)
    prior, prior_res = state["ids"], state["resources"]
    parsed = resolve_conditions(message)
    current, source = parsed["conditions"], parsed["source"]
    evidence, negated = parsed["evidence"], parsed["negated"]

    # 累加是集合运算，不依赖模型的记忆：旧条件 ∪ 本句条件 − 被否定的
    conditions = [c for c in sort_ids(set(prior) | set(current)) if c not in set(negated)]
    new_ids = [c for c in conditions if c not in prior]

    # 资源同理：历史 ∪ 本句 ∪ 请求显式传入
    merged_res: list[str] = []
    for item in list(prior_res) + list(parsed.get("resources") or []) + list(resources or []):
        text = str(item).strip()
        if text and text not in merged_res:
            merged_res.append(text)

    remember_conditions(conversation_id, conditions, merged_res)

    result = matcher.search(
        conditions,
        must_conditions=must,
        industry=industry or parsed["industry"],
        top_k=top_k,
    )
    matched, excluded = result["matched"], result["excluded"]
    remember_last(conversation_id, matched, excluded, conditions)

    title = "# 历史案例检索"

    body = build_report(
        title, conditions, evidence, matched, excluded, merged_res,
        extra=_match_hints(message, conditions, result),
        industry=result.get("industry"),
        industry_pool=result.get("industry_pool"),
        industry_fallback=result.get("industry_fallback", False),
        focus="case",
    )

    # 多轮状态行独立于正文，必须始终可见
    status = ""
    if prior:
        bits = [f"累计 {len(conditions)} 个条件"]
        if new_ids:
            bits.append("本轮新增 " + "、".join(f"`{c}`" for c in new_ids))
        else:
            bits.append("本轮没有识别到新条件")
        status = "> " + "　|　".join(bits) + "\n\n"

    reply = status + body + build_tail(matched)

    return {
        "reply": reply,
        "hits": conditions,
        "suggestions": ["补充缺少的条件"],
        "demo": source == "keyword",
        "evidence": {
            "conditions": conditions,
            "new_conditions": new_ids,
            "resources": merged_res,
            "source": source,
            "fallback": parsed.get("fallback"),
            "condition_evidence": evidence,
            "industry": result.get("industry"),
            "industry_pool": result.get("industry_pool"),
            "industry_fallback": result.get("industry_fallback", False),
            "matched": matched,
            "excluded": excluded,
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
    extra_conditions: list[str] | None = None,
    conversation_id: str = "",
    reset: bool = False,
    industry: str | None = None,
) -> dict:
    if reset:
        clear_conditions(conversation_id)

    kind = SUGGEST_REPLIES.get(strategy.strip())
    if kind:
        return suggestion_reply(kind, conversation_id)

    state = _state(conversation_id)
    prior, prior_res = state["ids"], state["resources"]

    user_conditions = clean_ids(conditions or [])

    # 用户手填的条件是自由文本（"有产线"、"有专利"），先转成条件 ID
    for text in extra_conditions or []:
        for cid in match_conditions(str(text)):
            if cid not in user_conditions:
                user_conditions.append(cid)

    # 多轮累积：上一轮说过的条件继续有效
    user_conditions = sort_ids(set(prior) | set(user_conditions))

    merged_res: list[str] = []
    for item in list(prior_res) + list(resources or []):
        text = str(item).strip()
        if text and text not in merged_res:
            merged_res.append(text)

    structured = llm.structure_strategy(strategy, user_conditions, merged_res)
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
            "required_resources": list(merged_res),
            "user_resources": [],
        }

    # 从战略描述里抽出来的、用户自己拥有的资源，并入"已具备资源"
    for item in structured.get("user_resources") or []:
        text = str(item).strip()
        if text and text not in merged_res:
            merged_res.append(text)

    # 参与匹配的条件 = 用户自述已具备的；用户什么都没说时，才退而用推断结果。
    # 模型推断的条件可信度高，可以一起参与；关键词推断容易误伤，只用来兜底。
    if user_conditions:
        query = list(user_conditions)
        if source == "model":
            query += [c for c in structured["required_conditions"] if c not in query]
    else:
        query = list(structured["required_conditions"])
    remember_conditions(conversation_id, query, merged_res)
    industry = industry or guess_industry(strategy, matcher.industries())
    result = matcher.search(query, industry=industry, top_k=top_k)
    matched, excluded = result["matched"], result["excluded"]
    remember_last(conversation_id, matched, excluded, query)

    title = "# 方案差距分析"

    extra: list[str] = []
    if structured["assumptions"]:
        extra.append("## 从你的方案里推断出的假设")
        extra.extend(f"- {a}" for a in structured["assumptions"])

    body = build_report(
        title, query, {}, matched, excluded, merged_res, extra,
        industry=result.get("industry"),
        industry_pool=result.get("industry_pool"),
        industry_fallback=result.get("industry_fallback", False),
        focus="gap",
    )
    reply = body + build_tail(matched)

    return {
        "reply": reply,
        "hits": query,
        "suggestions": ["补充缺少的条件", "换一个方案再比"],
        "demo": source == "keyword",
        "evidence": {
            "structured": structured,
            "conditions": query,
            "resources": merged_res,
            "fallback": None if source == "model" else "no_hits",
            "industry": result.get("industry"),
            "industry_pool": result.get("industry_pool"),
            "industry_fallback": result.get("industry_fallback", False),
            "matched": matched,
            "excluded": excluded,
            "source": source,
        },
    }


# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------
@app.post("/api/analyze", dependencies=[Depends(rate_guard)])
def analyze(req: ChatReq):
    if not (req.message or "").strip():
        raise HTTPException(status_code=400, detail="请先说说你的情况")

    if req.mode == "evaluate":
        return do_evaluate(
            req.message,
            conditions=None,
            resources=req.resources,
            top_k=3,
            extra_conditions=req.extra_conditions,
            conversation_id=req.conversation_id or "",
            reset=req.reset,
            industry=req.industry,
        )
    return do_match(
        req.message,
        top_k=3,
        conversation_id=req.conversation_id or "",
        reset=req.reset,
        must=clean_ids(req.must_conditions),
        resources=req.resources,
        industry=req.industry,
    )


@app.post("/api/match", dependencies=[Depends(rate_guard)])
def api_match(req: MatchReq):
    conditions = clean_ids(req.conditions)
    evidence: dict[str, str] = {}
    industry = req.industry
    resources = list(req.resources)
    if req.text:
        parsed = resolve_conditions(req.text)
        if not conditions:
            conditions, evidence = parsed["conditions"], parsed["evidence"]
        industry = industry or parsed["industry"]
        for r in parsed.get("resources") or []:
            if r not in resources:
                resources.append(r)
    if not conditions:
        raise HTTPException(status_code=400, detail="请提供至少一个合法条件，或一段可识别的描述")

    result = matcher.search(
        conditions,
        must_conditions=req.must_conditions,
        industry=industry,
        top_k=req.top_k,
    )
    return {
        "conditions": conditions,
        "condition_evidence": evidence,
        "resources": resources,
        "industry": result["industry"],
        "industry_pool": result["industry_pool"],
        "matched": result["matched"],
        "excluded": result["excluded"],
        "gaps": [
            {"id": r["id"], **matcher.gap_details(r, resources)}
            for r in result["matched"]
        ],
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
