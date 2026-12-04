"""条件—历史切片 匹配引擎。

纯计算层：不调用大模型、不访问数据库、不依赖网络。
输入是条件 ID 集合与切片列表，输出打分、缺口和可用性判定。

设计原则：
- 所有业务阈值集中在文件顶部，便于队友确认口径后调整；
- 每一步计算都返回中间量（覆盖率、交集、缺口），让结论可追溯；
- 缺字段的切片不会报错，只会被标注出来（unknown_conditions）。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

try:  # 兼容 `cd backend && uvicorn main:app` 与 `uvicorn backend.main:app`
    from .condition import CONDITION_NAMES, short_name, sort_ids
except ImportError:
    from condition import CONDITION_NAMES, short_name, sort_ids

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "slices.jsonl"

# 切片文件的内存缓存：文件 mtime 不变就不重复解析
_CACHE: dict[str, Any] = {"path": None, "mtime": None, "slices": []}

# --------------------------------------------------------------------------
# 可调阈值（业务口径变了只改这里）
# --------------------------------------------------------------------------
# 注意：本模块不做"可用/不可用"判定。
# 结果只输出硬约束结论 + 逐项差距，由使用者自行判断，避免把相似度当成功率。
MIN_MATCHED = 1               # 至少命中多少个条件才进入候选
MIN_COVERAGE = 0.30           # 软匹配覆盖率低于此值视为噪声，不进入候选

# 差距展示门槛（需求文档 1.5.5：可比较项 <5 或信息覆盖率 <80% 时不显示百分比）
MIN_COMPARABLE = 5
MIN_INFO_COVERAGE = 0.80

OUTCOME_LABEL = {
    "success": "成功",
    "fail": "失败",
    "failure": "失败",
    "conditional": "有条件成功",
}


# --------------------------------------------------------------------------
# 读取与归一化
# --------------------------------------------------------------------------
def _as_id_list(value: Any) -> list[str]:
    """把 condition_group 归一成合法的条件 ID 列表。"""
    if not value:
        return []
    if isinstance(value, str):
        value = [value]
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        cid = item.strip().upper().replace("—", "-")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(cid)
    return out


def _slug(text: str) -> str:
    """给自由文本策略生成稳定 ID（中文取前若干字符 + 短哈希）。"""
    text = text.strip()
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]
    prefix = re.sub(r"[^\w\u4e00-\u9fa5]+", "", text)[:12]
    return f"{prefix}-{digest}" if prefix else f"s-{digest}"


def _as_resource_list(*values: Any) -> list[str]:
    """把资源字段归一成字符串列表。

    兼容三种写法：
      "资金"                              → ["资金"]
      ["资金", "并购团队"]                 → 原样
      [{"name": "资金", "amount": "5000万"}] → ["资金 5000万"]
    也兼容资源组：{"资金": ["自有资金", "融资"]} 会被摊平成 ["自有资金", "融资"]。
    """
    out: list[str] = []
    seen: set[str] = set()

    def push(text: str) -> None:
        text = str(text).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)

    for value in values:
        if not value:
            continue
        if isinstance(value, (str, dict)):
            value = [value]
        for item in value:
            if isinstance(item, str):
                push(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("text") or item.get("label")
                amount = item.get("amount") or item.get("value")
                if name:
                    push(f"{name} {amount}".strip() if amount else str(name))
                else:
                    # {"组名": ["资源", ...]} 这种嵌套写法
                    for sub in item.values():
                        if isinstance(sub, list):
                            for s in sub:
                                push(s if isinstance(s, str) else str(s))
    return out


def normalize_slice(raw: dict, index: int = 0) -> dict:
    """把队友给的（可能不完整的）JSON 归一成内部结构，缺字段给默认值。"""
    if not isinstance(raw, dict):
        raise ValueError("切片必须是 JSON 对象")

    all_ids = _as_id_list(raw.get("condition_group") or raw.get("conditions"))
    # 条件库里没有的 ID 无法被用户满足，会把覆盖率永久拉低，因此剔除并单独记录
    unknown = [c for c in all_ids if c not in CONDITION_NAMES]
    conditions = [c for c in all_ids if c in CONDITION_NAMES]

    strategies = []
    for item in raw.get("strategies") or []:
        if isinstance(item, str):
            text = item.strip()
            if text:
                strategies.append({"id": _slug(text), "text": text})
        elif isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if text:
                strategies.append({"id": item.get("id") or _slug(text), "text": text})

    cases = []
    for item in raw.get("cases") or []:
        if isinstance(item, str):
            cases.append({"label": item, "year": None, "outcome": None, "evidence": None})
        elif isinstance(item, dict):
            cases.append({
                "label": item.get("label") or item.get("name") or "",
                "year": item.get("year"),
                "outcome": item.get("outcome"),
                "evidence": item.get("evidence"),
            })

    return {
        "id": raw.get("id") or f"slice-{index:04d}",
        "condition_group": conditions,
        "core_conditions": [c for c in _as_id_list(raw.get("core_conditions"))],
        "required_conditions": [
            c for c in _as_id_list(raw.get("required_conditions") or raw.get("core_conditions"))
        ],
        "strategies": strategies,
        "resources": _as_resource_list(
            raw.get("resources"),
            raw.get("resource_group"),
            raw.get("resource_groups"),
        ),
        "cases": cases,
        "task_type": raw.get("task_type"),
        "industry": raw.get("industry"),
        "source": raw.get("source") or raw.get("_note"),
        "unknown_conditions": unknown,
    }


def load_slices(path: str | Path | None = None) -> list[dict]:
    """读取 JSONL（一行一条切片）；文件不存在时返回空列表而不是报错。

    结果按 (路径, mtime) 缓存在内存里：文件没变就不重复解析。
    返回的是缓存对象本身，调用方不要就地修改。
    """
    path = Path(path) if path else DATA_FILE
    if not path.exists():
        _CACHE.update({"path": None, "mtime": None, "slices": []})
        return []

    mtime = path.stat().st_mtime
    if _CACHE["path"] == str(path) and _CACHE["mtime"] == mtime:
        return _CACHE["slices"]

    slices: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} 第 {lineno} 行不是合法 JSON：{exc}") from exc
        slices.append(normalize_slice(raw, index=lineno))

    _CACHE.update({"path": str(path), "mtime": mtime, "slices": slices})
    return slices


# --------------------------------------------------------------------------
# 匹配
# --------------------------------------------------------------------------
def score_slice(query: set[str], item: dict) -> dict | None:
    """算一条切片与用户条件的匹配度；不构成候选时返回 None。"""
    need = set(item["condition_group"])
    if not need:
        return None

    shared = query & need
    if len(shared) < MIN_MATCHED:
        return None

    missing = need - query
    core = set(item["core_conditions"])
    core_missing = core - query

    coverage = len(shared) / len(need)                     # 切片条件被满足的比例
    if coverage < MIN_COVERAGE:                            # 只沾到一个条件，属于噪声
        return None
    precision = len(shared) / len(query) if query else 0.0  # 用户条件被用上的比例
    union = query | need
    jaccard = len(shared) / len(union) if union else 0.0

    shared_sorted = sort_ids(shared)
    missing_sorted = sort_ids(missing)

    return {
        "id": item["id"],
        "coverage": round(coverage, 4),
        "precision": round(precision, 4),
        "jaccard": round(jaccard, 4),
        "shared": shared_sorted,
        "missing": missing_sorted,
        "missing_names": [short_name(c) for c in missing_sorted],
        "core_ok": not core_missing,
        "core_missing": sort_ids(core_missing),
        "outcome": _slice_outcome(item),
        "strategies": item["strategies"],
        "cases": item["cases"],
        "resources": item["resources"],
        "task_type": item.get("task_type"),
        "industry": item.get("industry"),
        "source": item.get("source"),
        "unknown_conditions": item.get("unknown_conditions", []),
    }


def _slice_outcome(item: dict) -> str | None:
    """切片里第一个非空 outcome；没有就返回 None。"""
    for case in item.get("cases", []):
        if case.get("outcome"):
            return str(case["outcome"]).lower()
    return None


def match(
    conditions: Iterable[str],
    slices: list[dict] | None = None,
    top_k: int = 3,
) -> list[dict]:
    """按匹配度排序返回候选切片。"""
    query = {str(c).strip().upper() for c in conditions if c}
    if not query:
        return []

    items = slices if slices is not None else load_slices()
    results = []
    for item in items:
        scored = score_slice(query, item)
        if scored:
            results.append(scored)

    results.sort(
        key=lambda r: (r["core_ok"], r["coverage"], len(r["shared"]), r["jaccard"]),
        reverse=True,
    )
    return results[: max(1, top_k)]


# --------------------------------------------------------------------------
# 判定
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# 硬约束与检索
# --------------------------------------------------------------------------
def required_conditions(item: dict) -> list[str]:
    """切片自身标为"该案例成立所必需"的条件。

    优先读 required_conditions，兼容 core_conditions；两者都没有就不做硬约束。
    """
    return sort_ids(item.get("required_conditions") or item.get("core_conditions") or [])


def _scan(query: set[str], must: list[str], items: list[dict]) -> tuple[list[dict], list[dict]]:
    """在一批候选里执行硬约束 + 软匹配。"""
    matched: list[dict] = []
    excluded: list[dict] = []

    for item in items:
        case_conditions = set(item["condition_group"])
        if not case_conditions:
            continue

        # 硬约束一：用户点名"必须有"的条件，案例没有记录 → 排除
        if must:
            lack = [c for c in must if c not in case_conditions]
            if lack:
                excluded.append({
                    "id": item["id"],
                    "reason": "must_not_covered",
                    "missing": lack,
                    "detail": "案例未记录你要求必须具备的条件",
                })
                continue

        # 硬约束二：案例标为"必需"的条件，用户不满足 → 排除
        need = required_conditions(item)
        if need:
            miss = [c for c in need if c not in query]
            if miss:
                excluded.append({
                    "id": item["id"],
                    "reason": "required_not_met",
                    "missing": miss,
                    "detail": "该案例成立所必需的条件你还不具备",
                })
                continue

        scored = score_slice(query, item)
        if scored:
            matched.append(scored)

    matched.sort(
        key=lambda r: (r["coverage"], len(r["shared"]), r["jaccard"]),
        reverse=True,
    )
    return matched, excluded


def search(
    conditions: Iterable[str],
    slices: list[dict] | None = None,
    must_conditions: Iterable[str] | None = None,
    industry: str | None = None,
    top_k: int = 3,
) -> dict:
    """两段式检索：先按行业限定范围 + 硬约束一票否决，再软条件排序。

    同行业没有候选时自动放宽到全部行业，并用 industry_fallback 标记。
    返回 {"matched", "excluded", "query", "industry", "industry_pool", "industry_fallback"}。
    不做"可用/不可用"判定——结论由使用者自己下。
    """
    query = {str(c).strip().upper() for c in conditions if c}
    must = sort_ids(must_conditions or [])
    items = slices if slices is not None else load_slices()

    pool = items
    industry_pool = len(items)
    fallback = False

    if industry:
        same = [s for s in items if s.get("industry") == industry]
        if same:
            pool, industry_pool = same, len(same)
        else:
            industry = None  # 库里没有这个行业，直接放宽

    matched, excluded = _scan(query, must, pool)

    # 同行业里没匹配上 → 放宽到全部行业，避免"什么都没找到"
    if industry and not matched:
        fallback = True
        matched, excluded = _scan(query, must, items)
        industry_pool = len(items)

    return {
        "query": sort_ids(query),
        "matched": matched[: max(1, top_k)],
        "excluded": excluded,
        "industry": industry,
        "industry_pool": industry_pool,
        "industry_fallback": fallback,
    }


def industries(slices: list[dict] | None = None) -> list[str]:
    """案例库里出现过的行业（去重、按条数降序）。"""
    items = slices if slices is not None else load_slices()
    counter: dict[str, int] = {}
    for s in items:
        name = s.get("industry")
        if name:
            counter[name] = counter.get(name, 0) + 1
    return [name for name, _ in sorted(counter.items(), key=lambda kv: -kv[1])]


def match(
    conditions: Iterable[str],
    slices: list[dict] | None = None,
    top_k: int = 3,
) -> list[dict]:
    """只返回软匹配结果（不含硬约束过滤）。保留给老的调用方和测试。"""
    query = {str(c).strip().upper() for c in conditions if c}
    if not query:
        return []

    items = slices if slices is not None else load_slices()
    results = []
    for item in items:
        scored = score_slice(query, item)
        if scored:
            results.append(scored)

    results.sort(
        key=lambda r: (r["core_ok"], r["coverage"], len(r["shared"]), r["jaccard"]),
        reverse=True,
    )
    return results[: max(1, top_k)]


# --------------------------------------------------------------------------
# 辅助
# --------------------------------------------------------------------------
def gap_details(result: dict, provided_resources: Iterable[str] | None = None) -> dict:
    """逐项差距明细（对应需求文档的 GapDetail）。

    条件项：已满足 = 0，未满足 = 1。
    资源项：已具备 = 0，缺少 = 1（定性资源，不做"半满足"）。
    差距率 = 该项差距之和 / 该项目数；只有可比较项 ≥5 且信息覆盖率 ≥80% 才建议展示。
    """
    provided = list(provided_resources or [])

    conditions: list[dict] = []
    for cid in sort_ids(result.get("shared") or []):
        conditions.append({
            "kind": "condition", "id": cid, "name": short_name(cid),
            "status": "satisfied", "gap": 0.0,
        })
    for cid in sort_ids(result.get("missing") or []):
        conditions.append({
            "kind": "condition", "id": cid, "name": short_name(cid),
            "status": "missing", "gap": 1.0,
        })

    missing_resources = set(resource_gap(result, provided))
    resources: list[dict] = []
    for name in result.get("resources") or []:
        if not provided:
            # 用户压根没提供资源清单 → 状态未知，不能算"缺少"
            resources.append({
                "kind": "resource", "id": None, "name": name,
                "status": "unknown", "gap": None,
            })
            continue
        lack = name in missing_resources
        resources.append({
            "kind": "resource", "id": None, "name": name,
            "status": "missing" if lack else "satisfied",
            "gap": 1.0 if lack else 0.0,
        })

    def _rate(items: list[dict]) -> float | None:
        known = [i for i in items if i["gap"] is not None]
        if not known:
            return None
        return round(sum(i["gap"] for i in known) / len(known), 4)

    comparable = len([i for i in conditions + resources if i["gap"] is not None])
    # 未知项计入分母，已知项才有状态
    total_items = len(conditions) + len(resources)
    info_coverage = round(comparable / total_items, 4) if total_items else 0.0

    return {
        "conditions": conditions,
        "resources": resources,
        "condition_gap_rate": _rate(conditions),
        "resource_gap_rate": _rate(resources),
        "comparable": comparable,
        "info_coverage": info_coverage,
        "show_rates": comparable >= MIN_COMPARABLE and info_coverage >= MIN_INFO_COVERAGE,
    }


def _norm_resource(text: str) -> str:
    """资源名归一：去掉空格标点、统一小写，便于宽松比对。"""
    return re.sub(r"[\s　,，、;；:：()（）\[\]【】/]", "", str(text)).lower()


def resource_gap(result: dict, provided: Iterable[str]) -> list[str]:
    """切片需要、但用户没提供的资源。

    比对是"宽松"的：完全相等算覆盖，一方包含另一方也算
    （用户说"启动资金"，切片要"资金" → 视为已具备）。
    资源名很短，反向包含可能误判，所以限定两边至少 2 个字。
    """
    provided_list = [_norm_resource(p) for p in provided if str(p).strip()]

    missing: list[str] = []
    for need in result.get("resources", []):
        norm_need = _norm_resource(need)
        if not norm_need:
            continue
        covered = False
        for have in provided_list:
            if norm_need == have:
                covered = True
                break
            if len(norm_need) >= 2 and norm_need in have:
                covered = True
                break
            if len(have) >= 2 and have in norm_need:
                covered = True
                break
        if not covered:
            missing.append(need)
    return missing


def outcome_label(outcome: str | None) -> str:
    return OUTCOME_LABEL.get(str(outcome).lower() if outcome else "", "未标注")


def explain_slice(result: dict) -> str:
    """把一条匹配结果拼成可读的一句话（不依赖模型）。"""
    parts = []
    for case in result["cases"]:
        label = case.get("label") or "未命名案例"
        year = f"（{case['year']}）" if case.get("year") else ""
        parts.append(f"{label}{year}·{outcome_label(case.get('outcome'))}")
    cases = "、".join(parts) if parts else "无案例标注"
    strategies = "；".join(s["text"] for s in result["strategies"]) or "无策略标注"
    return f"覆盖率 {result['coverage']:.0%}｜策略：{strategies}｜案例：{cases}"
