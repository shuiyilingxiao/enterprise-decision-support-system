"""大模型调用层。

只做两件事：**理解**（自然语言 → 结构化）和**解释**（结构化结果 → 人话）。
匹配、打分、缺口计算一律不经过模型（见 matcher.py）。

设计要点：
- 未配置 Key 时 available() 返回 False，调用方自行降级，不会抛异常；
- 结构化调用强制 JSON 输出，解析失败自动重试一次；
- 提示词放在 prompts/*.txt，可改可版本化，不硬编码在代码里。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

# requests 延迟导入：没装依赖或只跑离线测试时，import llm 不应该失败

API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
API_URL = os.environ.get("DSS_API_URL", "https://api.deepseek.com/v1/chat/completions")
MODEL = os.environ.get("DSS_MODEL", "deepseek-chat")
TIMEOUT = int(os.environ.get("DSS_LLM_TIMEOUT", "60"))

# 只防模型跑飞（例如把 45 条条件全返回），不是业务规则
PRUNE_LIMIT = 12

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

PLACEHOLDER_HINT = "在这里写"


# --------------------------------------------------------------------------
# 基础设施
# --------------------------------------------------------------------------
def available() -> bool:
    """是否具备真正调用模型的条件。"""
    return bool(API_KEY) and API_KEY != "123456"


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def prompt_ready(name: str) -> bool:
    text = load_prompt(name)
    return len(text) >= 20 and PLACEHOLDER_HINT not in text


def _sort_ids(ids) -> list[str]:
    """按条件表固定顺序排序（与 condition.sort_ids 一致）。"""
    try:
        from .condition import sort_ids
    except ImportError:
        from condition import sort_ids
    return sort_ids(ids)


def _catalog() -> str:
    """把 45 条条件排成 "ID = 含义" 的清单，注入提示词。"""
    try:
        from .condition import CONDITION_NAMES
    except ImportError:
        from condition import CONDITION_NAMES
    return "\n".join(f"{cid} = {name}" for cid, name in CONDITION_NAMES.items())


def fill(template: str, **kwargs) -> str:
    """把 {{KEY}} 占位符替换掉；缺失的键保持原样，便于排查。"""
    for key, value in kwargs.items():
        template = template.replace("{{" + key.upper() + "}}", str(value))
    return template


def parse_json(raw: str) -> dict:
    """从模型回复里尽量抠出 JSON 对象，失败返回 {}。"""
    if not raw:
        return {}

    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]

    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return obj if isinstance(obj, dict) else {}


def chat(prompt: str, *, json_mode: bool = False, temperature: float = 0.1) -> str:
    """调用一次模型，返回文本；失败抛异常，由调用方决定降级。"""
    import requests  # 延迟导入，见文件头说明

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _structured(name: str, **kwargs) -> dict | None:
    """读提示词 → 调模型（JSON 模式）→ 解析；失败重试一次。"""
    if not available() or not prompt_ready(name):
        return None

    base = fill(load_prompt(name), **kwargs)

    for attempt in range(2):
        prompt = base
        if attempt == 1:
            prompt += "\n\n注意：只输出一个 JSON 对象，不要任何解释性文字。"
        try:
            raw = chat(prompt, json_mode=True)
        except Exception:  # noqa: BLE001 - 网络/鉴权问题统一交给调用方降级
            return None
        parsed = parse_json(raw)
        if parsed:
            return parsed
    return None


# --------------------------------------------------------------------------
# 对外能力
# --------------------------------------------------------------------------
def extract_conditions(text: str, industry_options: list[str] | None = None) -> dict | None:
    """只抽这一句里的条件（不带历史），顺带判断所属行业。

    返回 {"hits", "negated", "summary", "evidence", "industry"}。
    多轮累积由调用方用集合运算完成——不指望模型"记住"上一轮。
    """
    data = _structured(
        "extract",
        input=text,
        catalog=_catalog(),
        industries="、".join(industry_options or []) or "（未提供，可留空）",
    )
    if data is None:
        return None

    hits = _sort_ids(_ids_of(data.get("hits") or data.get("condition_group")))
    # 上限只用于挡住"返回全表"这种故障
    hits = hits[:PRUNE_LIMIT]

    negated = [c for c in _sort_ids(_ids_of(data.get("negated"))) if c not in hits]

    industry = data.get("industry")
    industry = industry.strip() if isinstance(industry, str) and industry.strip() else None
    if industry and industry_options and industry not in industry_options:
        industry = None

    resources = _texts_of(data.get("resources"))[:6]

    evidence: dict[str, str] = {}
    raw_evidence = data.get("evidence")
    if isinstance(raw_evidence, dict):
        for key, value in raw_evidence.items():
            cid = str(key).strip().upper()
            if cid in hits and isinstance(value, str) and value.strip():
                evidence[cid] = value.strip()

    return {
        "hits": hits,
        "negated": negated,
        "summary": str(data.get("summary") or ""),
        "evidence": evidence,
        "industry": industry,
        "resources": resources,
    }


def _texts_of(raw) -> list[str]:
    """把模型返回的自由文本数组（字符串 / {name:...}）归一成去重列表。"""
    if not raw:
        return []
    if isinstance(raw, (str, dict)):
        raw = [raw]
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("name") or item.get("text") or "").strip()
        else:
            continue
        if text and text not in out:
            out.append(text)
    return out


def _ids_of(raw) -> list[str]:
    """把模型返回的条件数组（字符串 / 对象 / 单值）归一成字符串列表。"""
    if not raw:
        return []
    if isinstance(raw, (str, dict)):
        raw = [raw]
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            cid = item.get("id") or item.get("condition")
            if cid:
                out.append(str(cid))
        elif isinstance(item, (str, int)):
            out.append(str(item))
    return out


def structure_strategy(
    strategy: str,
    conditions: list[str] | None = None,
    resources: list[str] | None = None,
) -> dict | None:
    """把"战略 + 条件 + 资源"结构化成匹配器能吃的形式。"""
    data = _structured(
        "structure",
        strategy=strategy,
        conditions="、".join(conditions or []) or "（未提供）",
        resources="、".join(resources or []) or "（未提供）",
        catalog=_catalog(),
    )
    if data is None:
        return None

    ids = data.get("required_conditions") or data.get("conditions") or []
    if isinstance(ids, str):
        ids = [ids]
    return {
        "strategy": str(data.get("strategy") or strategy),
        "task_type": data.get("task_type"),
        "assumptions": [str(a) for a in (data.get("assumptions") or [])],
        "required_conditions": [str(c).strip().upper() for c in ids if str(c).strip()],
        "required_resources": [str(r) for r in (data.get("required_resources") or [])],
    }


def explain(
    *,
    mode: str,
    user_input: str,
    verdict: dict | None,
    matches: list[dict],
    extra: str = "",
) -> str | None:
    """让模型把匹配结果解释成人话；失败返回 None，由调用方用模板兜底。"""
    if not available() or not prompt_ready("explain"):
        return None

    payload = {
        "user_input": user_input,
        "verdict": (verdict or {}).get("label", ""),
        "reason": (verdict or {}).get("reason", ""),
        "matches": [
            {
                "id": m["id"],
                "coverage": m["coverage"],
                "strategies": [s["text"] for s in m["strategies"]],
                "missing": m["missing_names"],
                "cases": m["cases"],
            }
            for m in matches
        ],
        "note": extra,
    }

    prompt = fill(
        load_prompt("explain"),
        mode=mode,
        input=user_input,
        payload=json.dumps(payload, ensure_ascii=False, indent=2),
    )
    try:
        return chat(prompt, temperature=0.4).strip()
    except Exception:  # noqa: BLE001
        return None
