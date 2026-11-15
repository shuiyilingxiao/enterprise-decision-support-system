"""本地条件匹配（演示模式）。

当没有配置大模型时，用条件库里的 46 条条件做一次轻量文本匹配，
让功能页在没有 API Key 的情况下仍然可以演示“识别条件 → 请用户确认”的流程。
结果会明确标注为演示匹配，不会冒充大模型输出。
"""

from __future__ import annotations

import re
from collections import Counter

try:  # 可选依赖：有 jieba 时中文分词更准
    import jieba

    jieba.setLogLevel(60)

    def _cut(text: str) -> list[str]:
        return list(jieba.cut(text))
except Exception:  # pragma: no cover - 没装 jieba 时退化为字符二元组
    def _cut(text: str) -> list[str]:
        chunks = re.findall(r"[\u4e00-\u9fa5]+", text)
        out: list[str] = []
        for chunk in chunks:
            out.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
        out.extend(re.findall(r"[A-Za-z]{2,}", text))
        return out

try:  # 兼容 `cd backend && uvicorn main:app` 与 `uvicorn backend.main:app`
    from .condition import CONDITION_NAMES
except ImportError:
    from condition import CONDITION_NAMES

_STOP = {
    "我们", "你们", "他们", "自己", "现在", "目前", "一个", "这个", "那个",
    "可以", "需要", "因为", "所以", "但是", "如果", "就是", "还是", "已经",
    "没有", "不是", "什么", "怎么", "如何", "以及", "或者", "而且", "并且",
    "问题", "情况", "方面", "进行", "出现", "存在", "导致", "比较", "非常",
}

_STOP_SINGLE = set("的了和与及在是有为我你他她它这那很都也就还更最等把被给让从对向上下中")


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for word in _cut(text):
        word = word.strip()
        if not word or word in _STOP:
            continue
        if len(word) == 1 and (word in _STOP_SINGLE or not word.isascii()):
            continue
        if re.fullmatch(r"[\W_]+", word):
            continue
        out.append(word.lower())
    return out


# 每条条件的词集合，以及每个词在多少条条件里出现（用于降权常见词）
_COND_TOKENS: dict[str, set[str]] = {
    cid: set(_tokens(name)) for cid, name in CONDITION_NAMES.items()
}
_DF: Counter[str] = Counter()
for tokens in _COND_TOKENS.values():
    _DF.update(tokens)


def match_conditions(message: str, limit: int = 3) -> list[str]:
    """返回按相关度排序的条件 ID 列表。"""
    msg_tokens = set(_tokens(message))
    if not msg_tokens:
        return []

    scored: list[tuple[float, int, str]] = []
    for cid, tokens in _COND_TOKENS.items():
        shared = msg_tokens & tokens
        if len(shared) < 2:
            continue
        # 词越常见权重越低；共享词越多分越高
        score = sum(1.0 / _DF[t] for t in shared if _DF[t])
        if score >= 0.9:
            scored.append((score, len(shared), cid))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [cid for _, _, cid in scored[:limit]]


def demo_analyze(message: str) -> dict:
    """生成演示模式的回复（结构对齐 /api/analyze 的正常返回）。"""
    hits = match_conditions(message)

    if not hits:
        reply = (
            "**演示匹配 · 未接入大模型**\n\n"
            "我还没能从这段描述里识别出明确的条件。可以再具体说说：\n"
            "- 资金：自有资金、现金流、融资情况\n"
            "- 市场：客户、渠道、竞争、价格\n"
            "- 团队：关键岗位、人才、协作\n"
            "- 外部：政策、供应链、行业周期\n\n"
            "> 配置 `DEEPSEEK_API_KEY` 并写好 `prompt.txt` 后，系统会用大模型自动抽取条件。"
        )
        return {"reply": reply, "hits": [], "suggestions": ["补充资金情况", "补充市场情况", "重新描述"], "demo": True}

    lines = [
        "**演示匹配 · 未接入大模型**",
        "",
        "按本地条件库，我从你的描述里初步识别到以下条件：",
        "",
    ]
    for cid in hits:
        lines.append(f"- **{cid}** {CONDITION_NAMES[cid]}")
    lines += [
        "",
        "这些对吗？有没有要补充或更正的？",
        "",
        "> 这是基于关键词的本地演示匹配；配置 `DEEPSEEK_API_KEY` 并写好 `prompt.txt` 后，"
        "系统会改用大模型做条件抽取与补全。",
    ]
    return {
        "reply": "\n".join(lines),
        "hits": hits,
        "suggestions": ["对，继续", "还有要补充的", "重新描述"],
        "demo": True,
    }
