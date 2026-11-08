from pathlib import Path
import json, re
import requests
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from conditions import CONDITION_NAMES
from matcher import load_strategies, match

API_KEY = "123456"
API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-chat"

BASE = Path(__file__).parent
EXTRACT_FILE = BASE / "prompts" / "extract.txt"
GENERATE_FILE = BASE / "prompts" / "generate.txt"

app = FastAPI()
STRATEGIES = load_strategies(BASE / "strategies.json")


class Req(BaseModel):
    message: str
    mode: str = "match"
    sub_mode: str | None = None
    conversation_id: str | None = None
    history: list | None = None
    selected_hits: list[str] | None = None


def read_prompt(path):
    if not path.exists():
        raise HTTPException(500, f"{path.name} 不存在")
    return path.read_text(encoding="utf-8").strip()


def build_catalog():
    return "\n".join(f"{cid} {name.split('，')[0]}" for cid, name in CONDITION_NAMES.items())


def call_llm(prompt, temperature=0.1):
    r = requests.post(API_URL, headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }, json={
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature
    }, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse_json(raw):
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        s = s[start:end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


@app.post("/api/analyze")
def analyze(req: Req):
    if req.selected_hits:
        return handle_confirm(req)
    return handle_extract(req)


def handle_extract(req):
    tpl = read_prompt(EXTRACT_FILE)
    prompt = tpl.replace("{{CATALOG}}", build_catalog()).replace("{{MESSAGE}}", req.message)
    raw = call_llm(prompt)

    data = parse_json(raw)
    hits = [h for h in data.get("hits", []) if h in CONDITION_NAMES]

    if hits:
        reply = "我识别到以下条件，请确认："
    else:
        reply = "没识别到明确条件，能再具体说说吗？"

    return {
        "reply": reply,
        "hits": [{"id": cid, "name": CONDITION_NAMES[cid]} for cid in hits],
        "phase": "confirming",
        "raw": None if hits else raw,
    }


def handle_confirm(req):
    matched = match(req.selected_hits, STRATEGIES)

    if not matched:
        return {
            "reply": "按目前条件，策略库里没有足够匹配的策略。可以再补充一些条件。",
            "phase": "confirming",
            "matched": [],
        }

    tpl = read_prompt(GENERATE_FILE)
    cond_text = "\n".join(f"- {cid} {CONDITION_NAMES.get(cid, cid)}" for cid in req.selected_hits)
    strat_text = format_matched(matched)

    prompt = tpl.replace("{{CONDITIONS}}", cond_text).replace("{{STRATEGIES}}", strat_text)
    reply = call_llm(prompt, temperature=0.6)

    return {
        "reply": reply,
        "phase": "done",
        "matched": matched,
    }


def format_matched(matched):
    blocks = []
    for i, m in enumerate(matched, 1):
        cases = "、".join(f"{c['label']}({c['year']})" for c in m["cases"]) or "无"
        blocks.append(
            f"### 候选{i}（匹配度 {m['coverage']:.0%}）\n"
            f"- 策略：{'；'.join(m['strategies'])}\n"
            f"- 案例：{cases}\n"
            f"- 命中：{', '.join(m['matched'])}\n"
            f"- 缺失：{', '.join(m['missing']) or '无'}"
        )
    return "\n\n".join(blocks)


app.mount("/", StaticFiles(directory="public", html=True), name="static")