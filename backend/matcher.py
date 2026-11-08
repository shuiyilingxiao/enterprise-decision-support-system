import json

def load_strategies(path):
    raw = open(path, encoding="utf-8").read().strip()
    if raw.startswith("["):
        return json.loads(raw)
    items, buf, depth = [], "", 0
    for ch in raw:
        buf += ch
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    items.append(json.loads(buf.strip().rstrip(",")))
                except json.JSONDecodeError:
                    pass
                buf = ""
    seen, out = set(), []
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def match(confirmed_ids, strategies, min_coverage=0.5, min_hits=2, top_k=6):
    user = set(confirmed_ids)
    results = []

    for s in strategies:
        group = set(s.get("condition_group") or [])
        if not group:
            continue
        hit = user & group
        if len(hit) < min_hits:
            continue
        coverage = len(hit) / len(group)
        if coverage < min_coverage:
            continue
        results.append({
            "coverage": round(coverage, 3),
            "hit_count": len(hit),
            "matched": sorted(hit),
            "missing": sorted(group - user),
            "strategies": s["strategies"],
            "cases": s.get("cases", []),
        })

    results.sort(key=lambda x: (-x["coverage"], -x["hit_count"], len(x["missing"])))
    return results[:top_k]