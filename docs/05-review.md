# 检阅说明（给组长）

> **第 08 周更新**：案例库 261 → **1012 条**（60 个行业；已删除最初两条示例），条件表 68 → **77 条**（第 08 周补 3 条，本次再补 6 条：F2-5、N4-4、P1-3、R5-2、E3-3、E7-4）；
> 修复了 9 行尾逗号（会导致所有接口 500）；已把 753 条新数据统一转换成系统字段
> （`core_resources` → `resources`、`company` → `label`、行业提到顶层）；
> `normalize_slice` 同时保留兼容这套原始写法，以后直接追加原始格式也不会坏；
> 按你的要求删掉了数据里的 `source` 字段。

本轮改动集中在两件事：**把案例数据接进系统**、**按需求分析报告改造匹配与输出**。
下面按"数据 → 代码 → 接口 → 怎么跑 → 已知问题"的顺序说明，方便逐项核对。

---

## 一、数据接入

### 1. 条件表 45 → 77 条

用了你给的 `condition.py`（多 23 条，都有中文描述）。原有接口保留：
`ID_ORDER`、`sort_ids`、`GROUP_NAMES`、`short_name`。

### 2. 案例库 1012 条

你给的 `condition_strategy.json` 有格式问题，直接读会报错：

- 对象之间缺逗号（26 处 `}` 紧跟 `{`）
- 整个文件没有外层方括号

修复方式（`_convert_slices.py`，未入库）：

```python
body = raw[raw.find("{"):raw.rfind("}") + 1]
body = re.sub(r"}\s*\n\s*{", "},\n{", body)
items = json.loads("[" + body + "]")     # → 259 条
```

导入结果：

| 指标 | 结果 |
| --- | --- |
| 解析条数 | 259 |
| 合计 | 1012 |
| 空条件组 | 0 |
| 未知条件 ID | 0 |
| 行业数 | 13 |

字段映射：

| 原字段 | 新字段 | 说明 |
| --- | --- | --- |
| `condition_group` | 同名 | 条件 ID 数组 |
| `strategies` | 同名 | 做法文本数组 |
| `core_resources`（二维） | `resources`（一维） | **拍平了**，见"已知问题 ②" |
| `cases[].company` | `cases[].label` | 公司名 |
| `cases[].industry/year` | 同名 | 行业、年份 |
| — | `outcome` | 原始数据没有；第 08 周按「团队提供的都是成功案例」统一补为 `success` |

---

## 二、代码改动

### `backend/matcher.py`（核心）

**删除**（需求文档明确禁止"可用/不可用"判定）：

```python
USABLE_COVERAGE / CONDITIONAL_COVERAGE / FAILURE_COVERAGE
VERDICT_LABEL
judge()            # 输出"可用 / 有条件可用 / 不可用"
_judge_by_rules()
```

**新增**：

| 函数 | 作用 |
| --- | --- |
| `search(conditions, slices, must_conditions, industry, top_k)` | 两段式检索：行业限定 → 硬约束 → 软条件排序 |
| `_scan(query, must, items)` | 扫描逻辑，供行业放宽时复用 |
| `required_conditions(item)` | 读案例的必需条件（兼容 `core_conditions`） |
| `gap_details(result, provided_resources)` | 逐项差距、条件/资源差距率、可比较项、信息覆盖率 |
| `industries(slices)` | 库中的行业列表（按条数降序） |

**硬约束（一票否决）**：

| 原因码 | 含义 |
| --- | --- |
| `must_not_covered` | 用户点名"必须具备"的条件，案例没记录 → 排除 |
| `required_not_met` | 案例标为必需的条件，用户不具备 → 排除 |

### `backend/main.py`

- 会话状态从"只有条件"扩成"条件 + 资源"：
  `_state()` / `prior_resources()` / `remember_conditions(cid, ids, resources)`
- `resolve_conditions()` 返回值从四元组改成字典：
  `{conditions, source, evidence, negated, industry, resources}`
- 新增 `guess_industry()`：无模型时用关键词兜底（支持"光伏"→"光伏制造"这类短名）
- 渲染层重写：`render_case(..., focus="case"|"gap")`、`render_excluded()`、`build_report(...)`
- 删除 `render_matches()`

### `backend/llm.py`

- `extract_conditions(text, industry_options=None)` 现在同时返回 `industry`、`resources`
- 新增 `_texts_of()`：把 `["a", {"name":"b"}]` 归一成 `["a","b"]` 并去重
- `requests` 改为函数内延迟导入（未装依赖时仍可跑纯逻辑测试）

### `backend/prompts/`

| 文件 | 改动 |
| --- | --- |
| `extract.txt` | 新增 `industry`、`resources` 两个输出字段；行业只能从给定清单里选；资源只抽"用户自己拥有的" |
| `structure.txt` | 规定 `assumptions` 不得出现条件 ID（这些文字直接展示给用户） |

### `frontend/function.html`

- `mdToHtml()` 重写：支持标题分级（`#`~`####`）、`---` 分隔线、`>` 引用块、缩进子项
- 报告排版：`.md-h1/.md-h2/.md-h3`、`.md-hr`、`.md-quote`，机器人气泡宽度 82% → 94%
- 会话历史按模式隔离（找案例列表里不出现比差距的对话）
- 切换模式不再"改写当前对话的模式"，也不再凭空新建对话

---

## 三、接口变更

### 请求体新增字段

```python
class ChatReq:
    must_conditions: list[str]   # 用户点名的硬约束条件
    resources: list[str]         # 用户已有资源
    extra_conditions: list[str]  # 自由文本补充条件（服务端转 ID）
    industry: str | None         # 手动指定行业

class MatchReq:
    must_conditions / resources / industry
```

### 返回体新增字段

```python
{
  "evidence": {
    "conditions": [...], "resources": [...],
    "industry": "光伏制造", "industry_pool": 32, "industry_fallback": False,
    "matched": [...], "excluded": [...]
  }
}
```

`/api/match` 额外返回 `industry`、`industry_pool`、`gaps`（逐项差距）。

---

## 四、怎么跑

```bash
pip install -r requirements.txt
cd backend
set DEEPSEEK_API_KEY=你的key
python -m uvicorn main:app --port 8000
```

浏览器打开 `http://127.0.0.1:8000`。
不配 key 也能跑，会退回关键词抽取（准确率低，报告标题会注明）。

自检：

```bash
python tests/test_matcher.py    # 63 项
python tests/test_api.py        # 23 项
```

---

## 五、几点说明（需要你判断的部分）

### ① 案例全部是成功案例（这是设计如此，不是缺口）

团队提供的 1012 条（1034 个案例条目）都是成功案例，`outcome` 已统一标为 `success`。
系统定位是"参考别人怎么做的"，不是"预测这么做行不行"，所以**不需要失败案例作对照**。
相应地，系统只列"怎么做的、需要什么、你和它的差距"，不做成功率预测、也不给"可用/不可用"判定。

### ② 策略与资源的对应关系丢了

原始 `core_resources` 是二维数组（每条策略对应一组资源），我导入时拍平成一维，
所以现在只能说"这套做法共需要 4 项"，没法说"第二条策略需要哪两项"。

要恢复的话，数据格式需要改成：

```json
"strategies": [
  {"text": "以特色原料做差异化", "resources": ["原料采购渠道", "产品研发能力"]}
]
```

### ③ 来源未登记

目前 `source` 字段统一是"组长整理的企业案例库（来源待登记）"，
需求文档要求的"来源 URL / 页码"还没有。

### ④ 行业识别会放宽

用户提到某个行业、但该行业案例里没有条件重合的，系统会放宽到全部行业，
并在报告首行注明"同行业没有匹配，已放宽到全部 1012 条案例"。
这是为了避免"什么都没找到"，但如果你们希望严格限定，可以改成直接返回空。

### ⑤ 条件抽取依赖模型

没配 API key 时退回关键词匹配（`match_conditions`），准确率明显下降，
报告标题会显示"未配置大模型，用本地关键词抽取"。

---

## 六、与上一版交付包（HEIT-DSS-交付包）的差异

上一版包里有、这一版没有的：

| 文件 | 原因 |
| --- | --- |
| `backend/calibrate.py` | 逻辑回归校准器，已按"匹配算法不用逻辑回归、只做机械匹配"的要求移除（提交 `cda8885`） |
| `tests/test_calibration.py` | 随校准器一并移除 |

这一版新增的：

| 文件 | 说明 |
| --- | --- |
| `docs/05-review.md` | 本文档 |
| `data/slices.jsonl` | 1012 条真实案例（已删除 2 条示例） |
| `backend/condition.py` | 45 条 → 77 条 |

其余目录结构、文件名与上一版保持一致。

---

## 七、本轮提交记录

```
539ffa3  feat: 按需求文档改造为差距分析（去判定 + 硬约束 + 案例库）
c212046  feat: 按行业限定候选范围
083ba79  feat: 从对话里抽取用户已有资源
2f6b7bf  style(frontend): 优化报告排版
ce53264  style: 去掉内部编号、来源行，改用中文名与「你说了/你没说」
```

（中间有几次前端入口的改动已按你的意见回退，最终形态是：首页一个「立即开始」按钮，
对话页底部保留模式切换条。）
