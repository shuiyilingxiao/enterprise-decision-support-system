# HEIT-DSS

**企业决策支持系统** / History-Empirical and Interdisciplinary Theory-based Decision Support System

> 让战略决策有史可依，有据可查。

---

## 这是什么

HEIT-DSS 是面向**企业或个人**战略决策的智能支持系统。

传统战略咨询依赖专家经验，周期长、成本高；通用大模型能快速给建议，但存在幻觉、缺依据、无法验证的问题。

HEIT-DSS 的思路是：**把历史案例编码成"条件 → 策略 → 结果"的结构化切片，用用户描述出的处境条件去匹配，再输出有历史依据、可追溯的结论。**

关键设计：**模型只负责"理解"和"解释"，判断由规则计算。**

---

## 两条工作流

### A. 战略评估（evaluate）

> 用户："我打算收购一家研发阶段的公司拿核心资产，能不能干？"

```
战略 + 条件 + 资源
   ↓ 大模型结构化
所需条件 / 关键假设 / 所需资源
   ↓ Python 匹配（覆盖率、缺口）
历史切片 + 缺口清单
   ↓ Python 判定 + 大模型解释
可用 / 有条件可用 / 不可用 / 证据不足
```

### B. 条件匹配（match）

> 用户："我们是跨行业进来的，渠道被锁死，客户还担心产品没安全记录。"

```
处境描述
   ↓ 大模型抽取（每条条件附用户原话）
条件 ID 集合
   ↓ Python 匹配
历史切片 + "你还缺哪些条件"
```

两条链路共享同一套匹配引擎和解释层，差别只在**入口**和**要不要下判定**。

---

## 系统架构

```
┌──────────────────────────────────────────┐
│ 前端 frontend/   （纯静态，无构建）        │
│  首页 / 登录 / 注册 / 对话页（两种模式）    │
└───────────────────┬──────────────────────┘
                    │ HTTP
┌───────────────────▼──────────────────────┐
│ 接口层 main.py                            │
│  /api/analyze（对话，按 mode 分流）        │
│  /api/match  /api/evaluate（结构化）      │
│  /api/conditions  /api/health             │
└───────┬───────────────────────┬──────────┘
        │                       │
┌───────▼─────────┐   ┌─────────▼──────────┐
│ 理解 / 解释      │   │ 匹配 / 判定         │
│ llm.py           │   │ matcher.py         │
│ prompts/*.txt    │   │ （纯规则，无模型）   │
└───────┬─────────┘   └─────────┬──────────┘
        │                       │
   DeepSeek API          data/slices.jsonl
```

**分层原则**：`matcher.py` 是纯函数（不联网、不读库、不用模型），所以能单独测试。
模型挂了只影响抽取精度和措辞，不影响判定结论。

---

## 快速开始

需要 Python 3.10+。

```powershell
# 1. 装依赖
pip install -r requirements.txt

# 2. 启动（在项目根目录）
cd backend
python -m uvicorn main:app --port 8000

# 3. 浏览器打开
#    http://127.0.0.1:8000
```

**不配 API Key 也能跑**，此时走关键词兜底：接口会返回 `"demo": true`，回复里会注明"未配置大模型"。

配置模型（可选）：

```powershell
$env:DEEPSEEK_API_KEY="sk-xxxx"      # Key 是启动时读取的，改完要重启
cd backend
python -m uvicorn main:app --port 8000
```

---

## 接口

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/analyze` | POST | 对话页入口，按 `mode` 分流（`match` / `evaluate`） |
| `/api/match` | POST | 给条件 ID，返回匹配切片 + 判定（不需要模型） |
| `/api/evaluate` | POST | 给战略，返回可用性判定 + 证据链 |
| `/api/conditions` | GET | 45 条条件按 5 组输出 |
| `/api/health` | GET | `{ok, version, llm, slices}` |

`/api/analyze` 入参：

```json
{
  "message": "我们渠道被锁死了…",
  "mode": "match",
  "conversation_id": "conv-1",
  "reset": false
}
```

`conversation_id` 用于多轮：服务端按会话累积已确认的条件，同一 ID 连续对话时条件只增不减；
`reset: true` 清空重来。

账号体系（注册 / 登录 / 邮箱验证码 / 找回密码 / 云端对话历史）在 `auth.py`、`mailer.py`、`history.py`，
接口见 `/api/auth/*` 与 `/api/conversations`。

---

## 数据格式

历史切片存在 `data/slices.jsonl`，一行一条：

```jsonc
{
  "id": "slice-0001",
  "condition_group": ["P3-1", "E2-1", "R1-1", "N2-3"],   // 该策略成立所需条件
  "core_conditions": ["E2-1"],                            // 必要条件（可选，缺省视为无）
  "strategies": ["高价收购研发阶段公司获取核心资产"],        // 或 [{"id": "...", "text": "..."}]
  "resources": ["资金", "并购团队"],                       // 或用 resource_group / resource_groups
  "cases": [{"label": "索非布韦", "year": 2011, "outcome": "success"}],
  "task_type": "market_entry",
  "industry": "制药"
}
```

- 条件 ID 必须是 `backend/condition.py` 里的 45 条之一，表外 ID 会被丢弃并记录在 `unknown_conditions`
- `outcome` 取 `success` / `fail` / `conditional`，**没有它就无法判定"不可用"**
- 资源支持四种写法：字符串、字符串数组、`[{name, amount}]`、`{"组名": ["资源", ...]}`

---

## 匹配与判定

**覆盖率**（非对称，分母是切片需要的条件数）：

```
覆盖率 = |用户条件 ∩ 切片条件| / |切片条件|
```

低于 `MIN_COVERAGE = 0.30` 直接丢弃，按 `(核心条件齐备, 覆盖率, 命中数, jaccard)` 排序取前 3。

**判定是纯规则计算，不涉及任何模型**（保证结论可追溯、可复现）：

| 情况 | 判定 |
| --- | --- |
| 没有任何候选切片 | 证据不足 |
| 有高相似切片且历史上失败（覆盖率 ≥ 0.6） | 不可用 |
| 覆盖率 ≥ 0.8 且核心条件齐备 | 可用 |
| 覆盖率 ≥ 0.4 | 有条件可用 |
| 其余 | 证据不足 |

阈值集中在 `matcher.py` 顶部，业务口径变了只改一处。

---

## 测试

```powershell
cd tests
python test_matcher.py       # 54 项：匹配、缺口、判定、资源、缓存
python test_api.py           # 19 项：限流、会话状态、条件合并
```

不依赖 pytest，直接跑。

---

## 项目状态

- [x] 条件库（45 条，5 组）
- [x] 条件抽取（模型 + 关键词兜底，带原话依据）
- [x] 条件—切片匹配引擎（覆盖率、缺口、排序）
- [x] 战略评估（四类判定 + 证据链）
- [x] 多轮条件累积
- [x] 账号体系 / 邮箱验证码 / 找回密码 / 云端历史
- [ ] 历史切片数据（当前只有 2 条示例，且缺少失败案例）
- [ ] 前端条件勾选 / 资源输入界面
- [ ] 企业试点验证
- [ ] 论文撰写

## 已知问题

1. **数据严重不足**：`slices.jsonl` 只有 2 条且都是成功案例，多数输入会返回"没有相似情形"；没有失败样本时"不可用"判定永远触发不了。
2. **会话状态存在内存**：服务重启即丢，多 worker 部署不一致。
3. **`conversation_id` 未做用户校验**：知道别人会话 ID 就能看到其累积条件，接入登录态后应绑定 `user_id`。
4. **条件数注释不一致**：`condition.py` 首行注释写"46 个"，字典实际 45 条，编号连续无断档。

---

## 目录结构

```
backend/
  main.py           FastAPI 应用、路由、渲染、限流、多轮状态
  matcher.py        条件—切片匹配引擎 + 四类判定（纯计算，不联网）
  llm.py            大模型调用层（抽取 / 结构化 / 解释）
  prompts/          三个提示词模板
  condition.py      45 条条件与分组
  demo_matcher.py   关键词兜底（无模型时用）
  auth.py mailer.py history.py   账号、邮件、对话历史
frontend/           12 个静态页面
data/               slices.jsonl（切片）、auth.db（运行时生成）
docs/               立项报告、开发日志、交接说明
tests/              两个测试脚本
```

---

## 作者

北京邮电大学 · 人工智能专业

## 许可

（待定）
