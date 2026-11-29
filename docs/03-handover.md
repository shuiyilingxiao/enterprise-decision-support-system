# 交接说明

> 面向接手继续开发的同学。目标：半小时内看懂现状，知道该动哪里、别动哪里。

---

## 一、5 分钟跑起来

```powershell
cd enterprise-decision-support-system-main
pip install -r requirements.txt
cd backend
python -m uvicorn main:app --port 8000
```

浏览器打开 <http://127.0.0.1:8000>，点「体验」进对话页。

不配 Key 也能跑（走关键词兜底，返回 `demo: true`）。要接真模型：

```powershell
$env:DEEPSEEK_API_KEY="sk-xxxx"   # 启动时读取，改完必须重启
```

跑测试（不用 pytest）：

```powershell
cd tests
python test_matcher.py      # 54 项
python test_api.py          # 19 项
python test_calibration.py  # 19 项
```

---

## 二、代码地图

先读这三个，按顺序：

| 顺序 | 文件 | 看完你会知道 |
| --- | --- | --- |
| 1 | `backend/matcher.py` | 匹配怎么算、缺口怎么出、四类判定怎么判 |
| 2 | `backend/main.py` | 请求怎么进来、两种模式怎么分流、多轮怎么累加 |
| 3 | `backend/llm.py` + `prompts/` | 模型在哪被调用、提示词怎么拼 |

其余：

```
condition.py     45 条条件 + 5 组 + sort_ids（顺序工具）
calibrate.py     逻辑回归：特征、训练、模型读写
demo_matcher.py  无模型时的关键词兜底（只用 match_conditions）
auth.py          注册/登录/会话/验证码
history.py       云端对话历史 CRUD
mailer.py        SMTP 发信
```

---

## 三、一次请求怎么走

```
POST /api/analyze {message, mode, conversation_id}
  │
  ├─ rate_guard()            按 IP 滑动窗口，20 次/分钟
  │
  ├─ mode == "evaluate"?
  │    └─ do_evaluate()
  │         llm.structure_strategy()  → 所需条件/假设/资源
  │         matcher.match()           → 候选切片
  │         matcher.judge()           → 四类判定（规则 or 概率）
  │         llm.explain()             → 人话（失败则用模板）
  │
  └─ 否 → do_match()
           resolve_conditions()      → 本句条件（模型 or 关键词）
           条件累积：旧 ∪ 本句 − negated
           matcher.match()           → 候选切片
           llm.explain()
```

---

## 四、几个"为什么"，别轻易改

**1. 为什么判定不让模型做？**
"不可用"这种结论必须可追溯（覆盖率多少、缺哪个条件、参照哪条切片）。模型给结论就没法解释，也没法在论文里论证。所以：**模型只翻译，判断在 Python。**

**2. 为什么多轮累积在服务端做？**
原方案是把历史文本一起喂给模型让它合并，实测第二轮会把第一轮抽出的条件丢掉（加了"必须保留"的提示词也没用）。改成集合运算后确定、可复现。模型只做"这一句 → 几个 ID"的单步任务，准确率反而更高。

**3. 为什么手写逻辑回归，不用 sklearn？**
依赖只有 fastapi/uvicorn/requests，不想为了 200 行代码引入 numpy/sklearn；系数可读（能写进论文）；几百到几千样本，纯 Python 训练毫秒级。

**4. 为什么匹配用覆盖率而不是 Jaccard？**
非对称：切片需要 4 个条件，用户满足 1 个就是 25%，与他多报了多少无关。Jaccard 会冤枉"话多"的用户。

**5. 为什么 `matcher.py` 不 import llm？**
保持纯函数，测试可以完全离线。`calibrate.build_training_set()` 里反向延迟 import matcher 是刻意的（避免循环依赖）。

---

## 五、坑（都是真的踩过）

| 坑 | 说明 |
| --- | --- |
| `backend/prompt.txt` | **已作废**，没有代码读它。看到它别改，改了不生效 |
| `demo_matcher.demo_analyze()` | 没人调了，只剩 `match_conditions()` 在用 |
| 条件数是 45 不是 46 | 注释和旧 README 写 46，字典实际 45，编号连续无断档。以字典为准 |
| 会话状态在内存 | 重启即丢；多 worker 各记一份。要持久化得落库 |
| `conversation_id` 无鉴权 | 知道别人会话 ID 就能读到其累积条件。接登录态后应绑 `user_id` |
| 限流是进程内 | 与上面同理，多 worker 会放大限额 |
| `outcome` 缺失 | 没有 `fail` 样本时，"不可用"分支永远不会触发 |
| 表外条件 ID | 会被静默丢弃（记在 `unknown_conditions`），不会报错 |

---

## 六、待办（按优先级）

| 优先级 | 事项 | 验收标准 |
| --- | --- | --- |
| P0 | 补切片数据，**尤其是失败案例** | ≥50 条带 outcome；`python -m calibrate` 能训出模型 |
| P0 | 校准阈值 | 用真实数据跑 `python -m calibrate`，看 AUC > 0.7 |
| P1 | 会话状态落库 | 重启后多轮条件不丢 |
| P1 | 前端条件/资源输入 | 评估模式可以分别填战略、条件、资源 |
| P2 | 分页/筛选 | `/api/conditions` 之外再加按组筛选切片 |
| P2 | 切片管理接口 | 增删改切片，替代手工编辑 JSONL |

---

## 七、常见改动怎么做

**加一条条件**：`condition.py` 的 `CONDITION_NAMES` 加一行，`sort_ids` 自动按新顺序排，提示词里的 `{{CATALOG}}` 自动带上。不需要改别的。

**加一条切片**：往 `data/slices.jsonl` 追加一行（格式见 README）。文件 mtime 一变，缓存自动失效，不用重启。

**调阈值**：`matcher.py` 顶部（`USABLE_COVERAGE` / `CONDITIONAL_COVERAGE` / `FAILURE_COVERAGE` / `MIN_COVERAGE`）；
概率路径的阈值在 `calibrate.py`（`P_USABLE` / `P_CONDITIONAL`）。

**换模型供应商**：只改 `llm.py` 里的 `API_URL` / `MODEL` / 调用格式；`main.py` 不用动。

**改提示词**：`prompts/*.txt`，改完立刻生效（每次请求都重新读文件），不用重启。

---

## 八、调试技巧

1. **看判定依据**：响应里 `evidence.verdict.basis` 是 `rules` 还是 `calibrated`，`probability` 有没有值。
2. **看抽取结果**：`evidence.condition_evidence` 是"条件 → 用户原话"，能直接判断模型抽错没有。
3. **看匹配明细**：`evidence.matches[*]` 里有 `coverage` / `shared` / `missing`，算得对不对一眼能验。
4. **怀疑缓存**：`matcher.load_slices()` 按 mtime 缓存，改文件后如果没生效，先看 mtime。
