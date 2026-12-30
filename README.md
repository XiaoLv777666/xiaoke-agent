# 小科同学 · 学习搭子智能体（XiaoKe Study Agent）

> GitHub 仓库：<https://github.com/XiaoLv777666/xiaoke-agent>

> 信息科学与技术 · 课程大作业「课后小组作业」第 1 项：**做一个智能体**

一个**只用 Python 标准库**实现的 ReAct 智能体：有大模型时调用大模型做决策，没有 API Key 时自动切换到内置的「本地规则大脑」，因此**零依赖、零配置也能完整跑通并演示**。

它不只是聊天：它会真的调用工具帮你算数、记待办、存笔记、排复习计划、从题库抽题并批改答案，而且每一步的 **思考 → 行动 → 观察** 都清清楚楚地打印出来。

---

## ✨ 亮点一览

| 能力 | 说明 |
|---|---|
| 🧠 双大脑 | `LLMBrain`（OpenAI 兼容接口，DeepSeek / 通义千问 / Kimi / OpenAI / 本地 Ollama 均可）+ `LocalBrain`（离线意图规则引擎，自动兜底） |
| 🛠 6 件工具 | `calculator` `get_time` `todo` `note` `study_plan` `quiz`，全部落地成可读的本地数据 |
| 🔁 真正的 Agent 循环 | 思考 → 选择工具 → 观察结果 → 再思考，可多步；`max_steps` 防止死循环 |
| 🧾 过程透明 | 终端四段式追踪（思考 / 行动 / 观察 / 回答），并记录事件流，方便测试与课程演示 |
| 💾 长期记忆 | 对话摘要落盘 `data/memory.json`，只保留最近 N 轮；支持 `/history`、`/export` 导出 Markdown |
| 🛡 安全设计 | 计算器用 **AST 白名单**求值，**绝不使用 `eval`**；工具异常统一转为观察结果，不会让智能体崩溃 |
| 🎬 一键演示 | `python xiaoke_agent.py --demo` 自动跑完 13 个场景（使用临时目录，不污染个人数据） |
| ✅ 35 个单元测试 | 含用「假模型」驱动完整 ReAct 循环的测试，覆盖多步工具调用、格式纠错、工具不存在、模型报错等异常路径 |

---

## 🚀 快速开始

环境要求：**Python 3.9+**，不需要安装任何第三方包。

```bash
cd 01-agent

# 1. 看自动演示（推荐第一次运行先看这个）
python xiaoke_agent.py --demo

# 2. 进入交互对话
python xiaoke_agent.py
# Windows 也可以直接双击 start.bat

# 3. 只问一个问题
python xiaoke_agent.py --ask "帮我算一下 (128 + 72) × 3 ÷ 5"

# 4. 检查运行环境 / 查看配置
python xiaoke_agent.py --check
```

> 第一次运行没有配置 API Key 时，会自动使用**本地大脑（离线规则引擎）**，所有功能都可以正常演示。

### 接入大模型（可选）

复制 `.env.example` 为 `.env`，填入你的 Key 即可（支持任何 OpenAI 兼容接口）：

```ini
# DeepSeek（默认）
LLM_API_KEY=sk-你的key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

# 通义千问 DashScope 示例
# LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# LLM_MODEL=qwen-plus

# 本地 Ollama 示例（Key 随便填一个非空值即可）
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_MODEL=qwen2.5:7b
```

配置优先级：`LLM_API_KEY` / `XIAOKE_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`，也可以用环境变量直接传入。任何时候加 `--offline` 都能强制使用离线大脑。

---

## 🧭 智能体架构

```mermaid
flowchart LR
    U[用户输入] --> A[StudyAgent<br/>ReAct 主循环]
    A -->|读取最近 6 条| M[(Memory<br/>data/memory.json)]
    A --> B{大脑 Brain}
    B -->|配置了 API Key| L[LLMBrain<br/>OpenAI 兼容 /chat/completions]
    B -->|未配置 / --offline| R[LocalBrain<br/>意图规则引擎]
    L -->|Thought + Action + JSON| A
    R -->|Action + JSON| A
    A -->|统一调用 call name args| T[ToolBox 工具层]
    T --> T1[calculator]
    T --> T2[get_time]
    T --> T3[todo]
    T --> T4[note]
    T --> T5[study_plan]
    T --> T6[quiz]
    T1 & T2 & T3 & T4 & T5 & T6 --> O[Observation 文本]
    O -->|写回 scratchpad| A
    A --> F[Final Answer → 用户]
    A -.事件流.-> P[TracePrinter<br/>思考 / 行动 / 观察 / 回答]
```

### 一次完整循环长什么样

```
你   > 帮我算一下 (128 + 72) × 3 ÷ 5 等于多少
  思考 │ 识别到计算需求，调用 calculator 工具更可靠，也能避免心算出错。
  行动 │ calculator({"expression": "(128 + 72) × 3 ÷ 5"})
  观察 │ 结果：120

小科 │ 结果：120
```

接入大模型后，同样的循环由模型自己决定调用哪个工具；如果模型没有按格式输出，智能体会把错误当成一条观察结果反馈给它重新输出（最多纠正 2 次），而不是直接把异常抛给用户。

---

## 🧰 工具一览

| 工具 | 参数 | 作用 | 数据落地 |
|---|---|---|---|
| `calculator` | `expression` | 安全计算数学表达式，支持 `× ÷`、`^`、`的 N 次方`、`100 的 15%`、`sqrt / log / sin` 等 | — |
| `get_time` | 无 | 当前日期、星期、时间 | — |
| `todo` | `action` (add/list/done/remove), `content`, `index` | 学习待办清单 | `data/todos.json` |
| `note` | `action` (save/list/read/search), `title`, `content`, `query` | 学习笔记（保存 / 列表 / 阅读 / 搜索） | `data/notes.json` |
| `study_plan` | `days`, `minutes`, `topics` | 生成「新学 + 间隔复习(1/3/7 天) + 自测 + 最后一天模拟」的备考计划 | — |
| `quiz` | `action` (next/answer/skip/stats), `topic`, `answer` | 从 `data/question_bank.json` 抽题、按关键词批改、讲解、统计 | 内存状态 |

题库内置 **17 道信息科学与技术基础题**，覆盖信息论、计算机基础、数据结构、计算机网络、人工智能、数据库 6 个主题。

---

## 💬 可以这样跟它说

```text
你好，介绍一下你能做什么
帮我算一下 (128 + 72) × 3 ÷ 5 等于多少
现在几点了？
帮我添加待办：复习信息熵公式
查看待办
完成第 1 个待办
记笔记，标题是「信息熵」，内容是 H(X) = -Σ p(x) log₂ p(x)，用来衡量随机变量的不确定性。
查看我的笔记
搜索笔记 不确定性
我要复习人工智能，5 天后考试，每天 90 分钟
考考我信息熵
不会
```

交互模式下的斜杠命令：

| 命令 | 作用 |
|---|---|
| `/help` | 查看帮助 |
| `/tools` | 查看已注册的工具及参数 |
| `/mode` | 查看当前大脑与模型配置（Key 会打码） |
| `/history` | 查看最近的对话记忆 |
| `/export` | 把对话导出为 Markdown 到 `data/exports/` |
| `/clear` | 清空对话记忆（不影响待办和笔记） |
| `/quit` | 退出 |

---

## 📁 目录结构

```
01-agent/
├── xiaoke_agent.py          # 智能体全部源码（单文件，约 1700 行，纯标准库）
├── data/
│   └── question_bank.json   # 内置题库（17 题 · 6 个主题）
├── tests/
│   └── test_agent.py        # 35 个单元测试
├── .env.example             # 大模型配置示例
├── start.bat                # Windows 双击启动
├── demo-output.txt          # 自动演示的完整输出（可直接查看效果）
└── README.md
```

运行时才会生成（已加入 `.gitignore`）：`data/todos.json`、`data/notes.json`、`data/memory.json`、`data/exports/`、`.env`。

---

## 🧪 测试

```bash
cd 01-agent
python -m unittest discover -s tests -v
```

当前结果：**35 个测试全部通过**。测试重点：

- 计算器：优先级、中文表达式、**代码注入与资源滥用拦截**；
- 工具层：待办 / 笔记的增删改查与**重新加载后的持久化**、计划生成、题库自洽性（每道题的参考答案都必须被判为正确）、评分档位、错题 / 跳过 / 统计；
- 离线大脑：意图路由（计算 / 时间 / 待办 / 笔记 / 计划 / 抽题 / 闲聊 / 兜底），两轮抽题作答；
- 大模型链路：`parse_react_output` 对代码块、中文标签、单引号的兼容；用 `FakeTransport` 驱动完整 ReAct 循环，断言第二次请求带上了 `Observation: 结果：42`、历史消息正确注入、格式错误会被纠错、未知工具变成观察结果、模型报错给出友好提示、`max_steps` 生效；
- 演示模式：`--demo` 能完整跑通且不写入仓库的 `data/` 目录。

---

## 🎯 设计取舍与已知边界

1. **为什么不用 function calling，而用文本 ReAct 协议？** 文本协议对所有 OpenAI 兼容服务（包括本地小模型）都通用，也更能展示「思考—行动—观察」这一智能体核心机制；工具调用参数仍强制为 JSON，并用容错解析兼容常见格式偏差。
2. **为什么要有本地大脑？** 课程演示和批改时不一定能联网或有 API Key。离线大脑复用了同一套「大脑接口 + 工具层 + 主循环 + 事件流」，只是把「理解意图」换成了规则，方便对比「规则智能体」和「大模型智能体」的差别。
3. **自动化不等于让模型为所欲为**：计算器拒绝任意代码执行；`study_plan`、`quiz` 的评分逻辑是确定性的，模型只负责决定「何时调用、传什么参数」。
4. **已知边界**：离线大脑只认识预设句式，遇到没见过的说法会诚实地兜底并提示配置大模型；真正开放域对话请接入大模型。题库规模有限，适合演示主动回忆流程。

---

## 📚 相关交付

- 技能仓库：`../02-skill/study-plan-coach/`（本智能体 `study_plan` 工具的完整加权排程版本）
- 网页小项目：`../03-project/index.html`（「记忆实验室」，把间隔复习做成可交互的可视化应用）
