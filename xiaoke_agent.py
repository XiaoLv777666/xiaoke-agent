#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
小科同学 · 学习搭子智能体（XiaoKe Study Agent）

一个只用 Python 标准库实现的 ReAct 智能体：
  * 有「大脑」：默认使用本地规则大脑离线运行；配置 LLM_API_KEY 后切换为大模型大脑（OpenAI 兼容接口）；
  * 有「手脚」：计算器 / 时间 / 待办 / 笔记 / 复习计划 / 抽题测验 六件工具；
  * 有「记忆」：多轮对话与会话轨迹持久化到 data/ 目录；
  * 有「透明度」：每一步的 思考 → 行动 → 观察 都会打印出来，方便课程演示。

用法：
    python xiaoke_agent.py                # 交互式对话
    python xiaoke_agent.py --demo         # 自动演示（使用临时数据目录）
    python xiaoke_agent.py --ask "1+1等于几" # 单轮问答
    python xiaoke_agent.py --offline      # 强制离线规则大脑
    python xiaoke_agent.py --check        # 查看配置与运行环境
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:  # Windows 控制台下的中文输出保护
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
except Exception:
    pass

VERSION = "1.0.0"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = APP_DIR / "data"
WEEKDAYS_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# ---------------------------------------------------------------------------
# 小工具：终端颜色、宽度对齐、.env 加载
# ---------------------------------------------------------------------------


class Colors:
    """极简 ANSI 配色（不依赖第三方库；管道/非终端环境下自动关闭）。"""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def _wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def dim(self, t: str) -> str:
        return self._wrap(t, "2")

    def bold(self, t: str) -> str:
        return self._wrap(t, "1")

    def red(self, t: str) -> str:
        return self._wrap(t, "31")

    def green(self, t: str) -> str:
        return self._wrap(t, "32")

    def yellow(self, t: str) -> str:
        return self._wrap(t, "33")

    def cyan(self, t: str) -> str:
        return self._wrap(t, "36")

    def magenta(self, t: str) -> str:
        return self._wrap(t, "35")


def display_width(text: str) -> int:
    """计算字符串在终端里的显示宽度（中文算 2 列）。"""
    width = 0
    for ch in text:
        width += 2 if ord(ch) > 0x2E80 else 1
    return width


def pad_display(text: str, width: int) -> str:
    return text + " " * max(0, width - display_width(text))


def load_dotenv(path: Path) -> None:
    """读取简单的 KEY=VALUE 配置；不覆盖已经存在的环境变量。"""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _to_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    """把 5 / "5" / "第5个" / "5天" 之类都尽量转成整数。"""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(round(value))
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if not match:
        return default
    try:
        return int(round(float(match.group(0))))
    except ValueError:
        return default


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 大模型客户端（OpenAI 兼容的 /chat/completions）
# ---------------------------------------------------------------------------


class LLMError(Exception):
    """调用大模型失败（网络、鉴权、返回格式等）。"""


class StepParseError(Exception):
    """大模型没有按 ReAct 格式输出。"""


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    temperature: float = 0.2
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        env = os.environ
        api_key = (
            env.get("LLM_API_KEY")
            or env.get("XIAOKE_API_KEY")
            or env.get("DEEPSEEK_API_KEY")
            or env.get("OPENAI_API_KEY")
            or ""
        ).strip()
        base_url = (
            env.get("LLM_BASE_URL") or env.get("XIAOKE_BASE_URL") or "https://api.deepseek.com/v1"
        ).strip().rstrip("/")
        model = (env.get("LLM_MODEL") or env.get("XIAOKE_MODEL") or "deepseek-chat").strip()
        return cls(api_key=api_key, base_url=base_url, model=model)

    def masked_key(self) -> str:
        if not self.api_key:
            return "（未配置）"
        if len(self.api_key) <= 7:
            return "sk-***"
        return f"{self.api_key[:3]}…{self.api_key[-4:]}"


class LLMClient:
    """对 OpenAI 兼容接口的最小封装；transport 可注入，方便单元测试。"""

    def __init__(self, config: LLMConfig, transport: Optional[Callable[[LLMConfig, dict], dict]] = None) -> None:
        self.config = config
        self._transport = transport or self._http_post

    @staticmethod
    def _http_post(config: LLMConfig, payload: dict) -> dict:
        url = config.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=config.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            hint = ""
            if exc.code in (401, 403):
                hint = "（API Key 无效或没有权限）"
            elif exc.code == 404:
                hint = "（接口地址可能写错了，检查 LLM_BASE_URL 是否需要带 /v1）"
            elif exc.code == 429:
                hint = "（请求太频繁或余额不足）"
            raise LLMError(f"模型服务返回 HTTP {exc.code}{hint}：{detail}") from exc
        except Exception as exc:  # URLError / TimeoutError / OSError ...
            raise LLMError(f"无法连接模型服务（{url}）：{exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("模型服务返回的内容不是合法 JSON") from exc

    def chat(self, messages: List[dict]) -> str:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
        }
        data = self._transport(self.config, payload)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("模型返回的数据结构不符合预期（缺少 choices[0].message.content）") from exc
        if not isinstance(content, str):
            raise LLMError("模型返回的内容为空")
        return content.strip()


# ---------------------------------------------------------------------------
# 工具系统
# ---------------------------------------------------------------------------

_ALLOWED_FUNCS: Dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "fabs": math.fabs,
    "degrees": math.degrees,
    "radians": math.radians,
    "pow": math.pow,
    "max": max,
    "min": min,
    "round": round,
}
_ALLOWED_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def normalize_expression(expression: str) -> str:
    """把中文数学习惯（×、÷、次方、百分数）转换成 Python 表达式。"""
    text = str(expression).strip()
    table = str.maketrans(
        {
            "×": "*",
            "÷": "/",
            "－": "-",
            "＋": "+",
            "（": "(",
            "）": ")",
            "，": ",",
            "、": ",",
            "−": "-",
            "％": "%",
        }
    )
    text = text.translate(table)
    text = text.replace("^", "**")
    # 2 的 10 次方 -> (2**10)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*的\s*(-?\d+)\s*次方", r"(\1**\2)", text)
    # 100 的 15% -> (100*15/100)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*的\s*(\d+(?:\.\d+)?)\s*%", r"(\1*\2/100)", text)
    text = re.sub(r"\s+", "", text)
    return text


def safe_eval_expression(expression: str) -> Any:
    """用 AST 白名单安全地计算数学表达式，绝不使用 eval 直接执行字符串。"""
    source = normalize_expression(expression)
    if not source:
        raise ValueError("表达式是空的")
    if len(source) > 200:
        raise ValueError("表达式太长了（最多 200 个字符）")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError("表达式写法有误，只能包含数字、+ - * / % ** 和常用数学函数") from exc
    result = _eval_node(tree.body)
    if isinstance(result, complex):
        raise ValueError("结果不是实数")
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ValueError("结果不是有限数字")
    return result


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("只支持数字常量")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            result = left + right
        elif isinstance(op, ast.Sub):
            result = left - right
        elif isinstance(op, ast.Mult):
            result = left * right
        elif isinstance(op, ast.Div):
            if right == 0:
                raise ValueError("除数不能为 0")
            result = left / right
        elif isinstance(op, ast.FloorDiv):
            if right == 0:
                raise ValueError("除数不能为 0")
            result = left // right
        elif isinstance(op, ast.Mod):
            if right == 0:
                raise ValueError("除数不能为 0")
            result = left % right
        elif isinstance(op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("指数太大了（最多 1000）")
            if abs(left) > 1e6 and right > 10:
                raise ValueError("数字太大了")
            result = left ** right
        else:
            raise ValueError("不支持的运算符")
        if isinstance(result, complex):
            raise ValueError("结果不是实数")
        if abs(result) > 1e15:
            raise ValueError("结果太大了")
        return result
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("不支持的函数（可用：sqrt、sin、cos、log、log2、log10、abs、round、max、min 等）")
        if node.keywords:
            raise ValueError("函数不支持关键字参数")
        args = [_eval_node(arg) for arg in node.args]
        try:
            value = _ALLOWED_FUNCS[node.func.id](*args)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"函数 {node.func.id} 计算失败：{exc}") from exc
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise ValueError("结果不是有限数字")
        return value
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        raise ValueError(f"不认识的名称：{node.id}")
    raise ValueError("表达式里有不支持的写法")


def format_number(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{round(value, 10):.10g}"
    return str(value)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    func: Callable[..., str]

    def prompt_line(self) -> str:
        props = self.parameters.get("properties", {})
        params = ", ".join(f"{key}: {meta.get('type', 'string')}" for key, meta in props.items()) or "无参数"
        return f"- {self.name}({params})：{self.description}"

    def details(self) -> str:
        lines = [f"{self.name} — {self.description}"]
        props = self.parameters.get("properties", {})
        if not props:
            lines.append("    参数：无")
        for key, meta in props.items():
            extra = f"（可选值：{' / '.join(meta['enum'])}）" if isinstance(meta.get("enum"), list) else ""
            lines.append(f"    · {key} ({meta.get('type', 'string')})：{meta.get('description', '')}{extra}")
        return "\n".join(lines)


def _tool_parameters(properties: Dict[str, dict], required: Optional[List[str]] = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


class ToolBox:
    """智能体的「手脚」：所有工具都在这里注册，并共享同一个数据目录。"""

    def __init__(self, data_dir: Optional[Path] = None, bank_path: Optional[Path] = None, rng: Optional[random.Random] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.bank_path = Path(bank_path) if bank_path else self.data_dir / "question_bank.json"
        if not self.bank_path.is_file():
            fallback = DEFAULT_DATA_DIR / "question_bank.json"
            if fallback.is_file():
                self.bank_path = fallback
        self.rng = rng or random.Random()
        self.pending_quiz: Optional[dict] = None
        self.quiz_stats = {"asked": 0, "correct": 0, "partial": 0, "wrong": 0, "skipped": 0}
        self._asked_recent: List[int] = []
        self.tools: Dict[str, ToolSpec] = {}
        self._register_all()

    # --------------------------- 注册表 ---------------------------
    def _add(self, name: str, description: str, properties: Dict[str, dict], required: List[str], func: Callable[..., str]) -> None:
        self.tools[name] = ToolSpec(name, description, _tool_parameters(properties, required), func)

    def _register_all(self) -> None:
        self._add(
            "calculator",
            "安全地计算数学表达式（支持 + - * / % **、括号、sqrt/sin/cos/log 等函数，支持「×÷」「的 N 次方」「的百分之几」写法）。",
            {"expression": {"type": "string", "description": "要计算的数学表达式，如 (128+72)*3/5"}},
            ["expression"],
            self.tool_calculator,
        )
        self._add(
            "get_time",
            "获取当前的日期、星期和时间。",
            {},
            [],
            self.tool_get_time,
        )
        self._add(
            "todo",
            "管理学习待办清单：add 添加 / list 查看 / done 标记完成 / remove 删除。数据保存在本地 JSON 文件中。",
            {
                "action": {"type": "string", "enum": ["add", "list", "done", "remove"], "description": "要执行的操作"},
                "content": {"type": "string", "description": "待办内容（add 时必填）"},
                "index": {"type": "integer", "description": "待办序号，从 1 开始（done / remove 时必填）"},
            },
            ["action"],
            self.tool_todo,
        )
        self._add(
            "note",
            "管理学习笔记：save 保存 / list 列出 / read 阅读 / search 搜索。数据保存在本地 JSON 文件中。",
            {
                "action": {"type": "string", "enum": ["save", "list", "read", "search"], "description": "要执行的操作"},
                "title": {"type": "string", "description": "笔记标题（save / read 时使用）"},
                "content": {"type": "string", "description": "笔记正文（save 时必填）"},
                "query": {"type": "string", "description": "搜索关键词（search 时必填）"},
            },
            ["action"],
            self.tool_note,
        )
        self._add(
            "study_plan",
            "根据剩余天数和每天可用分钟数，生成按「新学 + 间隔复习 + 自测」编排的备考计划文本。",
            {
                "days": {"type": "integer", "description": "距离考试还有几个学习日（1-30）"},
                "minutes": {"type": "integer", "description": "每天可用的学习分钟数（15-480）"},
                "topics": {"type": "array", "items": {"type": "string"}, "description": "要复习的知识点列表；不填则使用默认通用清单"},
            },
            ["days", "minutes"],
            self.tool_study_plan,
        )
        self._add(
            "quiz",
            "从本地题库抽题进行主动回忆练习：next 出一题 / answer 批改用户答案 / skip 直接看答案 / stats 练习统计。",
            {
                "action": {"type": "string", "enum": ["next", "answer", "skip", "stats"], "description": "要执行的操作"},
                "topic": {"type": "string", "description": "出题范围（可选），如 信息熵 / TCP / 数据库"},
                "answer": {"type": "string", "description": "用户对当前题目的回答（answer 时必填）"},
            },
            ["action"],
            self.tool_quiz,
        )

    def call(self, name: str, args: Optional[dict] = None) -> str:
        """统一入口：任何工具报错都不会让智能体崩溃，而是变成一条观察结果。"""
        tool_name = (name or "").strip()
        spec = self.tools.get(tool_name)
        if spec is None:
            return f"未知工具「{tool_name}」。可用工具：{', '.join(self.tools)}"
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return "工具参数必须是 JSON 对象，例如 {\"expression\": \"1+1\"}。"
        allowed = set(spec.parameters.get("properties", {}).keys())
        kwargs = {k: v for k, v in args.items() if k in allowed}
        try:
            return str(spec.func(**kwargs))
        except TypeError as exc:
            return f"工具 {tool_name} 的参数不正确：{exc}。正确用法：{spec.details()}"
        except Exception as exc:  # noqa: BLE001 - 工具失败应转成观察结果
            return f"工具 {tool_name} 执行失败：{exc}"

    def describe_for_prompt(self) -> str:
        return "\n".join(spec.prompt_line() for spec in self.tools.values())

    # --------------------------- 计算器 ---------------------------
    def tool_calculator(self, expression: str) -> str:
        if not str(expression).strip():
            return "缺少要计算的表达式。"
        try:
            value = safe_eval_expression(str(expression))
        except ValueError as exc:
            return f"计算出错：{exc}"
        return f"结果：{format_number(value)}"

    # --------------------------- 时间 ---------------------------
    def tool_get_time(self) -> str:
        now = datetime.now()
        return f"现在是 {now:%Y年%m月%d日} {WEEKDAYS_CN[now.weekday()]} {now:%H:%M}"

    # --------------------------- 待办 ---------------------------
    def _todos_path(self) -> Path:
        return self.data_dir / "todos.json"

    def tool_todo(self, action: str = "list", content: str = "", index: Any = None) -> str:
        action = (str(action or "list")).strip().lower()
        todos: List[dict] = _load_json(self._todos_path(), [])
        if not isinstance(todos, list):
            todos = []
        if action == "add":
            text = str(content or "").strip()
            if not text:
                return "待办内容不能为空，请告诉我要做什么。"
            todos.append({"text": text, "done": False, "created": datetime.now().strftime("%Y-%m-%d %H:%M")})
            _save_json(self._todos_path(), todos)
            return f"已添加待办 #{len(todos)}：{text}"
        if action == "list":
            if not todos:
                return "待办清单是空的。可以说「添加待办：复习信息熵公式」来添加一项。"
            lines = ["你的待办清单："]
            for i, item in enumerate(todos, 1):
                mark = "✓" if item.get("done") else "○"
                lines.append(f"  {i}. [{mark}] {item.get('text', '')}")
            pending = sum(1 for item in todos if not item.get("done"))
            lines.append(f"共 {len(todos)} 项，未完成 {pending} 项。")
            return "\n".join(lines)
        if action in ("done", "complete"):
            idx = _to_int(index)
            if idx is None or not (1 <= idx <= len(todos)):
                return f"序号不对。当前共有 {len(todos)} 项待办，请说「完成第 N 个待办」。"
            todos[idx - 1]["done"] = True
            _save_json(self._todos_path(), todos)
            return f"已完成待办 #{idx}：{todos[idx - 1].get('text', '')} 🎉 又清掉一件！"
        if action == "remove":
            idx = _to_int(index)
            if idx is None or not (1 <= idx <= len(todos)):
                return f"序号不对。当前共有 {len(todos)} 项待办，请说「删除第 N 个待办」。"
            removed = todos.pop(idx - 1)
            _save_json(self._todos_path(), todos)
            return f"已删除待办 #{idx}：{removed.get('text', '')}"
        return "todo 的 action 只能是 add / list / done / remove。"

    # --------------------------- 笔记 ---------------------------
    def _notes_path(self) -> Path:
        return self.data_dir / "notes.json"

    def tool_note(self, action: str = "list", title: str = "", content: str = "", query: str = "") -> str:
        action = (str(action or "list")).strip().lower()
        notes: Dict[str, dict] = _load_json(self._notes_path(), {})
        if not isinstance(notes, dict):
            notes = {}
        if action == "save":
            title = str(title or "").strip().strip("《》「」\"'“”")
            body = str(content or "").strip()
            if not body:
                return "笔记内容不能为空。"
            if not title:
                title = f"随手笔记 {datetime.now():%m-%d %H:%M}"
            notes[title] = {"content": body, "updated": datetime.now().strftime("%Y-%m-%d %H:%M")}
            _save_json(self._notes_path(), notes)
            return f"已保存笔记《{title}》（{len(body)} 字，当前共 {len(notes)} 篇）。"
        if action == "list":
            if not notes:
                return "还没有任何笔记。可以说「记笔记，标题是「信息熵」，内容是……」。"
            ordered = sorted(notes.items(), key=lambda kv: kv[1].get("updated", ""), reverse=True)
            lines = [f"我的笔记（{len(notes)} 篇）："]
            for name, meta in ordered:
                preview = str(meta.get("content", "")).replace("\n", " ")[:28]
                tail = "…" if len(str(meta.get("content", ""))) > 28 else ""
                lines.append(f"  · 《{name}》 {meta.get('updated', '')}｜{preview}{tail}")
            return "\n".join(lines)
        if action == "read":
            name = str(title or "").strip().strip("《》「」\"'“”")
            if not name:
                return "请告诉我笔记标题，比如「查看笔记《信息熵》」。"
            if name not in notes:
                similar = [n for n in notes if name in n or n in name]
                if similar:
                    name = similar[0]
                else:
                    tip = "、".join(f"《{n}》" for n in list(notes)[:5]) or "（暂无笔记）"
                    return f"没有找到笔记《{name}》。现有笔记：{tip}"
            meta = notes[name]
            return f"《{name}》｜{meta.get('updated', '')}\n{meta.get('content', '')}"
        if action == "search":
            keyword = str(query or "").strip()
            if not keyword:
                return "请告诉我要搜索的关键词，比如「搜索笔记 熵」。"
            hits = []
            for name, meta in notes.items():
                body = str(meta.get("content", ""))
                in_title = keyword.lower() in name.lower()
                pos = body.lower().find(keyword.lower())
                if in_title or pos >= 0:
                    if pos >= 0:
                        start = max(0, pos - 16)
                        end = min(len(body), pos + len(keyword) + 16)
                        snippet = ("…" if start > 0 else "") + body[start:end].replace("\n", " ") + ("…" if end < len(body) else "")
                    else:
                        snippet = body.replace("\n", " ")[:32]
                    hits.append(f"  · 《{name}》：{snippet}")
            if not hits:
                return f"没有找到包含「{keyword}」的笔记。"
            return f"搜索「{keyword}」找到 {len(hits)} 篇：\n" + "\n".join(hits)
        return "note 的 action 只能是 save / list / read / search。"

    # --------------------------- 复习计划 ---------------------------
    def tool_study_plan(self, days: Any = None, minutes: Any = None, topics: Any = None) -> str:
        d = _to_int(days)
        m = _to_int(minutes)
        if d is None or m is None:
            return "生成计划需要两个数字：距离考试还有几天（days）和每天学习多少分钟（minutes）。"
        if not 1 <= d <= 30:
            return "天数需要在 1 到 30 之间（太久远的计划不如临近时再排）。"
        if m < 15:
            m = 15
        if m > 480:
            m = 480
        topic_list: List[str] = []
        if isinstance(topics, str):
            topic_list = [t.strip() for t in re.split(r"[,，、;；/]", topics) if t.strip()]
        elif isinstance(topics, (list, tuple)):
            topic_list = [str(t).strip() for t in topics if str(t).strip()]
        topic_list = topic_list[:8] or ["核心概念与定义", "重点公式与推导", "典型例题", "错题复盘"]
        return build_study_plan(d, m, topic_list)

    # --------------------------- 抽题测验 ---------------------------
    def _load_bank(self) -> List[dict]:
        data = _load_json(self.bank_path, [])
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict) and item.get("q") and item.get("a")]

    def _available_topics(self, bank: List[dict]) -> str:
        return "、".join(sorted({str(item.get("topic", "综合")) for item in bank}))

    def has_pending_quiz(self) -> bool:
        return self.pending_quiz is not None

    def tool_quiz(self, action: str = "next", topic: str = "", answer: str = "") -> str:
        action = (str(action or "next")).strip().lower()
        bank = self._load_bank()
        if action == "next":
            if not bank:
                return "题库是空的，请检查 data/question_bank.json。"
            pool = bank
            note = ""
            keyword = str(topic or "").strip()
            if keyword:
                pool = [
                    item
                    for item in bank
                    if keyword in str(item.get("topic", ""))
                    or str(item.get("topic", "")) in keyword
                    or keyword in str(item.get("q", ""))
                    or any(keyword in str(k) for k in item.get("keywords", []))
                ]
                if not pool:
                    pool = bank
                    note = f"（题库里暂时没有「{keyword}」相关的题，先随机来一道）\n"
            fresh = [item for item in pool if item.get("id") not in self._asked_recent] or pool
            item = self.rng.choice(fresh)
            item_id = item.get("id")
            if item_id is not None:
                self._asked_recent = (self._asked_recent + [item_id])[-3:]
            self.quiz_stats["asked"] += 1
            self.pending_quiz = {"item": item, "number": self.quiz_stats["asked"]}
            return (
                f"{note}【第 {self.quiz_stats['asked']} 题 · {item.get('topic', '综合')}】\n"
                f"{item['q']}\n"
                "请直接写出你的答案；不会可以回复「不会」看参考答案。"
            )
        if action == "answer":
            if not self.pending_quiz:
                return "现在没有等待批改的题目。可以先说「考考我」让我出一题。"
            user_answer = str(answer or "").strip()
            if not user_answer:
                return "请把答案写在 answer 参数里。"
            item = self.pending_quiz["item"]
            verdict, hit, missed = grade_answer(item, user_answer)
            self.pending_quiz = None
            self.quiz_stats[verdict] += 1
            return format_quiz_feedback(item, user_answer, verdict, hit, missed)
        if action == "skip":
            if not self.pending_quiz:
                return "现在没有题目需要跳过。"
            item = self.pending_quiz["item"]
            self.pending_quiz = None
            self.quiz_stats["skipped"] += 1
            lines = ["【参考答案】", str(item["a"])]
            if item.get("explain"):
                lines.append(f"【解析】{item['explain']}")
            lines.append("看懂了就合上答案，用自己的话再讲一遍，这样记得最牢。")
            return "\n".join(lines)
        if action == "stats":
            s = self.quiz_stats
            if s["asked"] == 0:
                return "还没有开始抽题练习。说「考考我」就可以开始。"
            return (
                f"练习统计：已出题 {s['asked']} 道｜正确 {s['correct']}｜基本正确 {s['partial']}｜"
                f"待加强 {s['wrong']}｜跳过 {s['skipped']}"
            )
        return "quiz 的 action 只能是 next / answer / skip / stats。"


def build_study_plan(days: int, minutes: int, topics: List[str]) -> str:
    """轻量版复习计划：新学按轮转推进，复习按 1 / 3 / 7 天间隔插入，最后一天模拟自测。"""
    reserved = days >= 3
    learning_days = days - 1 if reserved else days
    taught: Dict[int, str] = {}
    lines = [f"📅 {days} 天复习计划｜每天约 {minutes} 分钟", f"覆盖内容：{'、'.join(topics)}", ""]
    for d in range(1, learning_days + 1):
        topic = topics[(d - 1) % len(topics)]
        round_no = (d - 1) // len(topics) + 1
        if round_no == 1:
            new_label = topic
        elif round_no == 2:
            new_label = f"{topic} · 专项强化（重点题型）"
        elif round_no == 3:
            new_label = f"{topic} · 错题与易混点"
        else:
            new_label = f"{topic} · 综合应用（第 {round_no} 轮）"
        reviews: List[str] = []
        for gap, tag in ((7, "7 天前"), (3, "3 天前"), (1, "昨天")):
            source_day = d - gap
            if source_day in taught:
                reviews.append(f"{taught[source_day]}（{tag}学的，间隔 {gap} 天）")
        new_min = int(minutes * 0.55)
        rev_min = int(minutes * 0.30) if reviews else 0
        test_min = minutes - new_min - rev_min
        lines.append(f"第 {d} 天（新学 {new_min}′ · 复习 {rev_min}′ · 自测 {test_min}′）")
        lines.append(f"  · 新学：{new_label} —— 先合书用自己的话复述定义，再做题")
        lines.append(f"  · 复习：{'；'.join(reviews) if reviews else '—（今天没有到期复习）'}")
        lines.append(f"  · 自测：默写 3 个关键点，红笔标出没记住的地方（{test_min} 分钟）")
        lines.append("")
        taught[d] = topic
    if reserved:
        lines.append(f"第 {days} 天（全真模拟 · {minutes}′）")
        lines.append("  · 模拟测验：限时完成一套综合题，模拟考场节奏")
        lines.append("  · 错题回顾：只看错题和标记过的内容，不再开新知识")
        lines.append("  · 睡前清单：合上书，把整门课的框架讲给自己听")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 抽题批改
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    return re.sub(r"[\s，,。.、；;：:！!？?（）()《》「」\[\]【】\"'“”‘’\-—]", "", str(text)).lower()


def grade_answer(item: dict, user_answer: str) -> tuple:
    """返回 (verdict, 命中的关键词, 漏掉的关键词)。verdict ∈ correct / partial / wrong"""
    u = _normalize_text(user_answer)
    any_words = [str(k) for k in item.get("any", []) if str(k).strip()]
    if any(_normalize_text(k) and _normalize_text(k) in u for k in any_words):
        return "correct", [k for k in any_words if _normalize_text(k) in u], []
    keys = [str(k) for k in item.get("keywords", []) if str(k).strip()]
    hit = [k for k in keys if _normalize_text(k) in u]
    missed = [k for k in keys if k not in hit]
    if keys:
        need = max(1, math.ceil(len(keys) * 0.5))
        if len(hit) >= need:
            verdict = "correct"
        elif hit:
            verdict = "partial"
        else:
            verdict = "wrong"
        return verdict, hit, missed
    # 没有关键词时退化为字符重合度
    expected = _normalize_text(item.get("a", ""))
    chars = set(expected)
    overlap = len(chars & set(u)) / max(1, len(chars))
    if overlap >= 0.6:
        return "correct", [], []
    if overlap >= 0.3:
        return "partial", [], []
    return "wrong", [], []


def format_quiz_feedback(item: dict, user_answer: str, verdict: str, hit: List[str], missed: List[str]) -> str:
    lines = [f"你的答案：{user_answer}"]
    if verdict == "correct":
        extra = f"（命中关键词：{'、'.join(hit)}）" if hit else ""
        lines.append(f"判定：回答正确 ✅{extra}")
    elif verdict == "partial":
        lines.append(f"判定：基本正确，还可以更完整 ⚠️（已答到：{'、'.join(hit) if hit else '部分意思'}；可补充：{'、'.join(missed) if missed else '完整表述'}）")
    else:
        tip = f"（关键点：{'、'.join(missed)}）" if missed else ""
        lines.append(f"判定：这次没答到要点 ❌{tip}")
    lines.append(f"参考答案：{item.get('a', '')}")
    if item.get("explain"):
        lines.append(f"解析：{item['explain']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 大脑：本地规则引擎 & 大模型 ReAct
# ---------------------------------------------------------------------------


@dataclass
class Step:
    thought: str = ""
    action: Optional[str] = None
    action_input: dict = field(default_factory=dict)
    final: Optional[str] = None


INTRO_TEXT = (
    "我是「小科同学」，一个会调用工具的学习搭子智能体 🤖\n"
    "我最擅长这几件事：\n"
    "  1. 计算：帮我算一下 (128 + 72) × 3 ÷ 5\n"
    "  2. 时间：现在几点了\n"
    "  3. 待办：添加待办：复习信息熵公式 / 查看待办 / 完成第 1 个待办\n"
    "  4. 笔记：记笔记，标题是「信息熵」，内容是…… / 查看我的笔记 / 搜索笔记 熵\n"
    "  5. 计划：我要复习人工智能，5 天后考试，每天 90 分钟\n"
    "  6. 抽题：考考我信息熵（然后直接回复你的答案）\n"
    "每一步我都会把「思考 → 行动 → 观察」展示给你看，方便检查我有没有乱来。"
)

FALLBACK_TEXT = (
    "这句话我离线时还理解不了 😅 我能直接帮你做这些：\n"
    "  · 计算：帮我算一下 (128 + 72) × 3 ÷ 5\n"
    "  · 时间：现在几点了\n"
    "  · 待办：添加待办：复习信息熵公式 / 查看待办 / 完成第 1 个待办\n"
    "  · 笔记：记笔记，标题是「信息熵」，内容是…… / 查看我的笔记 / 搜索笔记 熵\n"
    "  · 计划：我要复习人工智能，5 天后考试，每天 90 分钟\n"
    "  · 抽题：考考我信息熵\n"
    "想要更自由的对话，可以在 .env 里配置 LLM_API_KEY（见 README），我就会换用大模型大脑。"
)

SKIP_WORDS = {"不会", "不知道", "跳过", "看答案", "提示", "放弃", "忘了", "不记得", "想不起来", "直接看答案"}


class LocalBrain:
    """离线规则大脑：用意图识别完成「理解 → 选工具」，保证没有 API Key 也能完整演示智能体。"""

    def __init__(self, toolbox: ToolBox) -> None:
        self.toolbox = toolbox

    # ---- 对外接口（与 LLMBrain 一致）----
    def next_step(self, user_input: str, scratchpad: List[str], history: List[dict]) -> Step:
        # 离线工具返回的观察结果本身就是给用户看的回答；第二轮直接把观察整理成最终回答。
        if scratchpad:
            latest = scratchpad[-1]
            match = re.search(r"Observation:\s*(.*)\Z", latest, re.DOTALL)
            observation = match.group(1).strip() if match else latest.strip()
            return Step(thought="", final=observation)
        text = (user_input or "").strip()
        step = self._match_intents(text)
        if step is not None:
            return step
        if self.toolbox.has_pending_quiz():
            if _normalize_text(text) in {_normalize_text(w) for w in SKIP_WORDS}:
                return Step(
                    thought="用户不会这道题，调用 quiz(skip) 直接给出参考答案和解析。",
                    action="quiz",
                    action_input={"action": "skip"},
                )
            return Step(
                thought="上一题还没作答，把这句话当作答案交给 quiz 工具批改。",
                action="quiz",
                action_input={"action": "answer", "answer": text},
            )
        return self._chat_or_fallback(text)

    # ---- 意图匹配总入口（按优先级）----
    def _match_intents(self, text: str) -> Optional[Step]:
        for matcher in (
            self._match_quiz_request,
            self._match_note,
            self._match_todo,
            self._match_plan,
            self._match_math,
            self._match_time,
        ):
            step = matcher(text)
            if step is not None:
                return step
        return None

    # ---- 数学计算 ----
    _MATH_CUES = ("计算", "算一下", "算算", "等于多少", "等于几", "得多少", "结果是多少", "帮我算", "怎么算", "是多少")

    def _match_math(self, text: str) -> Optional[Step]:
        if not re.search(r"\d", text):
            return None
        cue = any(k in text for k in self._MATH_CUES)
        candidates = re.findall(r"[0-9\.\s\+\-\*/\(\)\^×÷%]+", text)
        cleaned = []
        for cand in candidates:
            cand = cand.strip()
            if not cand or not re.search(r"\d", cand):
                continue
            if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", cand):
                continue  # 日期不算表达式
            if re.search(r"[0-9]\s*[\+\-\*/\(\)\^×÷%]", cand) or re.search(r"[\+\-\*/\(\)\^×÷%]\s*[0-9]", cand):
                cleaned.append(cand)
        if not cleaned:
            return None
        expression = max(cleaned, key=len)
        if not cue and len(expression) < 3:
            return None
        return Step(
            thought="识别到计算需求，调用 calculator 工具更可靠，也能避免心算出错。",
            action="calculator",
            action_input={"expression": expression},
        )

    # ---- 时间 ----
    def _match_time(self, text: str) -> Optional[Step]:
        keywords = ("几点", "现在时间", "当前时间", "今天几号", "今天日期", "今天星期", "周几", "星期几", "今天是几")
        if any(k in text for k in keywords):
            return Step(
                thought="用户在问日期或时间，直接调用 get_time 工具读取系统时间。",
                action="get_time",
                action_input={},
            )
        return None

    # ---- 待办 ----
    def _match_todo(self, text: str) -> Optional[Step]:
        if not any(k in text for k in ("待办", "任务", "提醒我", "todo", "清单")):
            return None
        t = text.strip()
        if any(k in t for k in ("完成", "做完", "搞定", "勾掉", "划掉", "标记")) and any(
            k in t for k in ("待办", "任务", "第")
        ):
            idx = _to_int(t)
            if idx is None:
                return Step(final="要完成第几项呢？可以说「完成第 2 个待办」。")
            return Step(
                thought="用户想完成某项待办，调用 todo(done) 并按序号更新本地清单。",
                action="todo",
                action_input={"action": "done", "index": idx},
            )
        if any(k in t for k in ("删除", "删掉", "移除", "去掉")) and any(k in t for k in ("待办", "任务", "第")):
            idx = _to_int(t)
            if idx is None:
                return Step(final="要删除第几项呢？可以说「删除第 2 个待办」。")
            return Step(
                thought="用户想删除某项待办，调用 todo(remove)。",
                action="todo",
                action_input={"action": "remove", "index": idx},
            )
        wants_add = (
            any(k in t for k in ("添加", "新增", "新建", "创建", "记下", "记个", "加个", "加一个"))
            and any(k in t for k in ("待办", "任务", "提醒"))
        ) or t.startswith(("提醒我", "记得", "别忘了"))
        if wants_add:
            if "：" in t or ":" in t:
                content = re.split(r"[：:]", t, maxsplit=1)[1].strip(" ，,")
            else:
                content = re.sub(
                    r"^(帮我|请|麻烦)?\s*(添加|新增|新建|创建|记下|记个|加个|加一个|加|记一下)?\s*(一个|一条|一项|个|条|项)?\s*(待办|任务|提醒)?[，,\s]*",
                    "",
                    t,
                )
                content = re.sub(r"^(提醒我|记得|别忘了)[，,：:\s]*", "", content).strip(" ，,")
            if not content:
                return Step(final="要添加什么待办呢？可以这样说：添加待办：复习信息熵公式。")
            return Step(
                thought="用户想新增待办，调用 todo(add) 写入本地清单，方便之后查看和打勾。",
                action="todo",
                action_input={"action": "add", "content": content},
            )
        if any(k in t for k in ("查看", "看看", "列出", "列出来", "有什么", "还有", "列表", "显示", "哪些", "剩", "全部")):
            return Step(
                thought="用户想查看待办清单，调用 todo(list)。",
                action="todo",
                action_input={"action": "list"},
            )
        stripped = re.sub(r"[？?！!。\s]", "", t).lower()
        if stripped in ("待办", "我的待办", "待办清单", "任务", "任务清单", "todolist", "todo", "todo列表", "待办列表", "清单"):
            return Step(
                thought="用户想查看待办清单，调用 todo(list)。",
                action="todo",
                action_input={"action": "list"},
            )
        return None

    # ---- 笔记 ----
    def _match_note(self, text: str) -> Optional[Step]:
        if "笔记" not in text:
            return None
        t = text.strip()
        save_cues = ("记笔记", "记个笔记", "记下", "记录", "保存", "写个笔记", "写笔记", "存笔记", "记一下", "记一条")
        if any(k in t for k in save_cues):
            title = ""
            content = ""
            title_match = re.search(
                r"标题(?:是|为|叫)?\s*[：:]?\s*[「《\"“']?([^，,。；;」》\"”'\n]+)", t
            )
            if title_match:
                title = title_match.group(1).strip()
            content_match = re.search(r"内容(?:是|为)?\s*[：:]?\s*(.+)$", t)
            if content_match:
                content = content_match.group(1).strip()
            if not content:
                body = t.replace(title_match.group(0), "") if title_match else t
                colon = re.search(r"[：:]\s*(.+)$", body)
                if colon:
                    content = colon.group(1).strip(" ，,")
                else:
                    content = re.sub(
                        r"^(帮我|请|麻烦)?\s*(记个?笔记|记录一下|记录下来|记录|记下|保存笔记|写个?笔记|记一下|记一条)[，,：:\s]*",
                        "",
                        body,
                    ).strip()
            if not title:
                book = re.search(r"[「《\"“]([^」》\"”]+)[」》\"”]", t)
                if book:
                    title = book.group(1).strip()
            if not content.strip():
                return Step(final="想记点什么呢？可以这样说：记笔记，标题是「信息熵」，内容是……")
            return Step(
                thought="用户要保存一条笔记，调用 note(save) 把标题和正文存进本地笔记库。",
                action="note",
                action_input={"action": "save", "title": title, "content": content},
            )
        search_match = re.search(r"(?:搜索|查找|搜一下|搜|找一下|找)(?:一下)?(?:我的)?笔记\s*[：:，,\s]*\s*(.+)$", t)
        if search_match:
            query = search_match.group(1).strip(" 《》「」\"'“”")
            if query:
                return Step(
                    thought="用户在搜索笔记，调用 note(search) 按关键词查找标题和正文。",
                    action="note",
                    action_input={"action": "search", "query": query},
                )
        read_match = re.search(
            r"(?:查看|打开|读一下|读|看看|显示)(?:一下)?(?:我的)?笔记\s*[：:，,\s]*\s*《?([^》]+)》?\s*$", t
        )
        if read_match:
            candidate = read_match.group(1).strip()
            candidate = re.sub(r"^(的|一下|里|内容)", "", candidate).strip()
            if candidate and not any(k in candidate for k in ("有哪些", "什么", "列表", "全部", "所有", "清单")):
                return Step(
                    thought="用户想阅读某篇笔记，调用 note(read)。",
                    action="note",
                    action_input={"action": "read", "title": candidate},
                )
        if any(k in t for k in ("查看", "打开", "列表", "列出", "有哪些", "什么", "所有", "全部", "我的", "看看", "显示", "清单")) or re.fullmatch(
            r"[笔记？?！!。\s]+", t
        ):
            return Step(
                thought="用户想查看所有笔记，调用 note(list)。",
                action="note",
                action_input={"action": "list"},
            )
        return Step(
            final="关于笔记，我支持这些说法：\n  · 记笔记，标题是「信息熵」，内容是……\n  · 查看我的笔记 / 查看笔记《信息熵》\n  · 搜索笔记 熵"
        )

    # ---- 复习计划 ----
    def _match_plan(self, text: str) -> Optional[Step]:
        t = text.strip()
        has_plan_word = any(k in t for k in ("计划", "规划", "安排")) and any(
            k in t for k in ("复习", "学习", "备考", "考试", "天", "周", "小时", "分钟", "科目", "内容")
        )
        wants_schedule = (
            any(k in t for k in ("复习", "备考", "学习"))
            and any(k in t for k in ("考试", "天后", "周后", "考完"))
            and any(k in t for k in ("每天", "分钟", "小时"))
        )
        if not (has_plan_word or wants_schedule):
            return None
        days = None
        day_match = re.search(r"(\d+)\s*天", t)
        if day_match:
            days = int(day_match.group(1))
        week_match = re.search(r"(\d+)\s*(?:个)?周", t)
        if days is None and week_match:
            days = int(week_match.group(1)) * 7
        minutes = None
        min_match = re.search(r"(\d+)\s*分钟", t)
        if min_match:
            minutes = int(min_match.group(1))
        hour_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:个)?(?:小时|钟头)", t)
        if minutes is None and hour_match:
            minutes = int(round(float(hour_match.group(1)) * 60))
        if days is None or minutes is None:
            return Step(
                final="我可以帮你排计划，但还缺两个信息：距离考试还有几天、每天能学多少分钟。\n"
                "试试这样说：我要复习人工智能，5 天后考试，每天 90 分钟。"
            )
        topics: List[str] = []
        for match in re.finditer(
            r"(?:复习|学习|备考|准备|科目是|科目|内容有|内容为|内容)\s*[：:]?\s*([^，,。；;：:\d]+)", t
        ):
            candidate = match.group(1).strip(" 的了吧呀呢")
            candidate = re.sub(r"^(计划|一下|内容|科目)[：:，,\s]*", "", candidate)
            if not candidate or "天" in candidate or "小时" in candidate or "分钟" in candidate:
                continue
            for part in re.split(r"[、和及/]", candidate):
                part = part.strip()
                if 1 < len(part) <= 12 and part not in topics:
                    topics.append(part)
        return Step(
            thought="用户在要复习计划，调用 study_plan 工具，把天数、每天时长和知识点交给确定性的排程算法。",
            action="study_plan",
            action_input={"days": days, "minutes": minutes, "topics": topics},
        )

    # ---- 抽题请求 ----
    _QUIZ_TRIGGERS = ("考考我", "考考", "考我", "出题", "出一道题", "来道题", "来一道题", "来一道", "测验一下", "测验", "测一测", "测试一下我", "抽背", "刷题", "练习一下", "考个题")

    def _match_quiz_request(self, text: str) -> Optional[Step]:
        if not any(k in text for k in self._QUIZ_TRIGGERS):
            return None
        topic = text
        for trigger in sorted(self._QUIZ_TRIGGERS, key=len, reverse=True):
            topic = topic.replace(trigger, " ")
        topic = re.sub(r"(请|帮我|给我|再|可以|能不能|能|关于|有关|一下|一道|道|题|吧|呗|呀|啊|的|个|我|出|来)", " ", topic)
        tokens = [tok for tok in topic.split() if tok]
        topic_text = tokens[0] if tokens and len(tokens[0]) <= 12 else ""
        return Step(
            thought="用户想练一道题，调用 quiz(next) 从本地题库抽题，之后再把用户的回答交给 quiz(answer) 批改。",
            action="quiz",
            action_input={"action": "next", "topic": topic_text},
        )

    # ---- 闲聊与兜底 ----
    def _chat_or_fallback(self, text: str) -> Step:
        t = text.lower().strip()
        if any(k in t for k in ("你能做什么", "能做什么", "会做什么", "会什么", "功能", "怎么用", "怎么玩", "帮助", "help", "你是谁", "你叫什么", "介绍一下你", "介绍下你", "自我介绍")):
            return Step(thought="用户在问我是谁、能做什么，直接用一段清晰的自我介绍回答。", final=INTRO_TEXT)
        if any(k in t for k in ("你好", "您好", "嗨", "哈喽", "hello", "hi", "在吗", "早上好", "下午好", "晚上好")):
            return Step(
                thought="用户在打招呼，友好回应并给出一个上手示例。",
                final="你好呀，我是小科同学 👋 你可以让我「考考我信息熵」，或者「帮我算一下 (128+72)×3÷5」试试看。",
            )
        if any(k in t for k in ("谢谢", "感谢", "辛苦", "厉害", "真棒", "牛", "赞")):
            return Step(thought="用户在表达感谢或夸奖，简短回应。", final="不客气～ 复习加油！需要排计划或抽背的时候随时喊我。")
        if any(k in t for k in ("再见", "拜拜", "晚安", "明天见", "先到这里", "结束")):
            return Step(thought="用户在道别，友好收尾。", final="好嘞，今天辛苦了。记得把待办清一清，明天见！👋")
        return Step(thought="这句话没有命中任何离线规则，诚实地说明能力边界并给出示例。", final=FALLBACK_TEXT)


REACT_SYSTEM_PROMPT = """你是「小科同学」，一个面向大学生的 AI 学习搭子智能体。你可以通过调用工具来真正地完成事情，而不是假装完成。

## 可用工具
{tools}

## 输出格式（必须严格遵守）
每次只输出一步，且只能是下面两种形式之一。

形式一（需要调用工具）：
Thought: <一句话说明你为什么要这么做>
Action: <工具名，必须是可用工具之一>
Action Input: <严格合法的 JSON 对象，键名必须是该工具的参数名>

形式二（可以直接回答用户）：
Thought: <一句话说明>
Final Answer: <给用户的最终回答>

## 规则
1. 每次只调用一个工具；系统会把工具结果作为 Observation 发给你，再决定下一步。
2. Action Input 必须是严格合法的 JSON（双引号、无注释、无 markdown 代码块）。
3. 工具返回的是事实，绝对不要编造工具没有返回的数据。
4. 涉及数字计算优先用 calculator；用户要你出题/答题时用 quiz（quiz 出题后，用户的下一条消息就是答案，应调用 quiz，action 为 answer，把原话放进 answer）；排复习计划用 study_plan。
5. 回答使用简体中文，友好、简洁，Final Answer 尽量控制在 200 字以内。
6. 如果用户只是闲聊或问题超出工具范围，直接用 Final Answer 回答即可。"""


def parse_react_output(text: str) -> Step:
    """把大模型的 ReAct 文本解析成 Step；解析失败时抛出 StepParseError。

    兼容常见变体：markdown 代码块、中文冒号、中文标签（思考 / 行动 / 最终回答）、
    以及模型多写出来的 Observation 行。
    """
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if not cleaned:
        raise StepParseError("输出为空")
    thought_label = r"(?:Thought|思考)"
    action_label = r"(?:Action|行动|工具)"
    input_label = r"(?:Action\s*Input|行动输入|行动参数|工具参数|参数)"
    final_label = r"(?:Final\s*Answer|最终答案|最终回答)"
    thought = ""
    thought_match = re.search(
        rf"{thought_label}\s*[:：]\s*(.*?)(?=\n\s*(?:{action_label}|{final_label})\s*[:：]|\Z)",
        cleaned,
        re.DOTALL,
    )
    if thought_match:
        thought = thought_match.group(1).strip()
    final_match = re.search(rf"{final_label}\s*[:：]\s*(.*)\Z", cleaned, re.DOTALL)
    if final_match:
        final_text = final_match.group(1).strip()
        if not final_text:
            raise StepParseError("Final Answer 是空的")
        return Step(thought=thought, final=final_text)
    action_match = re.search(rf"{action_label}\s*[:：]\s*([A-Za-z_][\w-]*)", cleaned)
    if not action_match:
        raise StepParseError("没有找到 Action 或 Final Answer")
    action = action_match.group(1).strip()
    rest = cleaned[action_match.end():]
    input_match = re.search(rf"{input_label}\s*[:：]\s*(.*)\Z", rest, re.DOTALL)
    if input_match:
        raw = input_match.group(1).strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
        raw = re.split(r"\n\s*Observation\s*[:：]", raw)[0].strip()
        action_input = _parse_json_object(raw)
    else:
        action_input = {}
    return Step(thought=thought, action=action, action_input=action_input)


def _parse_json_object(raw: str) -> dict:
    raw = (raw or "").strip()
    if not raw:
        return {}
    attempts = [raw]
    if "{" in raw and "}" in raw:
        attempts.append(raw[raw.find("{") : raw.rfind("}") + 1])
    for candidate in attempts:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
            raise StepParseError("Action Input 必须是 JSON 对象")
        except json.JSONDecodeError:
            continue
    try:
        data = ast.literal_eval(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    raise StepParseError(f"Action Input 不是合法的 JSON 对象：{raw[:80]}")


class LLMBrain:
    """大模型大脑：把工具说明写进系统提示词，按 ReAct 协议驱动「思考—行动—观察」循环。"""

    def __init__(self, client: LLMClient, toolbox: ToolBox) -> None:
        self.client = client
        self.toolbox = toolbox

    def build_messages(self, user_input: str, scratchpad: List[str], history: List[dict]) -> List[dict]:
        system = REACT_SYSTEM_PROMPT.format(tools=self.toolbox.describe_for_prompt())
        messages: List[dict] = [{"role": "system", "content": system}]
        for item in history:
            role = item.get("role")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": str(item.get("content", ""))})
        turn = f"用户问题：{user_input}\n"
        if scratchpad:
            turn += "\n" + "\n".join(scratchpad) + "\n\n请继续：输出下一步的 Thought + Action（或 Final Answer）。"
        else:
            turn += "\n请开始：先输出 Thought，再输出 Action + Action Input，或者直接输出 Final Answer。"
        messages.append({"role": "user", "content": turn})
        return messages

    def next_step(self, user_input: str, scratchpad: List[str], history: List[dict]) -> Step:
        messages = self.build_messages(user_input, scratchpad, history)
        reply = self.client.chat(messages)
        return parse_react_output(reply)


# ---------------------------------------------------------------------------
# 记忆
# ---------------------------------------------------------------------------


class Memory:
    """对话记忆：只保留最近若干轮，落盘为 JSON，支持导出为 Markdown。"""

    def __init__(self, path: Optional[Path] = None, max_turns: int = 12) -> None:
        self.path = Path(path) if path else None
        self.max_turns = max_turns
        self.items: List[dict] = []
        if self.path and self.path.is_file():
            data = _load_json(self.path, [])
            if isinstance(data, list):
                self.items = [x for x in data if isinstance(x, dict) and x.get("role") and "content" in x][-max_turns * 2 :]

    def add(self, role: str, content: str) -> None:
        self.items.append({"role": role, "content": content, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        self.items = self.items[-self.max_turns * 2 :]
        self._save()

    def recent(self, count: int = 6) -> List[dict]:
        return self.items[-count:] if count > 0 else []

    def clear(self) -> None:
        self.items = []
        self._save()

    def _save(self) -> None:
        if self.path:
            _save_json(self.path, self.items)

    def export_markdown(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"chat-{datetime.now():%Y%m%d-%H%M%S}.md"
        lines = ["# 小科同学 · 对话记录", "", f"导出时间：{datetime.now():%Y-%m-%d %H:%M:%S}", ""]
        for item in self.items:
            who = "你" if item.get("role") == "user" else "小科同学"
            lines.append(f"### {who}（{item.get('time', '')}）")
            lines.append("")
            lines.append(str(item.get("content", "")))
            lines.append("")
        target.write_text("\n".join(lines), encoding="utf-8")
        return target


# ---------------------------------------------------------------------------
# 智能体主循环
# ---------------------------------------------------------------------------


class StudyAgent:
    """ReAct 循环：思考 → 行动 → 观察 → …… → 回答。"""

    def __init__(
        self,
        brain: Any,
        toolbox: ToolBox,
        memory: Memory,
        max_steps: int = 6,
        on_event: Optional[Callable[[str, dict], None]] = None,
    ) -> None:
        self.brain = brain
        self.toolbox = toolbox
        self.memory = memory
        self.max_steps = max(1, int(max_steps))
        self.on_event = on_event

    def _emit(self, kind: str, **payload: Any) -> None:
        if self.on_event:
            self.on_event(kind, payload)

    def ask(self, user_input: str) -> str:
        question = (user_input or "").strip()
        if not question:
            return ""
        prior = self.memory.recent(6)
        self.memory.add("user", question)
        self._emit("question", text=question)
        scratchpad: List[str] = []
        final: Optional[str] = None
        parse_failures = 0
        for _ in range(self.max_steps):
            try:
                step = self.brain.next_step(question, list(scratchpad), prior)
            except StepParseError as exc:
                parse_failures += 1
                self._emit("format_error", error=str(exc))
                if parse_failures > 2:
                    final = "抱歉，我的输出格式连续出错，暂时没能完成这一步。可以换个说法再试一次。"
                    break
                scratchpad.append(
                    f"Observation: 上一步格式有误（{exc}）。请严格按“Thought + Action + Action Input(合法 JSON)”或“Thought + Final Answer”的格式重新输出。"
                )
                continue
            except LLMError as exc:
                self._emit("error", error=str(exc))
                final = (
                    f"调用大模型时出了点问题：{exc}\n"
                    "可以检查 .env 里的 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，或者用 --offline 先用离线大脑。"
                )
                break
            if step.thought:
                self._emit("thought", text=step.thought)
            if step.final is not None:
                final = step.final
                break
            if not step.action:
                parse_failures += 1
                self._emit("format_error", error="既没有 Action 也没有 Final Answer")
                if parse_failures > 2:
                    final = "抱歉，我的输出格式连续出错，暂时没能完成这一步。可以换个说法再试一次。"
                    break
                scratchpad.append("Observation: 上一步输出格式不正确，请重新按要求输出。")
                continue
            self._emit("action", tool=step.action, args=step.action_input)
            observation = self.toolbox.call(step.action, step.action_input)
            self._emit("observation", text=observation)
            scratchpad.append(
                f"Thought: {step.thought}\nAction: {step.action}\n"
                f"Action Input: {json.dumps(step.action_input, ensure_ascii=False)}\nObservation: {observation}"
            )
        if final is None:
            final = "这个问题我想了好几步还没理顺，可以换个说法，或者把它拆小一点再问我。"
        self.memory.add("assistant", final)
        self._emit("final", text=final)
        return final

    def status(self) -> dict:
        return {
            "steps": len(self.memory.items),
            "tools": ", ".join(self.toolbox.tools),
            "pending_quiz": self.toolbox.has_pending_quiz(),
            "quiz_stats": dict(self.toolbox.quiz_stats),
        }


# ---------------------------------------------------------------------------
# 终端界面
# ---------------------------------------------------------------------------


class TracePrinter:
    """把智能体的事件流打印成「思考 / 行动 / 观察 / 回答」四段式追踪。"""

    def __init__(self, colors: Colors, show_thought: bool = True, stream: Any = None, echo_question: bool = True) -> None:
        self.c = colors
        self.show_thought = show_thought
        self.stream = stream or sys.stdout
        self.echo_question = echo_question
        self._first_answer = True

    def _block(self, label: str, text: str, colored_label: str, colorize: Optional[Callable[[str], str]] = None) -> None:
        lines = str(text).splitlines() or [""]
        prefix = f"  {colored_label} │ "
        cont = " " * (2 + display_width(label) + 3)
        paint = colorize or (lambda s: s)
        self.stream.write(prefix + paint(lines[0]) + "\n")
        for line in lines[1:]:
            self.stream.write(cont + paint(line) + "\n")

    def __call__(self, kind: str, payload: dict) -> None:
        c = self.c
        if kind == "question":
            if not self._first_answer:
                self.stream.write("\n")
            self._first_answer = False
            # 交互模式下问题已由 input() 的终端回显显示，不再重复打印
            if self.echo_question:
                self.stream.write(f"{c.bold('你   >')} {payload.get('text', '')}\n")
        elif kind == "thought":
            if self.show_thought:
                self._block("思考", payload.get("text", ""), c.cyan("思考"), c.dim)
        elif kind == "action":
            args_text = json.dumps(payload.get("args", {}), ensure_ascii=False)
            self._block("行动", f"{payload.get('tool')}({args_text})", c.yellow("行动"), c.yellow)
        elif kind == "observation":
            self._block("观察", payload.get("text", ""), c.dim("观察"), c.dim)
        elif kind == "format_error":
            self._block("纠错", f"输出格式有问题，已要求重新输出：{payload.get('error', '')}", c.red("纠错"), c.red)
        elif kind == "error":
            self._block("错误", payload.get("error", ""), c.red("错误"), c.red)
        elif kind == "final":
            self.stream.write(f"\n{c.green('小科')} {c.green('│')} ")
            lines = str(payload.get("text", "")).splitlines() or [""]
            self.stream.write(lines[0] + "\n")
            cont = " " * (display_width("小科") + 3)
            for line in lines[1:]:
                self.stream.write(cont + line + "\n")
            self.stream.flush()


def print_banner(mode_label: str, colors: Colors, stream: Any = None, hint: bool = True) -> None:
    out = stream or sys.stdout
    title = f"小科同学 · 学习搭子智能体  v{VERSION}"
    subtitle = f"运行模式：{mode_label}"
    width = max(display_width(title), display_width(subtitle)) + 2
    c = colors
    out.write("\n" + c.cyan("┌" + "─" * (width + 2) + "┐") + "\n")
    out.write(c.cyan("│") + " " + pad_display(title, width) + " " + c.cyan("│") + "\n")
    out.write(c.cyan("│") + " " + c.dim(pad_display(subtitle, width)) + " " + c.cyan("│") + "\n")
    out.write(c.cyan("└" + "─" * (width + 2) + "┘") + "\n")
    if hint:
        out.write(c.dim("  输入 /help 查看命令，直接说话即可开始；/quit 退出。") + "\n\n")


HELP_TEXT = """可用命令：
  /help      显示这份帮助
  /tools     查看已注册的工具和参数
  /mode      查看当前运行的是哪种大脑（大模型 / 离线规则）
  /history   查看最近的对话记忆
  /export    把对话记录导出为 Markdown
  /clear     清空对话记忆（不影响待办和笔记）
  /quit      退出

可以这样跟我说：
  · 帮我算一下 (128 + 72) × 3 ÷ 5
  · 现在几点了
  · 添加待办：复习信息熵公式
  · 查看待办
  · 完成第 1 个待办
  · 记笔记，标题是「信息熵」，内容是……
  · 查看我的笔记 / 搜索笔记 不确定性
  · 我要复习人工智能，5 天后考试，每天 90 分钟
  · 考考我信息熵"""


def handle_slash_command(line: str, agent: StudyAgent, toolbox: ToolBox, memory: Memory, mode_label: str, colors: Colors) -> bool:
    """处理斜杠命令；返回 True 表示要退出。"""
    c = colors
    cmd = line.strip().lower()
    if cmd in ("/quit", "/exit", "/q"):
        print(c.dim("再见，复习加油！👋"))
        return True
    if cmd == "/help":
        print(HELP_TEXT)
    elif cmd == "/tools":
        print(f"已注册 {len(toolbox.tools)} 个工具：\n")
        for spec in toolbox.tools.values():
            print("  " + spec.details().replace("\n", "\n  "))
            print()
    elif cmd == "/mode":
        cfg = LLMConfig.from_env()
        print(f"当前模式：{mode_label}")
        print(f"模型配置：model={cfg.model}  base_url={cfg.base_url}  api_key={cfg.masked_key()}")
    elif cmd == "/history":
        items = memory.items
        if not items:
            print(c.dim("（还没有对话记录）"))
        for item in items[-12:]:
            who = "你" if item.get("role") == "user" else "小科"
            text = str(item.get("content", "")).replace("\n", " ")
            print(f"  {who}：{text[:80]}{'…' if len(text) > 80 else ''}")
    elif cmd == "/export":
        target = memory.export_markdown(toolbox.data_dir / "exports")
        print(f"已导出到：{target}")
    elif cmd == "/clear":
        memory.clear()
        print("已清空对话记忆（待办和笔记不受影响）。")
    else:
        print(f"不认识的命令：{line}。输入 /help 查看可用命令。")
    return False


def make_runtime(args: argparse.Namespace, data_dir: Path, rng: Optional[random.Random] = None, transport: Optional[Callable[[LLMConfig, dict], dict]] = None) -> tuple:
    """根据参数和环境变量组装 (toolbox, brain, mode_label)。"""
    toolbox = ToolBox(data_dir=data_dir, rng=rng)
    cfg = LLMConfig.from_env()
    use_llm = bool(cfg.api_key) and not getattr(args, "offline", False)
    if use_llm:
        client = LLMClient(cfg, transport=transport)
        return toolbox, LLMBrain(client, toolbox), f"大模型（{cfg.model} @ {cfg.base_url}）"
    return toolbox, LocalBrain(toolbox), "本地大脑（离线规则引擎）"


DEMO_SCRIPT = [
    "你好，介绍一下你能做什么",
    "帮我算一下 (128 + 72) × 3 ÷ 5 等于多少",
    "现在几点了？",
    "帮我添加待办：复习信息熵公式",
    "添加待办：整理错题本",
    "查看待办",
    "完成第 1 个待办",
    "记笔记，标题是「信息熵」，内容是 H(X) = -Σ p(x) log₂ p(x)，用来衡量随机变量的不确定性。",
    "查看我的笔记",
    "搜索笔记 不确定性",
    "我要复习人工智能，5 天后考试，每天 90 分钟",
    "考考我信息熵",
    "谢谢，今天先到这里",
]


def run_demo(args: argparse.Namespace, colors: Colors, transport: Optional[Callable[[LLMConfig, dict], dict]] = None) -> List[str]:
    """自动演示：使用临时数据目录，绝不会污染用户真实的待办 / 笔记 / 记忆。"""
    with tempfile.TemporaryDirectory(prefix="xiaoke-demo-") as tmp:
        data_dir = Path(tmp)
        toolbox, brain, mode_label = make_runtime(args, data_dir, rng=random.Random(20261230), transport=transport)
        memory = Memory(data_dir / "memory.json", max_turns=30)
        printer = TracePrinter(colors, show_thought=not args.quiet_thought)
        agent = StudyAgent(brain, toolbox, memory, max_steps=args.max_steps, on_event=printer)
        print_banner("演示模式 · " + mode_label, colors, hint=False)
        outputs: List[str] = []
        for item in DEMO_SCRIPT:
            outputs.append(agent.ask(item))
            if toolbox.has_pending_quiz():
                answer_text = str(toolbox.pending_quiz["item"].get("a", ""))
                outputs.append(agent.ask(answer_text))
        if toolbox.quiz_stats["asked"] > 0:
            print("\n" + colors.dim("———— 演示结束｜" + toolbox.tool_quiz("stats") + " ————"))
        return outputs


def run_check(colors: Colors, args: argparse.Namespace) -> None:
    cfg = LLMConfig.from_env()
    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    toolbox = ToolBox(data_dir=data_dir)
    bank = toolbox._load_bank()
    topics = sorted({str(item.get("topic", "")) for item in bank})
    mode = "大模型（" + cfg.model + "）" if (cfg.api_key and not args.offline) else "本地大脑（离线规则引擎）"
    rows = [
        ("版本", f"小科同学 v{VERSION}"),
        ("Python", sys.version.split()[0]),
        ("数据目录", str(data_dir)),
        ("工具", f"{len(toolbox.tools)} 个：{', '.join(toolbox.tools)}"),
        ("题库", f"{toolbox.bank_path}（{len(bank)} 题｜{len(topics)} 个主题）" if bank else f"{toolbox.bank_path}（缺失）"),
        ("LLM_API_KEY", cfg.masked_key()),
        ("LLM_BASE_URL", cfg.base_url),
        ("LLM_MODEL", cfg.model),
        ("当前模式", mode),
    ]
    print(colors.bold("环境检查"))
    for key, value in rows:
        print(f"  {pad_display(key, 14)}: {value}")
    print()
    if cfg.api_key:
        print(colors.dim("提示：加 --offline 可强制使用离线规则大脑。"))
    else:
        print("尚未配置大模型：当前会自动使用离线规则大脑运行。")
        print("想接入 DeepSeek / 通义千问 / Kimi / OpenAI 等，复制 .env.example 为 .env 并填写 LLM_API_KEY 即可。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xiaoke_agent.py",
        description="小科同学 · 学习搭子智能体：ReAct 工具调用 + 离线本地大脑，纯 Python 标准库实现。",
    )
    parser.add_argument("--ask", "-a", metavar="问题", help="只问一个问题然后退出（单轮模式）")
    parser.add_argument("--demo", action="store_true", help="运行内置自动演示（使用临时数据目录）")
    parser.add_argument("--offline", action="store_true", help="强制使用本地规则大脑，不调用大模型")
    parser.add_argument("--check", action="store_true", help="检查配置与运行环境后退出")
    parser.add_argument("--no-color", action="store_true", help="关闭彩色输出")
    parser.add_argument("--quiet-thought", action="store_true", help="隐藏「思考」过程，只显示行动和回答")
    parser.add_argument("--max-steps", type=int, default=6, help="单轮最多允许的工具调用步数（默认 6）")
    parser.add_argument("--data-dir", default=None, help="数据目录（待办 / 笔记 / 记忆），默认是脚本旁的 data/")
    parser.add_argument("--version", action="version", version=f"小科同学 v{VERSION}")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(APP_DIR / ".env")
    if sys.platform == "win32" and sys.stdout.isatty():
        os.system("")  # 让 Windows 终端支持 ANSI 颜色
    colors = Colors(enabled=bool(sys.stdout.isatty()) and not args.no_color and os.environ.get("NO_COLOR") is None)
    if args.check:
        run_check(colors, args)
        return 0
    if args.demo:
        run_demo(args, colors)
        return 0
    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    toolbox, brain, mode_label = make_runtime(args, data_dir)
    memory = Memory(data_dir / "memory.json", max_turns=12)
    printer = TracePrinter(colors, show_thought=not args.quiet_thought, echo_question=False)
    agent = StudyAgent(brain, toolbox, memory, max_steps=max(1, args.max_steps), on_event=printer)
    if args.ask:
        agent.ask(args.ask)
        return 0
    print_banner(mode_label, colors)
    while True:
        try:
            line = input(colors.bold("你   > "))
        except (EOFError, KeyboardInterrupt):
            print("\n" + colors.dim("拜拜，复习加油！👋"))
            break
        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            if handle_slash_command(text, agent, toolbox, memory, mode_label, colors):
                break
            continue
        agent.ask(text)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
