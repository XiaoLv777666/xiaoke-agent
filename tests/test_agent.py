#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""小科同学智能体的单元测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import xiaoke_agent as xk  # noqa: E402


class TempDataMixin:
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="xiaoke-test-")
        self.tmp_dir = Path(self._tmp.name)
        self.toolbox = xk.ToolBox(data_dir=self.tmp_dir, rng=random.Random(20261230))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_local_agent(self, max_steps: int = 4, events: list | None = None):
        memory = xk.Memory(self.tmp_dir / "memory.json")

        def on_event(kind, payload):
            if events is not None:
                events.append((kind, payload))

        agent = xk.StudyAgent(xk.LocalBrain(self.toolbox), self.toolbox, memory, max_steps=max_steps, on_event=on_event)
        return agent, memory


class CalculatorTests(TempDataMixin, unittest.TestCase):
    def test_basic_arithmetic_and_precedence(self):
        self.assertEqual(xk.safe_eval_expression("(128 + 72) * 3 / 5"), 120)
        self.assertEqual(xk.safe_eval_expression("2 + 3 * 4"), 14)
        self.assertAlmostEqual(xk.safe_eval_expression("sqrt(16) + max(1, 2)"), 6.0)

    def test_chinese_expression_forms(self):
        self.assertEqual(xk.safe_eval_expression("(128 + 72) × 3 ÷ 5"), 120)
        self.assertEqual(xk.safe_eval_expression("2的10次方"), 1024)
        self.assertEqual(xk.safe_eval_expression("100的15%"), 15)
        self.assertAlmostEqual(xk.safe_eval_expression("log10(1000)"), 3.0)

    def test_blocks_code_injection(self):
        for bad in (
            "__import__('os').system('echo hacked')",
            "open('secret.txt').read()",
            "(1).__class__.__bases__[0].__subclasses__()",
            "eval('1+1')",
            "x + 1",
        ):
            with self.assertRaises(ValueError):
                xk.safe_eval_expression(bad)

    def test_blocks_resource_abuse(self):
        for bad in ("2 ** 100000", "1 / 0", "9 ** 9 ** 9", "10 ** 20 * 10 ** 20"):
            with self.assertRaises(ValueError):
                xk.safe_eval_expression(bad)

    def test_tool_returns_friendly_error(self):
        out = self.toolbox.call("calculator", {"expression": "1/0"})
        self.assertIn("计算出错", out)
        out = self.toolbox.call("calculator", {"expression": "__import__('os')"})
        self.assertIn("计算出错", out)


class ToolTests(TempDataMixin, unittest.TestCase):
    def test_todo_add_list_done_remove_and_persistence(self):
        self.assertIn("已添加待办 #1", self.toolbox.call("todo", {"action": "add", "content": "复习信息熵"}))
        self.assertIn("已添加待办 #2", self.toolbox.call("todo", {"action": "add", "content": "整理错题本"}))
        listing = self.toolbox.call("todo", {"action": "list"})
        self.assertIn("1. [○] 复习信息熵", listing)
        self.assertIn("未完成 2 项", listing)
        self.assertIn("已完成待办 #1", self.toolbox.call("todo", {"action": "done", "index": 1}))
        # 重新实例化，验证数据确实写盘了
        again = xk.ToolBox(data_dir=self.tmp_dir)
        listing = again.call("todo", {"action": "list"})
        self.assertIn("1. [✓] 复习信息熵", listing)
        self.assertIn("未完成 1 项", listing)
        self.assertIn("序号不对", again.call("todo", {"action": "done", "index": 9}))
        self.assertIn("已删除待办 #2", again.call("todo", {"action": "remove", "index": 2}))

    def test_note_save_list_read_search(self):
        msg = self.toolbox.call(
            "note", {"action": "save", "title": "信息熵", "content": "H(X) = -Σ p(x) log₂ p(x)，衡量不确定性。"}
        )
        self.assertIn("已保存笔记《信息熵》", msg)
        self.assertIn("《信息熵》", self.toolbox.call("note", {"action": "list"}))
        self.assertIn("衡量不确定性", self.toolbox.call("note", {"action": "read", "title": "信息熵"}))
        self.assertIn("找到 1 篇", self.toolbox.call("note", {"action": "search", "query": "不确定性"}))
        self.assertIn("没有找到", self.toolbox.call("note", {"action": "search", "query": "不存在的词"}))
        self.assertIn("没有找到笔记", self.toolbox.call("note", {"action": "read", "title": "不存在"}))
        self.assertIn("不能为空", self.toolbox.call("note", {"action": "save", "title": "空", "content": "  "}))

    def test_study_plan_covers_topics_and_reserves_last_day(self):
        text = self.toolbox.call(
            "study_plan", {"days": 5, "minutes": 90, "topics": ["信息熵", "神经网络", "数据库"]}
        )
        for topic in ("信息熵", "神经网络", "数据库"):
            self.assertIn(topic, text)
        for day in range(1, 6):
            self.assertIn(f"第 {day} 天", text)
        self.assertIn("全真模拟", text)
        self.assertIn("间隔 3 天", text)
        # 参数兜底
        self.assertIn("1 到 30", self.toolbox.call("study_plan", {"days": 0, "minutes": 60}))
        self.assertIn("每天约 480 分钟", self.toolbox.call("study_plan", {"days": 3, "minutes": 9999}))
        # 字符串形式的知识点也能处理
        text = self.toolbox.call("study_plan", {"days": 3, "minutes": 60, "topics": "线性代数、概率论"})
        self.assertIn("线性代数", text)
        self.assertIn("概率论", text)

    def test_question_bank_is_valid_and_self_consistent(self):
        bank = self.toolbox._load_bank()
        self.assertGreaterEqual(len(bank), 12)
        self.assertEqual(len({item["id"] for item in bank}), len(bank))
        for item in bank:
            for field in ("topic", "q", "a"):
                self.assertTrue(str(item.get(field, "")).strip(), f"题目 {item.get('id')} 缺少 {field}")
            self.assertTrue(item.get("keywords") or item.get("any"), f"题目 {item.get('id')} 没有评分关键词")
            verdict, _, _ = xk.grade_answer(item, item["a"])
            self.assertEqual(verdict, "correct", f"题目 {item.get('id')} 的参考答案没有被判为正确")

    def test_quiz_flow_and_grading(self):
        question = self.toolbox.call("quiz", {"action": "next", "topic": "信息熵"})
        self.assertIn("【第 1 题", question)
        self.assertIn("信息熵", question)
        self.assertTrue(self.toolbox.has_pending_quiz())
        # 文不对题 -> wrong，并清空待答状态
        fb = self.toolbox.call("quiz", {"action": "answer", "answer": "香农是一位科学家"})
        self.assertIn("没答到要点", fb)
        self.assertFalse(self.toolbox.has_pending_quiz())
        self.assertIn("没有等待批改", self.toolbox.call("quiz", {"action": "answer", "answer": "x"}))
        # 部分正确
        self.toolbox.call("quiz", {"action": "next", "topic": "信息熵"})
        fb = self.toolbox.call("quiz", {"action": "answer", "answer": "衡量不确定性"})
        self.assertIn("基本正确", fb)
        # 参考答案 -> correct
        self.toolbox.call("quiz", {"action": "next", "topic": "信息熵"})
        reference = self.toolbox.pending_quiz["item"]["a"]
        fb = self.toolbox.call("quiz", {"action": "answer", "answer": reference})
        self.assertIn("回答正确", fb)
        # 跳过
        self.toolbox.call("quiz", {"action": "next", "topic": "信息熵"})
        skip = self.toolbox.call("quiz", {"action": "skip"})
        self.assertIn("参考答案", skip)
        self.assertFalse(self.toolbox.has_pending_quiz())
        stats = self.toolbox.call("quiz", {"action": "stats"})
        self.assertIn("已出题 4 道", stats)
        self.assertIn("正确 1", stats)
        self.assertIn("基本正确 1", stats)
        self.assertIn("待加强 1", stats)
        self.assertIn("跳过 1", stats)

    def test_quiz_unknown_topic_falls_back_to_bank(self):
        out = self.toolbox.call("quiz", {"action": "next", "topic": "量子力学"})
        self.assertIn("【第 1 题", out)
        self.assertIn("没有", out)

    def test_unknown_tool_and_bad_arguments_do_not_crash(self):
        self.assertIn("未知工具", self.toolbox.call("rm_rf", {}))
        self.assertIn("参数不正确", self.toolbox.call("calculator", {"wrong": 1}))
        self.assertIn("JSON 对象", self.toolbox.call("calculator", ["1+1"]))  # type: ignore[arg-type]
        # 多余的键会被忽略，不报错
        self.assertEqual(self.toolbox.call("calculator", {"expression": "6*7", "reason": "测试"}), "结果：42")


class LocalBrainTests(TempDataMixin, unittest.TestCase):
    def test_math_route_two_steps(self):
        events = []
        agent, _ = self.make_local_agent(events=events)
        final = agent.ask("帮我算一下 (128 + 72) × 3 ÷ 5 等于多少")
        self.assertEqual(final, "结果：120")
        kinds = [k for k, _ in events]
        self.assertEqual(kinds, ["question", "thought", "action", "observation", "final"])
        action = next(p for k, p in events if k == "action")
        self.assertEqual(action["tool"], "calculator")

    def test_plan_route_extracts_arguments(self):
        events = []
        agent, _ = self.make_local_agent(events=events)
        agent.ask("我要复习人工智能，5 天后考试，每天 90 分钟")
        action = next(p for k, p in events if k == "action")
        self.assertEqual(action["tool"], "study_plan")
        self.assertEqual(action["args"]["days"], 5)
        self.assertEqual(action["args"]["minutes"], 90)
        self.assertEqual(action["args"]["topics"], ["人工智能"])

    def test_todo_note_roundtrip_through_agent(self):
        agent, _ = self.make_local_agent()
        self.assertIn("已添加待办 #1", agent.ask("帮我添加待办：复习信息熵公式"))
        self.assertIn("已完成待办 #1", agent.ask("完成第 1 个待办"))
        self.assertIn("《信息熵》", agent.ask("记笔记，标题是「信息熵」，内容是 H(X) = -Σ p(x) log₂ p(x)，衡量不确定性。"))
        self.assertIn("搜索「不确定性」找到 1 篇", agent.ask("搜索笔记 不确定性"))
        self.assertIn("H(X)", agent.ask("查看笔记《信息熵》"))

    def test_quiz_two_turns_and_skip(self):
        agent, _ = self.make_local_agent()
        ask_out = agent.ask("考考我信息熵")
        self.assertIn("【第 1 题", ask_out)
        self.assertTrue(self.toolbox.has_pending_quiz())
        reference = self.toolbox.pending_quiz["item"]["a"]
        feedback = agent.ask(reference)
        self.assertIn("回答正确", feedback)
        agent.ask("考考我信息熵")
        skip = agent.ask("不会")
        self.assertIn("参考答案", skip)

    def test_chat_and_fallback(self):
        agent, _ = self.make_local_agent()
        self.assertIn("小科同学", agent.ask("你是谁？"))
        self.assertIn("你好", agent.ask("你好"))
        fallback = agent.ask("帮我订一张去火星的机票")
        self.assertIn("理解不了", fallback)
        self.assertIn("LLM_API_KEY", fallback)

    def test_date_like_text_is_not_treated_as_math(self):
        events = []
        agent, _ = self.make_local_agent(events=events)
        agent.ask("今天是 2026-12-30 吗")
        self.assertFalse(any(k == "action" and p.get("tool") == "calculator" for k, p in events))


class MemoryTests(unittest.TestCase):
    def test_trim_persist_clear_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            memory = xk.Memory(path, max_turns=2)
            for i in range(6):
                memory.add("user" if i % 2 == 0 else "assistant", f"消息 {i}")
            self.assertEqual([m["content"] for m in memory.items], ["消息 2", "消息 3", "消息 4", "消息 5"])
            reloaded = xk.Memory(path, max_turns=2)
            self.assertEqual(len(reloaded.items), 4)
            self.assertEqual(len(reloaded.recent(2)), 2)
            exported = reloaded.export_markdown(Path(tmp) / "exports")
            text = exported.read_text(encoding="utf-8")
            self.assertIn("消息 5", text)
            self.assertIn("# 小科同学 · 对话记录", text)
            reloaded.clear()
            self.assertEqual(xk.Memory(path).items, [])


class LLMConfigTests(unittest.TestCase):
    def test_from_env_prefers_llm_variables(self):
        env = {"LLM_API_KEY": "sk-test-123456", "LLM_BASE_URL": "https://example.com/v1/", "LLM_MODEL": "my-model"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = xk.LLMConfig.from_env()
        self.assertEqual(cfg.api_key, "sk-test-123456")
        self.assertEqual(cfg.base_url, "https://example.com/v1")
        self.assertEqual(cfg.model, "my-model")
        self.assertEqual(cfg.masked_key(), "sk-…3456")

    def test_from_env_defaults_when_empty(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = xk.LLMConfig.from_env()
        self.assertEqual(cfg.api_key, "")
        self.assertEqual(cfg.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(cfg.model, "deepseek-chat")
        self.assertIn("未配置", cfg.masked_key())


class FakeTransport:
    """按顺序返回预设回复，并记录每次请求的 payload。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, config, payload):
        self.calls.append(payload)
        if not self.replies:
            raise AssertionError("FakeTransport 的预设回复用完了")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [{"message": {"content": reply}}]}


class ReactParsingTests(unittest.TestCase):
    def test_parse_action_and_final(self):
        step = xk.parse_react_output('Thought: 需要计算\nAction: calculator\nAction Input: {"expression": "6*7"}')
        self.assertEqual(step.action, "calculator")
        self.assertEqual(step.action_input, {"expression": "6*7"})
        self.assertIsNone(step.final)

        step = xk.parse_react_output("Thought: 已经知道答案\nFinal Answer: 答案是 42")
        self.assertEqual(step.final, "答案是 42")

    def test_parse_tolerates_fences_chinese_colons_and_trailing_observation(self):
        raw = (
            "```text\n"
            "思考：先算一下\n"
            "Action：calculator\n"
            "Action Input：```json\n{\"expression\": \"1+1\"}\n```\n"
            "Observation: 这是模型自己编的观察\n"
            "```"
        )
        step = xk.parse_react_output(raw)
        self.assertEqual(step.action, "calculator")
        self.assertEqual(step.action_input, {"expression": "1+1"})
        self.assertEqual(step.thought, "先算一下")

    def test_parse_tolerates_single_quotes_dict(self):
        step = xk.parse_react_output("Thought: t\nAction: todo\nAction Input: {'action': 'list'}")
        self.assertEqual(step.action_input, {"action": "list"})

    def test_parse_errors(self):
        with self.assertRaises(xk.StepParseError):
            xk.parse_react_output("我觉得答案是 42")
        with self.assertRaises(xk.StepParseError):
            xk.parse_react_output("Thought: t\nAction: calculator\nAction Input: not-json")
        with self.assertRaises(xk.StepParseError):
            xk.parse_react_output("   ")


class LLMBrainLoopTests(TempDataMixin, unittest.TestCase):
    def build(self, replies, max_steps=6, events=None):
        transport = FakeTransport(replies)
        cfg = xk.LLMConfig(api_key="sk-test", base_url="https://fake.local/v1", model="fake-model")
        client = xk.LLMClient(cfg, transport=transport)
        memory = xk.Memory(self.tmp_dir / "memory.json")

        def on_event(kind, payload):
            if events is not None:
                events.append((kind, payload))

        agent = xk.StudyAgent(xk.LLMBrain(client, self.toolbox), self.toolbox, memory, max_steps=max_steps, on_event=on_event)
        return agent, transport

    def test_multi_step_tool_call_then_final(self):
        events = []
        replies = [
            'Thought: 用户要算乘法，交给计算器。\nAction: calculator\nAction Input: {"expression": "6*7"}',
            "Thought: 计算器已经给出 42，可以回答了。\nFinal Answer: 6 × 7 = 42。",
        ]
        agent, transport = self.build(replies, events=events)
        final = agent.ask("6乘7等于多少")
        self.assertEqual(final, "6 × 7 = 42。")
        self.assertEqual(len(transport.calls), 2)
        # 第二次请求里应带上第一次的工具观察结果，以及系统提示词与历史格式
        second = transport.calls[1]["messages"]
        self.assertEqual(second[0]["role"], "system")
        self.assertIn("calculator", second[0]["content"])
        self.assertEqual(transport.calls[1]["model"], "fake-model")
        self.assertIn("Observation: 结果：42", second[-1]["content"])
        kinds = [k for k, _ in events]
        self.assertEqual(
            kinds, ["question", "thought", "action", "observation", "thought", "final"]
        )
        # 第二轮对话时，历史对话（user/assistant）会进入 messages
        transport.replies.append("Thought: 记得。\nFinal Answer: 刚才算的是 42。")
        agent.ask("我们刚才算了什么？")
        third = transport.calls[2]["messages"]
        roles = [m["role"] for m in third]
        self.assertEqual(roles[0], "system")
        self.assertIn("user", roles[1:3])
        self.assertIn("assistant", roles[1:3])
        self.assertEqual(roles[-1], "user")

    def test_quiz_answer_flow_with_llm(self):
        replies = [
            'Thought: 用户想练一题。\nAction: quiz\nAction Input: {"action": "next", "topic": "数据库"}',
            "Thought: 题目已经给出，等用户回答。\nFinal Answer: 请看上面的题目，写出你的答案。",
            'Thought: 用户作答了，交给 quiz 批改。\nAction: quiz\nAction Input: {"action": "answer", "answer": "原子性、一致性、隔离性、持久性"}',
            "Thought: 批改完成。\nFinal Answer: 答得不错！四个特性是原子性、一致性、隔离性和持久性。",
        ]
        agent, transport = self.build(replies)
        agent.ask("考考我数据库")
        self.assertTrue(self.toolbox.has_pending_quiz())
        final = agent.ask("原子性、一致性、隔离性、持久性")
        self.assertIn("不错", final)
        self.assertFalse(self.toolbox.has_pending_quiz())
        self.assertEqual(self.toolbox.quiz_stats["correct"], 1)

    def test_format_error_is_fed_back_and_recovered(self):
        events = []
        replies = [
            "我觉得答案是 42。",  # 没有按格式 -> 触发纠错
            "Thought: 刚才格式不对，现在直接回答。\nFinal Answer: 1+1=2。",
        ]
        agent, transport = self.build(replies, events=events)
        final = agent.ask("1+1等于几")
        self.assertEqual(final, "1+1=2。")
        self.assertEqual(len(transport.calls), 2)
        self.assertIn("格式有误", transport.calls[1]["messages"][-1]["content"])
        self.assertIn("format_error", [k for k, _ in events])

    def test_gives_up_after_too_many_format_errors(self):
        agent, transport = self.build(["乱说一句"] * 5, max_steps=6)
        final = agent.ask("你好")
        self.assertIn("格式", final)
        self.assertEqual(len(transport.calls), 3)

    def test_unknown_tool_becomes_observation(self):
        replies = [
            'Thought: 用不存在的工具。\nAction: fly_to_moon\nAction Input: {}',
            "Thought: 工具不存在，直接回答。\nFinal Answer: 这个我还做不到。",
        ]
        agent, transport = self.build(replies)
        final = agent.ask("带我去月球")
        self.assertEqual(final, "这个我还做不到。")
        self.assertIn("未知工具", transport.calls[1]["messages"][-1]["content"])

    def test_llm_error_returns_friendly_message(self):
        events = []
        agent, _ = self.build([xk.LLMError("无法连接模型服务")], events=events)
        final = agent.ask("你好")
        self.assertIn("调用大模型时出了点问题", final)
        self.assertIn("无法连接模型服务", final)
        self.assertIn("error", [k for k, _ in events])

    def test_max_steps_guard(self):
        loop_reply = 'Thought: 再算一次。\nAction: calculator\nAction Input: {"expression": "1+1"}'
        agent, transport = self.build([loop_reply] * 10, max_steps=3)
        final = agent.ask("一直算")
        self.assertIn("还没理顺", final)
        self.assertEqual(len(transport.calls), 3)

    def test_final_answer_only_short_circuits(self):
        agent, transport = self.build(["Thought: 闲聊。\nFinal Answer: 你好呀！"])
        self.assertEqual(agent.ask("嗨"), "你好呀！")
        self.assertEqual(len(transport.calls), 1)

    def test_make_runtime_selects_brain_by_env(self):
        args = mock.Mock(offline=False, max_steps=6)
        with mock.patch.dict(os.environ, {}, clear=True):
            _, brain, label = xk.make_runtime(args, self.tmp_dir)
        self.assertIsInstance(brain, xk.LocalBrain)
        self.assertIn("离线", label)
        with mock.patch.dict(os.environ, {"LLM_API_KEY": "sk-abc"}, clear=True):
            _, brain, label = xk.make_runtime(args, self.tmp_dir)
        self.assertIsInstance(brain, xk.LLMBrain)
        self.assertIn("大模型", label)
        args.offline = True
        with mock.patch.dict(os.environ, {"LLM_API_KEY": "sk-abc"}, clear=True):
            _, brain, label = xk.make_runtime(args, self.tmp_dir)
        self.assertIsInstance(brain, xk.LocalBrain)


class DemoTests(unittest.TestCase):
    def test_demo_script_runs_cleanly_and_does_not_touch_repo_data(self):
        args = xk.build_parser().parse_args(["--demo", "--offline", "--no-color"])
        buffer = io.StringIO()
        real_stdout = sys.stdout
        try:
            sys.stdout = buffer
            outputs = xk.run_demo(args, xk.Colors(False))
        finally:
            sys.stdout = real_stdout
        text = buffer.getvalue()
        self.assertIn("结果：120", text)
        self.assertIn("回答正确", text)
        self.assertIn("演示结束", text)
        self.assertGreaterEqual(len(outputs), len(xk.DEMO_SCRIPT))
        # 演示用的临时目录不会在仓库 data/ 下留下运行产物
        repo_data = Path(__file__).resolve().parents[1] / "data"
        for name in ("todos.json", "notes.json", "memory.json"):
            self.assertFalse((repo_data / name).exists(), f"demo 不应写入 data/{name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
