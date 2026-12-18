"""The Mistral 5 Nano dialect: the v15 prompt layout and the call parser.

usage: python -m unittest amperite.serve_models.test_mistral5 (from the repository root)"""
import json
import unittest

from amperite.serve_models.mistral5 import Mistral5

TOOLS = [{"name": "get_weather", "description": "Weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def events(chunks, thinking=True, tools=TOOLS, capped=False):
    p = Mistral5().parser(thinking, tools)
    out = []
    for c in chunks:
        out += p.feed(c)
    out += p.finish(capped=capped)
    merged = []
    for e in out:
        if e.kind in ("reasoning", "content") and merged and merged[-1][0] == e.kind:
            merged[-1] = (e.kind, merged[-1][1] + e.text)
        elif e.kind in ("reasoning", "content"):
            merged.append((e.kind, e.text))
        elif e.kind == "tool_call":
            merged.append(("call", e.call.name, e.call.arguments))
    return [m for m in merged if not (m[0] in ("reasoning", "content") and not m[1].strip())]


class Prompt(unittest.TestCase):
    def test_v15_layout(self):
        msgs = [{"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "content": "18 C"},
                {"role": "assistant", "content": "18 C."},
                {"role": "user", "content": "Thanks"}]
        tools = json.dumps([{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                                               "parameters": TOOLS[0]["parameters"]}}])
        want = ("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"
                "[AVAILABLE_TOOLS]" + tools + "[/AVAILABLE_TOOLS]"
                '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
                "[INST]Weather in Paris?[/INST]"
                '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
                "[TOOL_RESULTS]18 C[/TOOL_RESULTS]"
                "18 C.</s>"
                "[INST]Thanks[/INST]")
        self.assertEqual(Mistral5().template("").render(msgs, tools=TOOLS), want)

    def test_effort(self):
        t = Mistral5().template("")
        msgs = [{"role": "user", "content": "hi"}]
        for kw, level in (({}, "high"), ({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": "medium"}, "high"),
                          ({"reasoning_effort": "max"}, "max"), ({"enable_thinking": False}, "low")):
            self.assertIn('{"reasoning_effort": "%s"}' % level, t.render(msgs, **kw))
        self.assertNotIn("[AVAILABLE_TOOLS]", t.render(msgs))

    def test_history_thinking(self):
        msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "r"},
                {"role": "user", "content": "c"}]
        t = Mistral5().template("")
        self.assertIn("[/INST]b</s>", t.render(msgs))
        self.assertIn("[/INST][THINK]r[/THINK]b</s>", t.render(msgs, preserve_reasoning=True))


class Parser(unittest.TestCase):
    TEXT = '[THINK]plan[/THINK]Let me check.[TOOL_CALLS]get_weather[ARGS]{"city": "Pa}{ris\\""}' \
           '[TOOL_CALLS]get_weather[CALL_ID]x1[ARGS]{"city": "Rome"}'

    def test_whole_and_by_character(self):
        want = [("reasoning", "plan"), ("content", "Let me check."),
                ("call", "get_weather", {"city": 'Pa}{ris"'}), ("call", "get_weather", {"city": "Rome"})]
        self.assertEqual(events([self.TEXT]), want)
        self.assertEqual(events(list(self.TEXT)), want)

    def test_text_only(self):
        self.assertEqual(events(["[THINK]x[/THINK]", "Hello [TOOL", "S] world"]),
                         [("reasoning", "x"), ("content", "Hello [TOOLS] world")])

    def test_no_thinking_block(self):
        self.assertEqual(events(["Hi", " there"]), [("content", "Hi there")])
        self.assertEqual(events(['[TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}']),
                         [("call", "get_weather", {"city": "Oslo"})])

    def test_cut_call_dropped_when_capped(self):
        self.assertEqual(events(['A[TOOL_CALLS]f[ARGS]{"a": 1'], thinking=False, capped=True), [("content", "A")])

    def test_forced_opening(self):
        self.assertEqual(Mistral5().forced_opening("f"), "[TOOL_CALLS]f[ARGS]")


if __name__ == "__main__":
    unittest.main()
