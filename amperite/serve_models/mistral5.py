"""The Mistral 5 Nano dialect: Mistral's v15 instruct encoding (tokenizer/tekken.json `config.version`, as mistral-common's
InstructTokenizerV15 writes it), `[THINK]` read as the plain think tags, calls `[TOOL_CALLS]name[ARGS]{json}`.

Prompt: BOS; each system message in place as `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]`; before the first `[INST]` the tools
(`[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]`) and the settings (`[MODEL_SETTINGS]{"reasoning_effort": ..}[/MODEL_SETTINGS]`);
an assistant turn is its text, its calls, then EOS; a tool result is `[TOOL_RESULTS]..[/TOOL_RESULTS]`."""
from __future__ import annotations

import json
from pathlib import Path

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<s>"
EOS = "</s>"
BEGIN_THINK = "[THINK]"
THINK = {BEGIN_THINK: "<think>", "[/THINK]": "</think>"}
TOOL_CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"
CALL_ID = "[CALL_ID]"
EFFORTS = ("low", "high", "max")      # tekken.json model_settings_builder.reasoning_effort.values
DEFAULT_EFFORT = "high"               # its default


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type", "text") == "text")


def _effort(kwargs) -> str:
    """The settings' reasoning effort: thinking off is the lowest level the model takes (it has no `none`); an
    unknown or unsupported level renders as the default high."""
    if kwargs.get("enable_thinking") is False:
        return "low"
    level = kwargs.get("reasoning_effort")
    return level if level in EFFORTS else DEFAULT_EFFORT


def _tool(t: dict) -> dict:
    fn = t.get("function", t) if t.get("type") == "function" else t
    return {"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                             "parameters": fn.get("parameters") or {}}}


class _Template:
    source = (Path(__file__).resolve().parents[2] / "serve/models/mistral5_chat_template.jinja").read_text(encoding="utf-8")

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        preserve = bool(kwargs.get("preserve_reasoning"))
        head = "[MODEL_SETTINGS]" + json.dumps({"reasoning_effort": _effort(kwargs)}) + "[/MODEL_SETTINGS]"
        if tools:
            head += "[AVAILABLE_TOOLS]" + json.dumps([_tool(t) for t in tools], ensure_ascii=False) + "[/AVAILABLE_TOOLS]"
        head_pending = True
        out = BOS
        if not messages or messages[0].get("role") != "system":
            out += head
            head_pending = False
        for i, m in enumerate(messages):
            role = m.get("role")
            if role == "system":
                out += f"[SYSTEM_PROMPT]{_text(m.get('content'))}[/SYSTEM_PROMPT]"
                if i == 0 and head_pending:
                    out += head
                    head_pending = False
            elif role == "user":
                if head_pending:
                    out += head
                    head_pending = False
                out += f"[INST]{_text(m.get('content'))}[/INST]"
            elif role == "assistant":
                if preserve and m.get("reasoning_content"):
                    out += f"[THINK]{m['reasoning_content']}[/THINK]"
                out += _text(m.get("content"))
                for c in m.get("tool_calls") or []:
                    fn = c["function"]
                    args = fn.get("arguments", {})
                    out += TOOL_CALLS + fn["name"] + ARGS + (args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))
                out += EOS
            elif role == "tool":
                out += f"[TOOL_RESULTS]{_text(m.get('content'))}[/TOOL_RESULTS]"
            else:
                raise ValueError(f"unsupported role {role!r}")
        return out


class _TextParser(frontend.OutputParser):
    def feed(self, delta, *, final=False):
        for tag, plain in THINK.items():
            delta = delta.replace(tag, plain)
        return super().feed(delta, final=final)

    def _quoted_think_end(self, i):
        return False        # the tag is one token, never quoted text


class _Parser:
    """Thinking and text through _TextParser; from `[TOOL_CALLS]` on, calls: a name, `[ARGS]`, one JSON value. The model
    opens its thinking itself: a reply that does not start with `[THINK]` is the answer."""

    def __init__(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        self.text = _TextParser(thinking=thinking, tools=None, stream_tools=stream_tools)
        self.tools = bool(tools)
        self.stream_tools = stream_tools
        self.mode = "text"           # text | name | args
        self.hold = ""               # text mode: a tail that may start `[TOOL_CALLS]`; call modes: the unread call text
        self.call: ToolCall | None = None
        self.raw = ""                # the argument text read so far
        self.depth, self.in_str, self.esc = 0, False, False
        self.opening = thinking      # the reply's start is not read yet: does it open the thinking?

    @property
    def state(self) -> str:
        return self.text.state if self.mode == "text" else "call"

    @property
    def buf(self) -> str:
        return self.text.buf + self.hold

    def _start(self, out: list) -> None:
        self.mode, self.raw, self.depth, self.in_str, self.esc = "name", "", 0, False, False

    def _name(self, out: list) -> bool:
        at = self.hold.find(ARGS)
        if at < 0:
            return False
        name = self.hold[:at]
        cut = name.find(CALL_ID)
        name = (name[:cut] if cut >= 0 else name).strip()
        self.call = ToolCall(name=name, arguments={})
        if self.stream_tools:
            out.append(Event("tool_start", call=self.call))
        self.hold, self.mode = self.hold[at + len(ARGS):], "args"
        return True

    def _args(self, out: list) -> bool:
        """Reads the JSON value up to its end (an object or array by its brackets); True when the call ended."""
        s = self.hold
        if not self.raw:
            s = s.lstrip()
            if not s:
                self.hold = ""
                return False
        end = -1
        if (self.raw or s)[0] in "{[":
            for k, ch in enumerate(s):
                if self.esc:
                    self.esc = False
                elif self.in_str:
                    self.esc = ch == "\\"
                    self.in_str = ch != '"'
                elif ch == '"':
                    self.in_str = True
                elif ch in "{[":
                    self.depth += 1
                elif ch in "}]":
                    self.depth -= 1
                    if self.depth == 0:
                        end = k + 1
                        break
            piece = s if end < 0 else s[:end]
        else:                                     # a bare value: it ends at the next call or the turn's end
            nxt = s.find(TOOL_CALLS)
            keep = frontend.hold_back(s, (TOOL_CALLS,)) if nxt < 0 else 0
            end = nxt if nxt >= 0 else -1
            piece = s[:nxt] if nxt >= 0 else s[:len(s) - keep]
            s_rest = s[len(piece):]
            self.raw += piece
            if piece and self.stream_tools:
                out.append(Event("tool_args", piece, call=self.call))
            self.hold = s_rest
            if end < 0:
                return False
            self._end_call(out)
            return True
        self.raw += piece
        if piece and self.stream_tools:
            out.append(Event("tool_args", piece, call=self.call))
        self.hold = "" if end < 0 else s[end:]
        if end < 0:
            return False
        self._end_call(out)
        return True

    def _end_call(self, out: list) -> None:
        try:
            args = json.loads(self.raw) if self.raw.strip() else {}
        except json.JSONDecodeError:
            args = {"arguments": self.raw}
        if not isinstance(args, dict):
            args = {"arguments": args}
        self.call.arguments = args
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        self.call, self.mode = None, "after"

    def _after(self, out: list) -> bool:
        """Between calls: another `[TOOL_CALLS]`, or text, which goes on as the reply."""
        s = self.hold.lstrip()
        if s.startswith(TOOL_CALLS):
            self.hold = s[len(TOOL_CALLS):]
            self._start(out)
            return True
        if not s or TOOL_CALLS.startswith(s):
            return False
        self.mode, self.hold = "text", ""
        out.extend(self.text.feed(s))
        return False

    def feed(self, delta: str) -> list[Event]:
        out: list[Event] = []
        if self.mode == "text":
            s = self.hold + delta
            if self.opening:
                lead = s.lstrip()
                if lead.startswith(BEGIN_THINK):
                    s, self.opening = lead[len(BEGIN_THINK):], False
                elif BEGIN_THINK.startswith(lead):
                    self.hold = s
                    return out
                else:
                    self.text.state, self.opening = "content", False
            at = s.find(TOOL_CALLS)
            if at < 0:
                keep = frontend.hold_back(s, (TOOL_CALLS, *THINK))   # a tag reaches the text parser whole
                self.hold = s[len(s) - keep:]
                return out + self.text.feed(s[:len(s) - keep])
            out.extend(self.text.feed(s[:at], final=True))
            self.hold = s[at + len(TOOL_CALLS):]
            self._start(out)
        else:
            self.hold += delta
        while True:
            if self.mode == "name":
                more = self._name(out)
            elif self.mode == "args":
                more = self._args(out)
            elif self.mode == "after":
                more = self._after(out)
            else:
                return out
            if not more:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        out: list[Event] = []
        if self.mode == "text":
            if self.opening:
                self.text.state, self.opening = "content", False
            if self.hold:
                out.extend(self.text.feed(self.hold))
                self.hold = ""
            return out + self.text.finish(capped=capped)
        if self.mode == "args" and not capped:
            self.raw += self.hold
            if self.hold and self.stream_tools:
                out.append(Event("tool_args", self.hold, call=self.call))
            self.hold = ""
            self._end_call(out)
        self.mode, self.hold = "after", ""
        return out


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = "[/THINK]"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.[/THINK]"
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use low, high or max")
        return level

    def template(self, source):
        return _Template()

    def parser(self, thinking, tools, stream_tools=True):
        return _Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        tags = frontend.literal_tags(controls)
        top = max(map(ord, tags.values()))      # after the control marks
        tags.update({tag: chr(top + 1 + k) for k, tag in enumerate(THINK)})
        return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

    def forced_opening(self, name):
        return TOOL_CALLS + (f"{name}{ARGS}" if name else "")
