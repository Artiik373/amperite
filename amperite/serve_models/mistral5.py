"""The Mistral 5 Nano dialect: the v7-style Tekken turns rendered here (the pack carries no chat template), `[THINK]` read as
the plain think tags. Text only: its tool calls are not parsed (the engine grammar form is unset). The turn layout is the
Mistral convention and is not yet checked against the release's own encoder."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect

BOS = "<s>"
EOS = "</s>"
THINK = {"[THINK]": "<think>", "[/THINK]": "</think>"}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type", "text") == "text")


class _Template:
    source = ""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if tools:
            raise ValueError("this model's tool calls are not supported: drop tools")
        system = "\n\n".join(_text(m.get("content")) for m in messages if m.get("role") == "system")
        out = BOS + (f"[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]" if system else "")
        for m in messages:
            role = m.get("role")
            if role == "user":
                out += f"[INST]{_text(m.get('content'))}[/INST]"
            elif role == "assistant":
                out += _text(m.get("content")) + EOS
            elif role != "system":
                raise ValueError(f"unsupported role {role!r}")
        return out


class _Parser(frontend.OutputParser):
    def feed(self, delta, *, final=False):
        for tag, plain in THINK.items():
            delta = delta.replace(tag, plain)
        return super().feed(delta, final=final)

    def _quoted_think_end(self, i):
        return False        # the tag is one token, never quoted text


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = "[/THINK]"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.[/THINK]"

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template(self, source):
        return _Template()

    def parser(self, thinking, tools, stream_tools=True):
        return _Parser(thinking=thinking, tools=None, stream_tools=stream_tools)

    def literal_tags(self, controls):
        tags = frontend.literal_tags(controls)
        top = max(map(ord, tags.values()))      # after the control marks
        tags.update({tag: chr(top + 1 + k) for k, tag in enumerate(THINK)})
        return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

    def forced_opening(self, name):
        raise ValueError("this model's tool calls are not supported: drop tool_choice")
