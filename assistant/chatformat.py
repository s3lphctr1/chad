"""Qwen4 chat turns as (text, allow_special) segments, built with Qwen's official encoder (encoding_qwen4.py,
copied unchanged, Apache-2.0), and tool-call parsing with its official regexes.

The engine keeps the conversation state, so turns are appended one by one; the assistant's own tokens come from
the engine and are never re-rendered.
"""
from .encoding_qwen4 import Qwen4ChatEncoder, _TOOLCALL_RE, _parse_parameters

Seg = tuple  # (text: str, allow_special: bool)
_enc = Qwen4ChatEncoder(None)  # rendering needs no tokenizer


def _plain(segs):
    return [(s.text, s.allow_special) for s in segs if s.text]


def system_segments(effort, tools, identity=None):
    """System turn: 'Reasoning effort is set to <effort>.' plus the tools block; then, like Qwen's own encoder does
    with a system message, a second system turn with identity (who the assistant is)."""
    segs = []
    _enc._render_system(segs, {"role": "system", "content": _enc.REASONING_INSTRUCTIONS[effort]},
                        _enc._normalize_tools(tools))
    if identity:
        _enc._render_system(segs, {"role": "system", "content": identity}, None)
    return _plain(segs)


def user_segments(text):
    segs = []
    _enc._render_user(segs, {"role": "user", "content": text})
    return _plain(segs)


def tool_segments(result_json):
    segs = []
    _enc._render_tool(segs, {"role": "tool", "content": result_json})
    return _plain(segs)


def gen_prompt_segments(effort):
    segs = [("<|im_start|>assistant\n", True), ("<think>", True)]
    return segs + [("</think>", True)] if effort == "off" else segs


def close_turn_segments():
    """Closes an assistant turn whose <|im_end|> the engine stopped on (it is not fed back automatically)."""
    return [("<|im_end|>", True), ("\n", True)]


def parse_tool_calls(text):
    """[(name, args)] for every complete <tool_call> block; parameter values are JSON-decoded when possible."""
    return [(m.group("name"), _parse_parameters(m.group("body"))) for m in _TOOLCALL_RE.finditer(text)]


def strip_tool_calls(text):
    return _TOOLCALL_RE.sub("", text).strip()
