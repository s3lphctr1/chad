import unittest

from assistant import chatformat as cf
from assistant.encoding_qwen4 import Qwen4ChatEncoder

CLOCK = {"type": "function", "function": {"name": "clock_now", "description": "Current local time.",
                                          "parameters": {"type": "object", "properties": {}}}}


def norm(segs):
    """(text, special) list with empty texts dropped and neighbouring special segments joined.
    Data segments stay separate: their boundaries change tokenization."""
    out = []
    for text, special in segs:
        if not text:
            continue
        if special and out and out[-1][1]:
            out[-1] = (out[-1][0] + text, True)
        else:
            out.append((text, special))
    return out


class ChatFormatTest(unittest.TestCase):
    def test_matches_official(self):
        msgs = [
            {"role": "user", "content": "Plan lunch"},
            {"role": "assistant", "content": "ok", "reasoning_content": "r",
             "tool_calls": [{"type": "function", "function": {"name": "clock_now", "arguments": {}}}]},
            {"role": "tool", "content": '{"time": "12:00"}'},
        ]
        enc = Qwen4ChatEncoder(None)
        official = [(s.text, s.allow_special) for s in
                    enc.encode(msgs, [CLOCK], reasoning_effort="low", add_generation_prompt=True)]
        # what the model generates itself in the assistant turn (held by the engine, not built by us)
        generated = [("r", False), ("</think>", True), ("ok", False)] + \
            [(s.text, s.allow_special) for s in enc._tool_call_segments(msgs[1]["tool_calls"][0], trainable=True)]
        ours = (cf.system_segments("low", [CLOCK]) + cf.user_segments("Plan lunch") + cf.gen_prompt_segments("low")
                + generated + cf.close_turn_segments() + cf.tool_segments('{"time": "12:00"}')
                + cf.gen_prompt_segments("low"))
        self.assertEqual(norm(ours), norm(official))

    def test_identity_matches_official(self):  # the assistant's name, as Qwen's own encoder places a system message
        who = "You are Chad, the user's personal assistant."
        enc = Qwen4ChatEncoder(None)
        official = [(s.text, s.allow_special) for s in
                    enc.encode([{"role": "system", "content": who}, {"role": "user", "content": "Hi"}], [CLOCK],
                               reasoning_effort="low", add_generation_prompt=True)]
        ours = cf.system_segments("low", [CLOCK], who) + cf.user_segments("Hi") + cf.gen_prompt_segments("low")
        self.assertEqual(norm(ours), norm(official))

    def test_agent_is_named_chad(self):
        from assistant.agent import IDENTITY
        self.assertIn("Chad", IDENTITY)

    def test_gen_prompt_off_closes_think(self):
        self.assertEqual(norm(cf.gen_prompt_segments("off")), [("<|im_start|>assistant\n<think></think>", True)])

    def test_parse_two_calls(self):
        text = ("Sure.<tool_call>\n<function=gmail_search>\n<parameter=query>\nis:unread\n</parameter>\n"
                "<parameter=max>\n5\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=clock_now>\n"
                "</function>\n</tool_call>")
        self.assertEqual(cf.parse_tool_calls(text), [("gmail_search", {"query": "is:unread", "max": 5}), ("clock_now", {})])
        self.assertEqual(cf.strip_tool_calls(text), "Sure.")

    def test_string_parameter_stays_string(self):
        text = '<tool_call>\n<function=say>\n<parameter=text>\n"hi"\n</parameter>\n</function>\n</tool_call>'
        self.assertEqual(cf.parse_tool_calls(text), [("say", {"text": "hi"})])

    def test_unclosed_call_not_parsed(self):
        self.assertEqual(cf.parse_tool_calls("<tool_call>\n<function=clock_now>\n</function>\n"), [])


if __name__ == "__main__":
    unittest.main()
