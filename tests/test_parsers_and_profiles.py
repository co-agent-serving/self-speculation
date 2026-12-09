from __future__ import annotations

import unittest
from types import SimpleNamespace

import self_speculation
from self_speculation import (
    StreamChunk,
    default_parser_registry,
    default_profile_registry,
    is_qwen35_family,
    render_qwen_json_tool_prompt,
)


def _decode_stream(decoder_name: str, text: str, step: int = 7) -> list[tuple[str, dict]]:
    dec = default_parser_registry().decoder(decoder_name)
    calls = []
    for i in range(0, len(text), step):
        calls.extend(dec.feed(StreamChunk(text=text[i : i + step])))
    calls.extend(dec.finish())
    return [(c.name, c.arguments) for c in calls]


class ParsersAndProfilesTest(unittest.TestCase):
    def test_all_builtin_tool_call_parsers_stream_cleanly(self) -> None:
        cases = [
            ("tagged_json", '<tool_call>\n{"name":"read","arguments":{"path":"a.txt"}}\n</tool_call>', [("read", {"path": "a.txt"})]),
            ("qwen_xml", "<tool_call><function=read><parameter=path>a.txt</parameter></function></tool_call>", [("read", {"path": "a.txt"})]),
            ("deepseek_v3", '<｜tool▁call▁begin｜>function<｜tool▁sep｜>read\n```json\n{"path":"a.txt"}\n```<｜tool▁call▁end｜>', [("read", {"path": "a.txt"})]),
            (
                "deepseek_dsml",
                '<｜DSML｜function_calls><｜DSML｜invoke name="read"><｜DSML｜parameter name="path" string="true">a.txt</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>',
                [("read", {"path": "a.txt"})],
            ),
            ("pythonic", '[read(path="a.txt", limit=5)]', [("read", {"path": "a.txt", "limit": 5})]),
        ]
        for parser_name, payload, expected in cases:
            with self.subTest(parser=parser_name):
                self.assertEqual(_decode_stream(parser_name, payload), expected)
                self.assertEqual(_decode_stream("auto", payload), expected)

    def test_profile_registry_and_qwen_prompt_rendering(self) -> None:
        registry = default_profile_registry()
        self.assertEqual(registry.resolve(model_name="Qwen/Qwen4-35B-A3B").profile.profile_id, "qwen4_xml")
        self.assertEqual(registry.resolve(model_name="deepseek-ai/DeepSeek-V4").profile.profile_id, "deepseek_v4_dsml")
        self.assertTrue(is_qwen35_family("Qwen/Qwen3.5-35B-A3B"))
        prompt = render_qwen_json_tool_prompt(
            SimpleNamespace(apply_chat_template=lambda msgs, **_: "\n".join(m["content"] for m in msgs)),
            [{"role": "user", "content": "hi"}],
            [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
        )
        self.assertIn("<tool_call>", prompt)
        self.assertIn("read", prompt)
        self.assertTrue(hasattr(self_speculation, "__version__"))


if __name__ == "__main__":
    unittest.main()
