"""Canonical boundary-relative draft bodies for built-in parser branches."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from typing import Any

from ..models import ToolCall
from .base import DraftBoundary


@dataclass(frozen=True, slots=True)
class ToolCallSyntax:
    """Text framing shared by probe continuation and D3 serialization."""

    boundary: str
    probe_prefix: str
    close: str | None = None


ToolCallFormatter = Callable[[tuple[ToolCall, ...]], str]


class FormatterRegistrationError(ValueError):
    pass


class ToolCallFormatterRegistry:
    """Named serializers selected by a model protocol Profile."""

    def __init__(self) -> None:
        self._formatters: OrderedDict[str, ToolCallFormatter] = OrderedDict()

    def register(
        self,
        name: str,
        formatter: ToolCallFormatter,
        *,
        replace: bool = False,
    ) -> None:
        normalized = name.strip().lower()
        if not normalized:
            raise FormatterRegistrationError("formatter name must not be empty")
        if not callable(formatter):
            raise FormatterRegistrationError("formatter must be callable")
        if normalized in self._formatters and not replace:
            raise FormatterRegistrationError(
                f"formatter {normalized!r} is already registered"
            )
        self._formatters[normalized] = formatter

    def names(self) -> tuple[str, ...]:
        return tuple(self._formatters)

    def formatter(self, name: str) -> ToolCallFormatter:
        normalized = name.strip().lower()
        try:
            return self._formatters[normalized]
        except KeyError as error:
            raise FormatterRegistrationError(
                f"unknown tool-call formatter {name!r}"
            ) from error

    def format(self, name: str, calls: tuple[ToolCall, ...]) -> str:
        return self.formatter(name)(calls)


_TOOL_CALL_SYNTAXES = {
    "tagged_json": ToolCallSyntax("<tool_call>", '<tool_call>\n{"name":"', "</tool_call>"),
    "qwen_xml": ToolCallSyntax("<tool_call>", "<tool_call>\n<function=", "</tool_call>"),
    "qwen4_xml": ToolCallSyntax("<tool_call>", "<tool_call>\n", "</tool_call>"),
    "deepseek_dsml": ToolCallSyntax(
        "<｜DSML｜tool_calls>", '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="', "</｜DSML｜tool_calls>"
    ),
    "deepseek_v3": ToolCallSyntax(
        "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>", "<｜tool▁calls▁end｜>"
    ),
    "mistral_json": ToolCallSyntax("[TOOL_CALLS]", "[TOOL_CALLS]"),
    "llama_json": ToolCallSyntax("<|python_tag|>", "<|python_tag|>"),
    "pythonic": ToolCallSyntax("<|python_tag|>", "<|python_tag|>"),
}


def tool_call_syntax(format_name: str) -> ToolCallSyntax:
    """Return the canonical framing for a registered output format."""
    if not (normalized := format_name.strip().lower()):
        raise ValueError("format_name must not be empty")
    return _TOOL_CALL_SYNTAXES.get(normalized, _TOOL_CALL_SYNTAXES["tagged_json"])


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_call(call: ToolCall) -> dict[str, Any]:
    return {"name": call.name, "arguments": call.arguments}


def _qwen_function(call: ToolCall, *, xml_escape: bool = True) -> str:
    esc = (lambda s: escape(s, quote=False)) if xml_escape else (lambda s: s)
    arguments = call.arguments if isinstance(call.arguments, dict) else {"value": call.arguments}
    if xml_escape:
        parts = [f"<function={esc(call.name)}>"]
        for key, value in arguments.items():
            rendered = value if isinstance(value, str) else _json(value)
            parts.append(f"\n<parameter={esc(str(key))}>\n{esc(rendered)}\n</parameter>")
        parts.append("\n</function>")
        return "".join(parts)
    parts = [f"<function={call.name}>\n"]
    for key, value in arguments.items():
        rendered = value if isinstance(value, str) else _json(value)
        parts.append(f"<parameter={key}>\n{rendered}\n</parameter>\n")
    parts.append("</function>\n")
    return "".join(parts)


def _dsml_invoke(call: ToolCall) -> str:
    call_id = f' id="{escape(call.call_id, quote=True)}"' if call.call_id else ""
    parts = [f'<｜DSML｜invoke name="{escape(call.name, quote=True)}"{call_id}>']
    arguments = call.arguments if isinstance(call.arguments, dict) else {"value": call.arguments}
    for key, value in arguments.items():
        is_str = isinstance(value, str)
        rendered = value if is_str else _json(value)
        parts.append(
            f'\n<｜DSML｜parameter name="{escape(str(key), quote=True)}" string="{"true" if is_str else "false"}">'
            f"{escape(rendered, quote=False)}</｜DSML｜parameter>"
        )
    parts.append("\n</｜DSML｜invoke>")
    return "".join(parts)


def _deepseek_v3_call(call: ToolCall) -> str:
    return f"<｜tool▁call▁begin｜>function<｜tool▁sep｜>{call.name}\n```json\n{_json(call.arguments)}\n```<｜tool▁call▁end｜>"


def _pythonic(calls: tuple[ToolCall, ...]) -> str:
    rendered = (
        [call.raw for call in calls]
        if all(call.raw for call in calls)
        else [f"{call.name}(arguments={repr(call.arguments)})" for call in calls]
    )
    return rendered[0] if len(rendered) == 1 else "[" + ", ".join(rendered) + "]"


def format_tool_call_draft(tool_calls: tuple[ToolCall, ...]) -> str:
    """Serialize calls after, but not including, their tool-call boundary."""
    if not tool_calls:
        raise ValueError("tool_calls must not be empty")
    fmt = tool_calls[0].format
    if fmt in ("qwen_xml", "qwen4_xml"):
        return "\n" + "</tool_call>\n<tool_call>\n".join(_qwen_function(c, xml_escape=fmt == "qwen_xml") for c in tool_calls)
    if fmt == "deepseek_dsml":
        return "\n" + "\n".join(_dsml_invoke(c) for c in tool_calls)
    if fmt == "deepseek_v3":
        return "\n".join(_deepseek_v3_call(c) for c in tool_calls)
    if fmt == "pythonic":
        return _pythonic(tool_calls)
    return "\n" + _json(_json_call(tool_calls[0]) if len(tool_calls) == 1 else [_json_call(c) for c in tool_calls])


def default_tool_call_formatter_registry() -> ToolCallFormatterRegistry:
    registry = ToolCallFormatterRegistry()
    for name in (
        "tagged_json", "qwen_xml", "qwen4_xml", "deepseek_dsml", "deepseek_v3",
        "mistral_json", "llama_json", "pythonic", "xlam_json", "bare_json", "structured",
    ):
        registry.register(name, format_tool_call_draft)
    return registry


def default_draft_boundary(tool_calls: tuple[ToolCall, ...]) -> DraftBoundary:
    if not tool_calls:
        raise ValueError("tool_calls must not be empty")
    return DraftBoundary(text=tool_call_syntax(tool_calls[0].format).boundary)
