"""安全计算工具测试。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pytest

from core.tools.util_tools import safe_eval


def test_arithmetic():
    assert safe_eval("(3+5)*2") == 16
    assert safe_eval("10 / 4") == 2.5
    assert safe_eval("2 ** 10") == 1024
    assert safe_eval("17 % 5") == 2


def test_math_functions():
    assert safe_eval("sqrt(144)") == 12.0
    assert pytest.approx(safe_eval("2**0.5")) == 1.4142135623
    assert safe_eval("round(3.7)") == 4


def test_unicode_operators():
    assert safe_eval("3 × 4") == 12
    assert safe_eval("8 ÷ 2") == 4
    assert safe_eval("2 ^ 8") == 256


def test_division_by_zero():
    with pytest.raises(ValueError, match="除数"):
        safe_eval("1 / 0")


def test_rejects_arbitrary_code():
    for bad in ("__import__('os').system('x')", "1; import os", "open('a')", "lambda: 1", "print(1)"):
        with pytest.raises(ValueError):
            safe_eval(bad)


def test_rejects_non_numeric():
    with pytest.raises(ValueError):
        safe_eval("'a' + 'b'")


def test_empty():
    with pytest.raises(ValueError):
        safe_eval("   ")
