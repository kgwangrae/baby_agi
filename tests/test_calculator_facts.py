"""계산 자원 제한과 사실수첩의 저장·재시작·실패 시 원본 보존을 확인한다."""

import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools import SafeMathEvaluator, calculate_math, write_fact


class CalculatorTests(unittest.TestCase):
    def test_finite_large_calculations_are_not_limited_by_magnitude(self):
        expected = 928498981 - 77711 * math.exp(50)
        self.assertEqual(float(calculate_math("928498981 - 77711 * exp(50)", raise_errors=True)), expected)
        self.assertEqual(float(calculate_math("1e13 / 1e3", raise_errors=True)), 1e10)
        for expression in ("2.0**1000", "pow(2, 1000)"):
            with self.subTest(expression=expression):
                self.assertEqual(float(calculate_math(expression, raise_errors=True)), math.pow(2, 1000))
        self.assertEqual(calculate_math("10**1000", raise_errors=True), "1" + "0" * 1000)

    def test_oversized_integer_power_is_rejected_before_execution(self):
        power = Mock(side_effect=AssertionError("큰 정수 연산을 시작하면 안 된다."))
        with patch.dict(SafeMathEvaluator.BINARY_OPERATORS, {ast.Pow: power}):
            with self.assertRaisesRegex(ValueError, "Integer power.*calculation limit"):
                calculate_math("2**1000000000", raise_errors=True)
        power.assert_not_called()

    def test_rounding_far_beyond_integer_digits_does_not_build_a_huge_power(self):
        rounding = Mock(side_effect=AssertionError("거대한 반올림 단위를 만들면 안 된다."))
        with patch.dict(SafeMathEvaluator.ALLOWED_NAMES, {"round": rounding}):
            self.assertEqual(calculate_math("round(1, -1000000000)", raise_errors=True), "0")
            self.assertEqual(calculate_math("round(-1, -1000000000)", raise_errors=True), "0")
        rounding.assert_not_called()
        self.assertEqual(calculate_math("round(155, -1)", raise_errors=True), "160")

    def test_numeric_range_complexity_and_input_errors_remain_distinct(self):
        cases = (
            ("exp(1000)", OverflowError, "Floating-point range"),
            ("1e308 * 10", ValueError, "not finite"),
            ("inf", ValueError, "not finite"),
            ("nan", ValueError, "not finite"),
            ("1 / 0", ZeroDivisionError, "division by zero"),
            ("factorial(1000000)", ValueError, "factorial input.*calculation limit"),
            ("comb(1000000, 2)", ValueError, "comb inputs.*calculation limit"),
            ("1+" * 40 + "1", ValueError, "too complex"),
            ("sqrt(-1)", ValueError, "domain"),
            ("__import__('os')", (ValueError, NameError), "approved|Unauthorized"),
        )
        for expression, exception, message in cases:
            with self.subTest(expression=expression), self.assertRaisesRegex(exception, message):
                calculate_math(expression, raise_errors=True)


class FactNotepadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "calculator_facts_test_memory", Path(__file__).resolve().parents[1] / "memory.py",
        )
        cls.memory = importlib.util.module_from_spec(spec)
        modules = {spec.name: cls.memory, "chromadb": Mock(), "sentence_transformers": Mock()}
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(cls.memory)

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "facts.json"

    def test_numeric_facts_survive_restart_and_are_available_in_context(self):
        notepad = self.memory.FactNotepad(self.path)
        values = {"기준 연도": "2026", "측정 오차": "-0.25", "남은 횟수": "0"}
        for key, value in values.items():
            self.assertEqual(write_fact(notepad, key, value), (key, value))
        restored = self.memory.FactNotepad(self.path)
        for key, value in values.items():
            self.assertEqual(restored.facts[key], value)
            self.assertIn(f"- {key}: {value}", restored.get_all())

    def test_loading_preserves_existing_text_and_does_not_rewrite_the_file(self):
        existing = {"dadname": "Kim", "기준 연도": "2026", "key": "N/A", "원문": "漢字  " + "가" * 310}
        self.path.write_text(json.dumps(existing, ensure_ascii=False) + "\n", encoding="utf-8")
        original = self.path.read_bytes()
        notepad = self.memory.FactNotepad(self.path)
        self.assertEqual(notepad.facts, existing)
        self.assertEqual(self.path.read_bytes(), original)
        write_fact(notepad, "새 항목", "새 사실")
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved, {**existing, "새 항목": "새 사실"})
        write_fact(notepad, "dadname", "Lee")
        self.assertEqual(notepad.facts["dadname"], "Lee")
        self.assertNotIn("아빠 이름 (Dad name)", notepad.facts)
        self.assertEqual(write_fact(notepad, "아빠 이름", "Park"), ("아빠 이름", "Park"))
        self.assertEqual(notepad.facts["dadname"], "Lee")
        self.assertNotIn("아빠 이름 (Dad name)", notepad.facts)

    def test_distinct_names_keep_their_word_boundaries_after_restart(self):
        notepad = self.memory.FactNotepad(self.path)
        write_fact(notepad, "New Ark", "A")
        write_fact(notepad, "Newark", "B")
        write_fact(notepad, "NEW  ARK", "C")
        self.assertEqual(self.memory.FactNotepad(self.path).facts, {"New Ark": "C", "Newark": "B"})

    def test_conflicting_existing_aliases_require_an_exact_key(self):
        existing = {"Team Name": "Kim", "team name": "Lee"}
        self.path.write_text(json.dumps(existing), encoding="utf-8")
        original = self.path.read_bytes()
        notepad = self.memory.FactNotepad(self.path)
        with self.assertRaisesRegex(ValueError, "기존 항목 이름"):
            write_fact(notepad, "TEAM NAME", "Park")
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(write_fact(notepad, "Team Name", "Park"), ("Team Name", "Park"))
        self.assertEqual(notepad.facts, {"Team Name": "Park", "team name": "Lee"})

    def test_invalid_existing_shape_is_reported_without_changing_the_file(self):
        for content in ('{"기준 연도": 2026}', '["2026"]', '{"broken":'):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaises((ValueError, RuntimeError)):
                    self.memory.FactNotepad(self.path)
                self.assertEqual(self.path.read_text(encoding="utf-8"), content)

    def test_new_invalid_facts_report_the_field_and_leave_previous_facts_intact(self):
        notepad = self.memory.FactNotepad(self.path)
        original = self.path.read_bytes()
        facts = dict(notepad.facts)
        for key, value, message in (
            ("key", "2026", "항목 이름.*대상이나 속성"),
            ("기준 연도", "none", "내용.*none"),
            ("가" * 81, "사실", "항목 이름.*80"),
            ("항목", "가" * 301, "내용.*300"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                write_fact(notepad, key, value)
            self.assertEqual(notepad.facts, facts)
            self.assertEqual(self.path.read_bytes(), original)

    def test_failed_atomic_replacement_keeps_memory_and_disk_on_previous_facts(self):
        notepad = self.memory.FactNotepad(self.path)
        write_fact(notepad, "기준 연도", "2026")
        original = self.path.read_bytes()
        facts = dict(notepad.facts)
        with patch.object(self.memory, "replace_state_file", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                write_fact(notepad, "기준 연도", "2027")
        self.assertEqual(notepad.facts, facts)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.memory.FactNotepad(self.path).facts, facts)


if __name__ == "__main__":
    unittest.main()
