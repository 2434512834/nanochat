"""Calculator regressions that also run on native Windows without Torch."""

import signal
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from nanochat.calculator import MAX_EXPRESSION_CHARS, use_calculator


class CalculatorTests(unittest.TestCase):
    def test_arithmetic_and_thousands_separators(self):
        for expression, expected in (
            (" (1,234,567 + 2,000) / 2 ", 618283.5),
            ("(-5 + +2) * 4", -12),
            ("1,000.25 - .25", 1000.0),
            ("7 // 2", 3),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(use_calculator(expression), expected)
        for expression in ("12,34 + 5", "1.234,567", "1,234,56", "1 ,234"):
            self.assertIsNone(use_calculator(expression))

    def test_string_commas_are_literal(self):
        self.assertEqual(use_calculator("'a,b'.count(',')"), 1)
        self.assertEqual(use_calculator('"你好,世界,你好".count("你好,")'), 1)
        self.assertEqual(use_calculator("'a,b'.count('')"), 4)
        self.assertIsNone(use_calculator("'a,b'.count(',', 1)"))

    def test_rejects_unsupported_or_over_budget_expressions(self):
        for expression in (
            "1 / 0", "2 ** 1000", " + ".join(["1"] * 200),
            "9" * 400, "1" * (MAX_EXPRESSION_CHARS + 1),
            "'text'.upper()", "[1, 2]", "True", "",
        ):
            with self.subTest(expression=expression[:80]):
                self.assertIsNone(use_calculator(expression))

    def test_runs_in_worker_threads(self):
        expressions = ["5,000 + 2", "'x,y,z'.count(',')", "1 / 0"] * 16
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(use_calculator, expressions)), [5002, 2, None] * 16)

    @unittest.skipUnless(hasattr(signal, "SIGALRM"), "SIGALRM is unavailable")
    def test_preserves_existing_signal_handler_and_timer(self):
        previous = signal.getsignal(signal.SIGALRM)
        timer = signal.getitimer(signal.ITIMER_REAL)
        handler = lambda *_: None
        try:
            signal.signal(signal.SIGALRM, handler)
            signal.setitimer(signal.ITIMER_REAL, 60, 7)
            before, interval = signal.getitimer(signal.ITIMER_REAL)
            started = time.monotonic()
            self.assertEqual(use_calculator("3 * 7"), 21)
            self.assertIsNone(use_calculator("3 / 0"))
            self.assertEqual(use_calculator("'a,b'.count(',')"), 1)
            self.assertIs(signal.getsignal(signal.SIGALRM), handler)
            after, after_interval = signal.getitimer(signal.ITIMER_REAL)
            self.assertEqual(after_interval, interval)
            self.assertLessEqual(after, before)
            self.assertGreaterEqual(after, before - (time.monotonic() - started) - 0.1)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            signal.setitimer(signal.ITIMER_REAL, *timer)
