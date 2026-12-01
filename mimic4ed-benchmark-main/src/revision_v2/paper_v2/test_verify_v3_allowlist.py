"""Regression test for the typed-number allow-list of verify_assets_v3.py (added 2026-11-20 with the entry '5.5').

5.5 is the version of the Claude models named in the Acknowledgment (a version, not a result). The test reads the allow-list regular expression from the source of
verify_assets_v3.py itself (so it tests the real check, not a copy) and shows that
  - the new entry and the older version entries pass (5.5, 1.0.1, 2.2, 3.1);
  - values that look like results are still flagged: numbers that only contain 5.5 as a part, other decimals, and a reported AUROC or percentage.

Run from this folder:  python -m unittest test_verify_v3_allowlist -v
"""
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def load_allow():
    src = open(os.path.join(HERE, "verify_assets_v3.py"), encoding="utf-8").read()
    m = re.search(r"allow = re\.compile\(r\"(.*?)\"\)", src)
    assert m, "allow-list not found in verify_assets_v3.py"
    return re.compile(m.group(1))


class AllowList(unittest.TestCase):
    def test_version_entries_pass(self):
        allow = load_allow()
        for tok in ("5.5", "1.0.1", "2.2", "3.1"):
            self.assertTrue(allow.match(tok), tok)

    def test_result_like_numbers_are_still_flagged(self):
        allow = load_allow()
        for tok in ("0.912", "0.55", "55", "15.5", "5.55", "5.6", "4.5", "0.905", "12.5", "0.065", "110,395", "77,449"):
            self.assertFalse(allow.match(tok), tok)

    def test_irb_numbers_pass_exactly(self):
        # added 2026-11-23 (DEVIATIONS P2-71): IRB approval numbers of the source databases, as the tokenizer splits them
        # (BIDMC '2001P001699' gives '2001', already allowed as a year, and '01699'; Stanford '58581').
        allow = load_allow()
        for tok in ("01699", "58581", "2001"):
            self.assertTrue(allow.match(tok), tok)

    def test_near_misses_of_irb_numbers_are_still_flagged(self):
        allow = load_allow()
        for tok in ("1699", "001699", "016990", "5858", "58582", "585810", "0.58581", "58,581", "01698"):
            self.assertFalse(allow.match(tok), tok)

    def test_check_still_flags_irb_numbers_if_removed(self):
        # the real tokenizer on the edited Methods line yields exactly these tokens, so nothing else is exempted
        src = open(os.path.join(HERE, "verify_assets_v3.py"), encoding="utf-8").read()
        tok_re = re.search(r're\.findall\(r"(\(\?<!\[A-Za-z\\\\\{\]\)[^"]*)", s\)', src)
        self.assertIsNotNone(tok_re, "tokenizer pattern not found in verify_assets_v3.py")
        toks = re.findall(tok_re.group(1), "waiver of informed consent (IRB \\#2001P001699); Board (IRB 58581).")
        self.assertEqual(sorted(toks), ["01699", "2001", "58581"])

    def test_the_check_is_unchanged_otherwise(self):
        # tokens that were accepted before the change are still accepted
        allow = load_allow()
        for tok in ("0.05", "0.10", "0.89", "0.90", "2026", "60", "240", "80", "5,000", "1,000", "10,000", "42"):
            self.assertTrue(allow.match(tok), tok)


if __name__ == "__main__":
    unittest.main()
