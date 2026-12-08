"""Regression test for the reviewer mode of verify_assets_v3.py (added 2026-12-08, DEVIATIONS P2-111).

The reviewer mode lets the verifier run on the public repository, which withholds the MC-MED evidence (ph3_*.json) and the
main-manuscript sources. The test runs the real main() of verify_assets_v3.py (not a copy) on temporary copies of the evidence
folder and of the manuscript folder, and shows that
  - without --reviewer nothing changed: the full tree passes, and a tree without the ph3 files still does not pass;
  - with --reviewer on the full tree the result is identical (nothing skipped, same number of records replayed);
  - with --reviewer on the public layout the run passes and says it is partial, naming every skipped file;
  - with --reviewer every other failure is still caught: a missing or changed non-ph3 evidence file, a present ph3 file that
    differs from the manifest, and a changed printed value of a record whose ph3 source is withheld;
  - the skip pattern matches only flat ph3_*.json names.

Run from this folder:  python -m unittest test_verify_v3_reviewer -v
"""
import contextlib
import glob
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_data_v2 as PD  # noqa: E402
import verify_assets_v3 as V  # noqa: E402

REAL_EVIDENCE = PD.EVIDENCE_DIR
REAL_PAPER = V.PAPER
MAIN_SOURCES = ["main.tex"] + [os.path.join("sections", s) for s in
                               ("00_abstract.tex", "01_introduction.tex", "02_related_work.tex", "03_methods.tex",
                                "04_results.tex", "05_discussion.tex", "06_conclusion.tex")]
_MAN = json.load(open(os.path.join(REAL_EVIDENCE, "MANIFEST.json")))
# the full (private) tree holds the MC-MED evidence and the main-manuscript sources; the public repository does not,
# so the three tests that need them are skipped there and every other test runs on both
FULL = all(os.path.exists(os.path.join(REAL_EVIDENCE, n)) for n in _MAN["files"] if n.startswith("ph3_")) \
    and os.path.exists(os.path.join(REAL_PAPER, "main.tex"))
NEEDS_FULL = unittest.skipUnless(FULL, "needs the withheld MC-MED evidence and main-manuscript sources (private tree only)")


def run(argv, evidence=None, paper=None):
    """Run the real verifier in-process; return (exit code, printed output). A crash on a missing file returns 'crash'."""
    old = (PD.EVIDENCE_DIR, PD.pdm.RESULTS_DIR, V.PAPER)
    PD.EVIDENCE_DIR = PD.pdm.RESULTS_DIR = evidence or REAL_EVIDENCE
    V.PAPER = paper or REAL_PAPER
    V.fails.clear()
    PD.pdm._CSV_CACHE.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            try:
                V.main(argv)
                code = 0
            except SystemExit as e:
                code = e.code
            except FileNotFoundError:
                code = "crash"
    finally:
        PD.EVIDENCE_DIR, PD.pdm.RESULTS_DIR, V.PAPER = old
    return code, buf.getvalue()


def records_replayed(out):
    line = [ln for ln in out.splitlines() if ln.startswith("records replayed:")][0]
    return int(line.split(":")[1].split(";")[0])


class ReviewerMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="verify_v3_reviewer_")
        cls.ph3 = sorted(n for n in _MAN["files"] if n.startswith("ph3_"))
        assert cls.ph3, "no ph3 files in the manifest"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def evidence(self, drop=(), tamper=()):
        d = tempfile.mkdtemp(dir=self.tmp)
        ev = os.path.join(d, "evidence")
        shutil.copytree(REAL_EVIDENCE, ev)
        for n in drop:
            if os.path.exists(os.path.join(ev, n)):
                os.remove(os.path.join(ev, n))
        for n in tamper:
            with open(os.path.join(ev, n), "ab") as f:
                f.write(b" ")
        return ev

    def paper(self, public=True, edit=None):
        d = os.path.join(tempfile.mkdtemp(dir=self.tmp), "paper-m2-ev")
        os.makedirs(d)
        for f in glob.glob(os.path.join(REAL_PAPER, "*.tex")):
            shutil.copy(f, d)
        for sub in ("floats", "floats_sup", "sections"):
            shutil.copytree(os.path.join(REAL_PAPER, sub), os.path.join(d, sub))
        if public:
            for s in MAIN_SOURCES:
                if os.path.exists(os.path.join(d, s)):
                    os.remove(os.path.join(d, s))
        if edit:
            edit(d)
        return d

    # default mode is unchanged
    @NEEDS_FULL
    def test_default_full_tree_passes(self):
        code, out = run([])
        self.assertEqual(code, 0, out[-600:])
        self.assertNotIn("reviewer mode", out)

    def test_default_still_fails_without_ph3(self):
        code, _ = run([], evidence=self.evidence(drop=self.ph3))
        self.assertNotEqual(code, 0)

    # reviewer mode on the full tree skips nothing
    @NEEDS_FULL
    def test_reviewer_full_tree_identical(self):
        c0, o0 = run([])
        c1, o1 = run(["--reviewer"])
        self.assertEqual((c0, c1), (0, 0))
        self.assertEqual(records_replayed(o0), records_replayed(o1))
        self.assertNotIn("partial", o1)

    # reviewer mode on the public layout passes and says what it skipped
    def test_reviewer_public_layout_passes_partial(self):
        code, out = run(["--reviewer"], evidence=self.evidence(drop=self.ph3), paper=self.paper())
        self.assertEqual(code, 0, out[-800:])
        self.assertIn("partial, reviewer mode", out)
        self.assertIn(f"{len(self.ph3)} MC-MED evidence files withheld", out)
        for n in self.ph3:
            self.assertIn(n, out)
        self.assertIn("submitted-support check: skipped", out)

    # reviewer mode still catches everything else
    def test_reviewer_fails_on_missing_non_ph3_file(self):
        other = sorted(n for n in os.listdir(REAL_EVIDENCE) if n.startswith("ph2_"))[0]
        code, _ = run(["--reviewer"], evidence=self.evidence(drop=self.ph3 + [other]), paper=self.paper())
        self.assertNotEqual(code, 0)

    def test_reviewer_fails_on_changed_non_ph3_file(self):
        other = sorted(n for n in os.listdir(REAL_EVIDENCE) if n.startswith("ph2_"))[0]
        code, out = run(["--reviewer"], evidence=self.evidence(drop=self.ph3, tamper=[other]), paper=self.paper())
        self.assertEqual(code, 1)
        self.assertIn(f"evidence file changed or missing: {other}", out)

    @NEEDS_FULL
    def test_reviewer_fails_on_changed_present_ph3_file(self):
        code, out = run(["--reviewer"], evidence=self.evidence(tamper=[self.ph3[0]]), paper=self.paper())
        self.assertEqual(code, 1)
        self.assertIn(f"evidence file changed or missing: {self.ph3[0]}", out)

    def test_reviewer_still_checks_printed_values_of_skipped_records(self):
        recs = json.load(open(os.path.join(V.PROV3, "rv3_numbers.json")))["records"]
        macro = open(os.path.join(REAL_PAPER, "rv3_numbers.tex"), encoding="utf-8").read()
        target = next(r["formatted"] for r in recs if r.get("artifact", "").startswith("ph3_") and r["kind"] == "value"
                      and macro.count("{" + r["formatted"] + "}") == 1)

        def edit(d):
            p = os.path.join(d, "rv3_numbers.tex")
            t = open(p, encoding="utf-8").read()
            open(p, "w", encoding="utf-8").write(t.replace("{" + target + "}", "{" + target + "9}"))

        code, out = run(["--reviewer"], evidence=self.evidence(drop=self.ph3), paper=self.paper(edit=edit))
        self.assertEqual(code, 1)
        self.assertIn(f"lacks value {target}", out)

    def test_skip_pattern_is_narrow(self):
        for n in ("ph3_metrics.json", "ph3_hy_refit_H.json"):
            self.assertIsNotNone(V.WITHHELD_EVIDENCE.fullmatch(n), n)
        for n in ("ph2_news2.json", "ph3_metrics.json.bak", "sub/ph3_metrics.json", "../ph3_metrics.json",
                  "xph3_metrics.json", "PH3_metrics.json", "ph3_.json", "MANIFEST.json", "ph3_metrics.csv"):
            self.assertIsNone(V.WITHHELD_EVIDENCE.fullmatch(n), n)

    def test_withheld_is_false_outside_reviewer_mode(self):
        V.REVIEWER = False
        self.assertFalse(V.withheld("ph3_does_not_exist.json"))


if __name__ == "__main__":
    unittest.main()
