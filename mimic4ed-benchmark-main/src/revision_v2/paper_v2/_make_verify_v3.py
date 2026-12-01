"""One-off helper: derives verify_assets_v3.py from verify_assets_v2.py (text replacements; both files stay in the repository)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(HERE, "verify_assets_v2.py"), encoding="utf-8").read()


def rep(a, b, count=1):
    global s
    assert s.count(a) == count, (a[:90], s.count(a))
    s = s.replace(a, b)


rep('PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-rev"))',
    'PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))\n'
    'PROV3 = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")\n'
    'MACRO_FILES = ("rv_numbers", "rv3_numbers")\n\n\n'
    'def macro_text():\n'
    '    return "\\n".join(open(os.path.join(PAPER, m + ".tex"), encoding="utf-8").read() for m in MACRO_FILES)')
rep(r'''    defs = dict(re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}\{([^}]*)\}", open(os.path.join(paper, "rv_numbers.tex"), encoding="utf-8").read()))''',
    r'''    defs = dict(re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}\{([^}]*)\}", macro_text()))''')
rep(r'''    order = re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}\{([^}]*)\}", open(os.path.join(paper, "rv_numbers.tex"), encoding="utf-8").read())
    recs = json.load(open(os.path.join(prov_dir, "rv_numbers.json")))["records"]''',
    r'''    order = re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}\{([^}]*)\}", macro_text())
    recs = json.load(open(os.path.join(prov_dir, "rv_numbers.json")))["records"] + json.load(open(os.path.join(PROV3, "rv3_numbers.json")))["records"]''')
rep('    skip = {"rv_numbers.tex", "preamble.tex", "numfmt.tex"}', '    skip = {"rv_numbers.tex", "rv3_numbers.tex", "preamble.tex", "numfmt.tex"}')
rep('    for sidecar in sorted(glob.glob(os.path.join(PD.PROVENANCE_DIR, "*.json"))):',
    '    for sidecar in sorted(glob.glob(os.path.join(PD.PROVENANCE_DIR, "*.json")) + glob.glob(os.path.join(PROV3, "*.json"))):')
rep('        tex_path = os.path.join(PAPER, "rv_numbers.tex") if asset == "rv_numbers" else os.path.join(PAPER, "floats", asset + ".tex")',
    '        tex_path = os.path.join(PAPER, asset + ".tex") if asset in MACRO_FILES else os.path.join(PAPER, "floats", asset + ".tex")')
rep('if asset == "rv_numbers":', 'if asset in MACRO_FILES:', 2)
rep('''check(("{" + r["formatted"] + "}") in tex, f"rv_numbers.tex lacks external value {r['formatted']}")''',
    '''check(("{" + r["formatted"] + "}") in tex, f"{asset}.tex lacks external value {r['formatted']}")''')
rep(r'''    defined = set(re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}", open(os.path.join(PAPER, "rv_numbers.tex"), encoding="utf-8").read()))''',
    r'''    defined = set(re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}", macro_text()))''')
rep('    section_files = glob.glob(os.path.join(PAPER, "sections", "*.tex")) + glob.glob(os.path.join(PAPER, "extended", "sections", "*.tex"))',
    '    section_files = glob.glob(os.path.join(PAPER, "sections", "*.tex"))')
rep('[os.path.join(PAPER, "main.tex"), os.path.join(PAPER, "extended", "main.tex")]', '[os.path.join(PAPER, "main.tex"), os.path.join(PAPER, "supplement.tex")]')
rep('|60|240|1,?000|2,?000|10,?000|40,?000)$', '|60|240|80|5,?000|1\.0\.1|5\.5|01699|58581|1,?000|2,?000|10,?000|40,?000)$')
rep('"""\nIndependent re-verification of the revision manuscript assets.',
    '"""\nIndependent re-verification of the assets of the external-validation draft (paper-m2-ev): the checks of verify_assets_v2.py, with both macro files\n(rv_numbers.tex, rv3_numbers.tex) and both provenance folders; 80 (complement of the pre-specified 20% recalibration part), 5,000 (block boundary of the stream tables, fixed in p3_5_conformal.py) and 1.0.1 (MC-MED data version) and 5.5 (version of the Claude models named in the Acknowledgment; regression test test_verify_v3_allowlist.py, DEVIATIONS P2-69), and 01699 and 58581 (the IRB approval numbers of the source databases, BIDMC #2001P001699 as the tokenizer reads it and Stanford 58581; DEVIATIONS P2-71) are added to the allow-list.')
open(os.path.join(HERE, "verify_assets_v3.py"), "w", encoding="utf-8", newline="\n").write(s)
print("written verify_assets_v3.py")
