"""
Readability report of a built manuscript PDF (R13 of the plan after the professor's review, 2026-12-01). Descriptive only: it checks nothing and gates nothing.
Usage: python readability_report.py main.pdf [--from-section "I. INTRODUCTION"] [--to-section "REFERENCES"]
Reports, for the body text between the two headings: words, sentences, mean and median sentence length, the share of sentences over 25 and over 35 words,
sentences with two or more parenthetical groups, passive-voice candidates (a form of 'be' + a word ending in -ed/-en), and numeric tokens per 100 words.
Sentences are split on '. ' after a lowercase letter or a closing bracket, so abbreviations such as 'Fig.' and 'et al.' are protected.
"""
import re
import statistics
import subprocess
import sys


def body_text(pdf, start, end):
    txt = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True, check=True).stdout
    txt = re.sub(r"-\n(?=[a-z])", "", txt)
    txt = re.sub(r"\s*\n\s*", " ", txt)
    i = txt.find(start)
    j = txt.rfind(end)
    return txt[i if i >= 0 else 0: j if j > i else len(txt)]


def sentences(t):
    t = re.sub(r"\b(Fig|Figs|Eq|Eqs|Sec|Tab|et al|vs|e\.g|i\.e|approx|No)\.", lambda m: m.group(0).replace(".", "<dot>"), t)
    parts = re.split(r"(?<=[a-z0-9\)\]%])\.\s+(?=[A-Z\[(])", t)
    return [p.replace("<dot>", ".").strip() for p in parts if len(p.split()) >= 4]


def main():
    a = sys.argv[1:]
    pdf = a[0]
    start = a[a.index("--from-section") + 1] if "--from-section" in a else "INTRODUCTION"
    end = a[a.index("--to-section") + 1] if "--to-section" in a else "REFERENCES"
    t = body_text(pdf, start, end)
    s = sentences(t)
    n = [len(x.split()) for x in s]
    words = sum(n)
    passive = sum(len(re.findall(r"\b(?:is|are|was|were|been|being|be)\s+(?:\w+ly\s+)?\w+(?:ed|en)\b", x)) for x in s)
    nums = len(re.findall(r"(?<![A-Za-z])\d[\d,.]*%?", t))
    print(f"words {words}  sentences {len(s)}  mean {statistics.mean(n):.1f}  median {statistics.median(n):.0f}  max {max(n)}")
    print(f"sentences over 25 words: {sum(x > 25 for x in n)} ({100 * sum(x > 25 for x in n) / len(n):.0f}%)   over 35 words: {sum(x > 35 for x in n)} ({100 * sum(x > 35 for x in n) / len(n):.0f}%)")
    print(f"sentences with 2 or more parenthetical groups: {sum(len(re.findall(r'\(', x)) >= 2 for x in s)}")
    print(f"passive-voice candidates: {passive} ({100 * passive / len(s):.0f} per 100 sentences)")
    print(f"numeric tokens per 100 words: {100 * nums / words:.1f}")
    if "--list-long" in a:
        for x in sorted(s, key=lambda q: -len(q.split()))[:10]:
            print(f"  [{len(x.split())}] {x[:160]}...")


if __name__ == "__main__":
    main()
