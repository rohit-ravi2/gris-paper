"""Rohit 2026-11-21: the coded judge and the prereg text agree, fixed in writing before any run. Each bar in judge.BARS is quoted verbatim in
its prereg between <!-- BAR name --> and <!-- /BAR -->; one character of difference, a missing quote or a quote of an unknown bar fails."""
import glob, importlib.util, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")
spec = importlib.util.spec_from_file_location("judge_bars", os.path.join(WIDE, "judge.py")); J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
BLOCK = re.compile(r"<!-- BAR (\S+) -->\n(.*?)\n<!-- /BAR -->", re.S)


def quotes():
    out = {}
    for p in sorted(glob.glob(os.path.join(WIDE, "*PREREG*.md"))):
        for name, text in BLOCK.findall(open(p).read()): out.setdefault(name, []).append((os.path.basename(p), text))
    return out


def test_every_bar_is_quoted_verbatim():
    q = quotes()
    for name, text in J.BARS.items():
        assert name in q, f"bar {name} has no quote in any prereg"
        for f, t in q[name]: assert t == text, f"{f}: bar {name} differs from judge.BARS[{name!r}]"


def test_no_quote_of_an_unknown_bar():
    assert set(quotes()) <= set(J.BARS)


def test_block_parser():
    assert BLOCK.findall("x\n<!-- BAR a -->\nline 1\nline 2\n<!-- /BAR -->\n") == [("a", "line 1\nline 2")]
