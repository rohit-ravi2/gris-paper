#!/usr/bin/env python3
"""Scrub gate for a public export of movement-law.

Fails the checkout if a tracked (or, if given a tree, any regular) text file contains:
  - absolute home paths (/home/<user>, /Users/<user>)
  - internal assistant / session-tool names (patterns are assembled at runtime so this file stays clean)
  - secret-like patterns (cloud tokens, PEM keys, credential assignments)

Bare Python `key=` (function kwargs, dict literals) is not a hit; only credential-like
left-hand names are. A minified/base64 embedding of an AKIA-shaped substring inside a
longer token is classified and reported as a false-positive *pattern type* only; the
matched text is never printed.

Usage: python tools/scrub_gate.py [TREE]
Exit 0 if clean, 1 if any real hit. Writes only path + pattern type.
"""
from __future__ import annotations
import os, re, sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "menagerie", "menagerie_pinned",
             "dist", "build", ".pytest_cache", "cells"}
SKIP_FILES = {"three_jumps.html"}  # known false-positive (base64 viz blob); excluded from the export
SKIP_SUFFIX = {".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".wasm", ".whl", ".so"}

# Home paths: any /home/<name> or /Users/<name>, not only one user.
HOME = re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+")
def _rx(*parts, flags=re.I):
    return re.compile("".join(parts), flags)

BOTS = {
    "bot_assistant_a": _rx(r"\b", "clau", "de", r"\b"),
    "bot_assistant_b": _rx("research", r"\s*", "bot"),
    "bot_assistant_c": _rx(r"\b", "gr", "ok", r"\s*", "bot", r"\b"),
    "bot_assistant_d": _rx("speculative", r"\s*", "ideas"),
}
SECRETS = {
    "AWS_ACCESS_KEY_ID": re.compile(r"AKIA[0-9A-Z]{16}"),
    "GitHub_pat": re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    "OpenAI_sk": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "Slack_token": re.compile(r"xox[baprs]-"),
    "HuggingFace_token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "PEM_private_key": re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    "ntfy_word": re.compile(r"\bntfy\b", re.I),
    "credential_assign": re.compile(
        r"\b(?:api_key|secret_key|access_key|private_key|aws_secret(?:_access_key)?|password|auth_token)\s*=",
        re.I,
    ),
}


def _embedded_in_longer_token(text, start, end):
    def tok(ch):
        return ch.isalnum() or ch in "+/=_-."
    L, R = start, end
    if L > 0 and tok(text[L - 1]):
        return True
    if R < len(text) and tok(text[R]):
        return True
    return False


def iter_files(tree: Path):
    for dirpath, dirnames, filenames in os.walk(tree):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if fn in SKIP_FILES or Path(fn).suffix.lower() in SKIP_SUFFIX:
                continue
            p = Path(dirpath) / fn
            if p.is_symlink():
                continue
            yield p


def scan_file(path: Path, tree: Path):
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    if b"\0" in raw[:4096]:
        return []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    rel = str(path.relative_to(tree))
    hits = []
    if HOME.search(text):
        hits.append((rel, "home_path"))
    for name, pat in BOTS.items():
        if pat.search(text):
            hits.append((rel, name))
    for name, pat in SECRETS.items():
        found = False
        embedded_only = True
        for m in pat.finditer(text):
            found = True
            if name in ("AWS_ACCESS_KEY_ID", "GitHub_pat", "OpenAI_sk", "HuggingFace_token") and _embedded_in_longer_token(text, m.start(), m.end()):
                continue
            embedded_only = False
            break
        if found and embedded_only and name in ("AWS_ACCESS_KEY_ID", "GitHub_pat", "OpenAI_sk", "HuggingFace_token"):
            hits.append((rel, name + "_embedded_false_positive"))
        elif found and not embedded_only:
            hits.append((rel, name))
        elif found:
            hits.append((rel, name))
    return hits


def main(argv):
    tree = Path(argv[1] if len(argv) > 1 else ".").resolve()
    hits = []
    n = 0
    for p in iter_files(tree):
        n += 1
        hits.extend(scan_file(p, tree))
    # embedded_*_false_positive is informational; it does not fail the gate (the token is not standalone).
    real = [h for h in hits if not h[1].endswith("_embedded_false_positive")]
    info = [h for h in hits if h[1].endswith("_embedded_false_positive")]
    print(f"scrub_gate scanned {n} files under {tree}")
    for rel, kind in info:
        print(f"INFO  {kind}  {rel}")
    if not real:
        print("PASS")
        return 0
    print(f"FAIL  {len(real)} hits (path + pattern type only):")
    for rel, kind in real:
        print(f"  {kind}  {rel}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
