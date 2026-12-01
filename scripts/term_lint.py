#!/usr/bin/env python3
"""Check text for labels that are no longer used (docs/TERMS.md).

  python scripts/term_lint.py FILE [FILE ...]     check files
  python scripts/term_lint.py -                    check stdin
Exit code 1 if any label from scripts/terms_banned.json is found. Each hit is printed with what to write instead.
Text inside backticks is skipped: folder names, file names and script arguments are identifiers, not terms.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    with open(os.path.join(HERE, "terms_banned.json"), encoding="utf-8") as f:
        return [(re.compile(d["pattern"]), d["use"]) for d in json.load(f)]


def strip_code(text):
    text = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", text)


def check(text, rules=None):
    """Return a list of (line number, found label, what to use instead)."""
    rules = rules or load()
    hits = []
    for i, line in enumerate(strip_code(text).split("\n"), 1):
        for rx, use in rules:
            for m in rx.finditer(line):
                hits.append((i, m.group(0), use))
    return hits


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    rules, bad = load(), 0
    for name in argv:
        text = sys.stdin.read() if name == "-" else open(name, encoding="utf-8", errors="replace").read()
        for line, found, use in check(text, rules):
            bad += 1
            print(f"{name}:{line}: '{found}' is not a term in docs/TERMS.md. Write: {use}")
    return 1 if bad else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
