#!/usr/bin/env python3
"""Claude Code hook for reports (docs/REPORT_RULES.md). One script, two events (from the JSON on stdin).

  PreToolUse  (Write|Edit) on a report file: the first time in a session, the rules in docs/REPORT_RULES.md are added
              to the session's context. The write goes ahead.
  PostToolUse (Write|Edit) on a report file: the file is checked; findings go back to the session as a block reason,
              so the session has to deal with them before it moves on.
A report file is a .md or .html file whose name contains "report" or "리포트", or that sits in a folder named "report".
With `--only "name1,name2"` the hook acts only when the session folder or the file path contains one of the names.
Any error inside this hook lets the action through (exit 0).
"""
import json, os, re, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(HERE, "..", "docs", "REPORT_RULES.md")
sys.path.insert(0, HERE)


def is_report(path):
    p = path.replace("\\", "/")
    base = os.path.basename(p).lower()
    if not base.endswith((".md", ".html")) or "/.claude/" in p.lower():
        return False
    return bool(re.search(r"report|리포트", base)) or "/report/" in p.lower()


def strip_code(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"<(script|style|pre|code)\b.*?</\1>", "", text, flags=re.S | re.I)
    return re.sub(r"`[^`\n]*`", "", text)


def checks(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    prose = strip_code(text)
    out = []
    try:
        from term_lint import check
        seen = set()
        for line, found, use in check(text):
            if found not in seen:
                seen.add(found); out.append(f"line {line}: '{found}' is not a term; write {use}")
    except Exception:
        pass
    for i, line in enumerate(prose.split("\n"), 1):
        if re.search(r"[–—]|\s--\s", line) and not re.match(r"\s*\|", line):
            out.append(f"line {i}: dash used as a connector; use a period, comma, colon or parentheses")
    d = os.path.dirname(os.path.abspath(path))
    refs = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", text) + re.findall(r"\]\(([^)\s]+\.(?:mp4|webm|gif))\)", text)
    refs += re.findall(r"<(?:img|video|source)\b[^>]*\bsrc=[\"']([^\"']+)", text, flags=re.I)
    for r in dict.fromkeys(refs):
        if re.match(r"(https?:|data:)", r):
            continue
        f = os.path.normpath(os.path.join(d, r.split("#")[0]))
        name = os.path.basename(f).lower()
        if not os.path.exists(f):
            out.append(f"missing figure or movie: {r}")
        if re.search(r"still|movie|\.mp4$|\.webm$", name) and "_cx" not in name:
            out.append(f"{r}: structure render without '_cx' in the name; render it with ChimeraX "
                       "(style of explicit_ion/analysis/chimerax/render_array.py)")
    for i, line in enumerate(prose.split("\n"), 1):
        if re.search(r"guide lane|가이드", line, re.I) and re.search(r"\b(PASS|FAIL)(ED)?\b|통과|실패", line) \
                and not re.search(r"(매기지 않|no (PASS|FAIL)|PASS/FAIL (없|을 매기))", line):
            out.append(f"line {i}: verdict wording next to the guide lane; guide results are values only")
    if path.lower().endswith(".html") and 'id="lbstage"' not in text and "lightbox" not in text.lower():
        out.append("HTML report without the click-to-zoom snippet (explicit_ion/analysis/report_lightbox.html)")
    return out


def main():
    d = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
    event = d.get("hook_event_name", "")
    path = (d.get("tool_input") or {}).get("file_path", "") or ""
    if not path or not is_report(path):
        return 0
    if "--only" in sys.argv:
        keys = [k.strip().lower() for k in sys.argv[sys.argv.index("--only") + 1].split(",") if k.strip()]
        where = ((d.get("cwd") or os.getcwd()) + "|" + path).replace("\\", "/").lower()
        if not any(k in where for k in keys):
            return 0
    if event == "PreToolUse":
        state = os.path.join(tempfile.gettempdir(), f"report_hook_{d.get('session_id', 'x')}.flag")
        if os.path.exists(state):
            return 0
        open(state, "w").write(path)
        rules = open(RULES, encoding="utf-8").read()
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext":
              "You are writing a report. Follow docs/REPORT_RULES.md (CG-Nucleosome):\n\n" + rules}}))
        return 0
    if event == "PostToolUse" and os.path.isfile(path):
        found = checks(path)
        if found:
            print(json.dumps({"decision": "block", "reason":
                  f"Report check (docs/REPORT_RULES.md) on {os.path.basename(path)}:\n- " + "\n- ".join(found[:25])
                  + "\nFix these in the report, or tell the user why one does not apply."}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)
