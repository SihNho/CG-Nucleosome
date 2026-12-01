#!/usr/bin/env python3
"""Claude Code hook that enforces docs/TERMS.md. One script for three events (the event comes in the JSON on stdin).

  SessionStart  prints a reminder, which the session reads as context.
  PreToolUse    (Bash) blocks `gh issue|pr ...` and `git commit` when the text contains a label that is no longer used.
  Stop          checks the session's last message; on a hit the session is told to rewrite it once.
With `--only "name1,name2"` the hook acts only when the session folder contains one of the names (for a user-level
install that must not touch other projects).
A block is exit code 2 with the reason on stderr. Any error inside this hook lets the action through (exit 0).
"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def report(hits, what):
    seen, lines = set(), []
    for _, found, use in hits:
        if found not in seen:
            seen.add(found)
            lines.append(f"  '{found}': write {use}")
    return (f"{what} uses labels that are not terms in docs/TERMS.md (CG-Nucleosome):\n" + "\n".join(lines[:12])
            + "\nRewrite with the registered terms or plain words. A new term goes into docs/TERMS.md first.")


def last_message(path):
    text = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") != "assistant":
                continue
            parts = [c.get("text", "") for c in d.get("message", {}).get("content", []) if isinstance(c, dict) and c.get("type") == "text"]
            if any(p.strip() for p in parts):
                text = "\n".join(parts)
    return text


def main():
    from term_lint import check
    d = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))   # tolerate a UTF-8 BOM (Windows PowerShell pipes)
    event = d.get("hook_event_name", "")
    if "--only" in sys.argv:        # user-level install: act only in sessions whose folder matches
        keys = [k.strip().lower() for k in sys.argv[sys.argv.index("--only") + 1].split(",") if k.strip()]
        cwd = (d.get("cwd") or os.getcwd()).replace("\\", "/").lower()
        if not any(k in cwd for k in keys):
            return 0
    if event == "SessionStart":
        print("Terms rule (CG-Nucleosome docs/TERMS.md): use only the terms registered there; write anything else in plain "
              "words; add a new term to that file before using it. Posts, commits and the final message are checked.")
        return 0
    if event == "PreToolUse":
        cmd = d.get("tool_input", {}).get("command", "") or ""
        if not re.search(r"\bgh(\.exe)?\"?\s+(issue|pr)\s+(create|comment|edit)\b|\bgit\b.*\bcommit\b", cmd):
            return 0
        text = cmd
        for m in re.finditer(r"(?:--body-file|-F)[ =]+(\"[^\"]+\"|'[^']+'|\S+)", cmd):
            p = m.group(1).strip("\"'")
            if os.path.isfile(p):
                text += "\n" + open(p, encoding="utf-8", errors="replace").read()
        hits = check(text)
        if hits:
            sys.stderr.write(report(hits, "This post or commit"))
            return 2
        return 0
    if event == "Stop":
        if d.get("stop_hook_active"):
            return 0
        path = d.get("transcript_path", "")
        hits = check(last_message(path)) if path and os.path.isfile(path) else []
        if hits:
            sys.stderr.write(report(hits, "Your last message"))
            return 2
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        code = 0
    sys.exit(code)
