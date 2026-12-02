# Report rules

Rule (user, 2026-12-02): every report a session writes goes through `scripts/report_hook.py`. The hook shows these rules when a session starts writing a report file, and checks the file after every write. New formatting rules are added here first, and an automated check for them goes into the hook where one is possible.

A report file is a `.md` or `.html` file whose name contains `report` or `리포트`, or that sits in a folder named `report`. Write report files with the file tools (Write, Edit), not with shell commands, so that the hook sees them.

## Content

- Terms: only the terms in `docs/TERMS.md`; anything else in plain words.
- Guide lane results get no PASS/FAIL or other verdict. They are recorded as values and marked provisional. Criteria for any lane are agreed with the user before they are used.
- Facts and estimates are kept apart: say which numbers were read from files or logs and which were calculated or predicted.
- Write the report in the language the user asked in. Plain sentences: no dashes as connectors, no bold labels, no verdict wording.

## Figures and movies

- Structure stills and movies are rendered with ChimeraX in the style of `explicit_ion/analysis/chimerax/render_array.py`: white background, soft lighting, silhouettes, orthographic camera, histone cores as smooth surfaces, DNA as beads. Matplotlib scatter renders of structures are not used in reports. Their file names contain `_cx`.
- Plots of numbers are made with matplotlib. Series are told apart by colour, not by solid versus dashed lines.
- HTML reports make every figure open larger on click (snippet `explicit_ion/analysis/report_lightbox.html`).
- Every figure and movie a report points to exists at that path.

## Automated checks (scripts/report_hook.py)

After each write to a report file the hook reports, and the session fixes:

1. labels that are not terms (`scripts/term_lint.py`);
2. em or en dashes in the text (code and tables of numbers excluded);
3. links to figures or movies that do not exist;
4. structure renders (`still`, `movie`, `.mp4` in the name) without `_cx` in the name;
5. PASS/FAIL wording next to "guide lane";
6. an HTML report without the click-to-zoom snippet.
