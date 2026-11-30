"""Base-step geometry table for the x3dna B-DNA templates of the 3SPN.2 DNA model.

  openabc : OpenABC's 3SPN2.conf "Base Step Geometry" (the default; every build before 2026-11-30 used it)
  authors : the authors' 3SPN.2C tool table, ref/Explicit_Ion_Chromatin/.../USER-3SPN2/utils/BaseSteps.py
            (Lin & Zhang code). Gate b shows that only this table reproduces the authors' LAMMPS r0/theta0/phi0
            lists (DNA rows ~1e-5 A vs 5e-3 A with the OpenABC table).

The table enters the model only through DNA3SPN2Parser.build_x3dna_template (twist, roll, tilt, shift, slide, rise
per base step): it sets the template, and the template sets the DNA equilibrium bond lengths, angles and dihedrals.
Force constants and all other 3SPN2.conf sections are the same for both choices.

A CG template read from a file (flex_model dna specs with "template") carries whichever table built it; this module
cannot change it. Callers must say which table built such a file.

Usage:
    import base_steps
    with base_steps.use("authors"):          # every DNA3SPN2Parser.parse_config_file inside gets the authors' table
        dna = DNA3SPN2Parser.from_atomistic_pdb(..., temp_from_x3dna=True)
    base_steps.apply(parser, "authors")       # or patch one parser that has already parsed the config
"""
import os, re, hashlib, contextlib

MODES = ("openabc", "authors")
COLS = ("twist", "roll", "tilt", "shift", "slide", "rise")
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
AUTHORS_FILE = os.path.join(REPO, "ref", "Explicit_Ion_Chromatin", "Code", "example_lammps_src", "USER-3SPN2",
                            "utils", "BaseSteps.py")
_cache = {}


def check(mode):
    if mode not in MODES:
        raise ValueError(f"base_steps must be one of {MODES}, got {mode!r}")
    return mode


def authors_table(path=AUTHORS_FILE):
    """{step 'AT', ...: {twist, roll, tilt, shift, slide, rise}} from the authors' BaseSteps.py (16 steps).
    The file is Python 2 (print statements); those lines are dropped before it is executed."""
    if path not in _cache:
        ns = {}
        src = re.sub(r"^\s*print .*$", "", open(path).read(), flags=re.M)
        exec(compile(src, path, "exec"), ns)
        tab = {}
        for v in ns.values():
            if isinstance(v, list):
                for o in v:
                    if hasattr(o, "twist"):
                        tab[o.stea + o.steb] = {c: float(getattr(o, c)) for c in COLS}
        if len(tab) != 16:
            raise RuntimeError(f"{path}: expected 16 base steps, found {len(tab)}")
        _cache[path] = tab
    return _cache[path]


def source(mode):
    """What to record in a run's metadata for this choice."""
    check(mode)
    if mode == "openabc":
        return dict(base_steps="openabc", base_steps_file="openabc 3SPN2.conf")
    return dict(base_steps="authors", base_steps_file=os.path.relpath(AUTHORS_FILE, REPO).replace(os.sep, "/"),
                base_steps_sha256=hashlib.sha256(open(AUTHORS_FILE, "rb").read()).hexdigest())


def apply(parser, mode):
    """Set parser.base_step_geometry to the chosen table (after parse_config_file).
    Returns the changed cells [(step, column, old, new)] with |old - new| > 1e-6; [] for "openabc"."""
    if check(mode) == "openabc":
        return []
    auth = authors_table()
    st = parser.base_step_geometry
    changed = []
    for i, r in st.iterrows():
        k = r["stea"] + r["steb"]
        for c in COLS:
            if abs(float(r[c]) - auth[k][c]) > 1e-6:
                changed.append((k, c, float(r[c]), auth[k][c]))
            st.loc[i, c] = auth[k][c]
    parser.base_step_geometry = st
    return changed


@contextlib.contextmanager
def use(mode):
    """Inside the block, DNA3SPN2Parser.parse_config_file applies the chosen table (also when OpenABC calls it from
    from_atomistic_pdb or parse_mol). "openabc" leaves the parser untouched."""
    from openabc.forcefields.parsers import DNA3SPN2Parser
    if check(mode) == "openabc":
        yield
        return
    orig = DNA3SPN2Parser.parse_config_file

    def patched(self, *a, **k):
        orig(self, *a, **k)
        apply(self, mode)
    DNA3SPN2Parser.parse_config_file = patched
    try:
        yield
    finally:
        DNA3SPN2Parser.parse_config_file = orig
