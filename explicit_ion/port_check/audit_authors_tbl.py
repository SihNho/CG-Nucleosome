"""Run port_check/param_audit.py with the authors' base-step table (BaseSteps.py) patched into OpenABC's DNA parser.
If the authors' LAMMPS lists were built from that table, the DNA r0/theta0/phi0 differences should shrink.
  python audit_authors_tbl.py <table openabc|authors> --ref ... --prot ... --dna ...
"""
import os, sys, re, runpy
W = os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT"))
which = sys.argv.pop(1)
if which == "authors":
    BS = f"{W}/ref/Explicit_Ion_Chromatin/Code/example_lammps_src/USER-3SPN2/utils/BaseSteps.py"
    ns = {}
    exec(compile(re.sub(r"^\s*print .*$", "", open(BS).read(), flags=re.M), BS, "exec"), ns)
    auth = {}
    for v in ns.values():
        if isinstance(v, list):
            for o in v:
                if hasattr(o, "twist"):
                    auth[o.stea + o.steb] = o
    from openabc.forcefields.parsers import DNA3SPN2Parser
    orig = DNA3SPN2Parser.parse_config_file
    def patched(self, *a, **k):
        orig(self, *a, **k)
        st = self.base_step_geometry
        for i, r in st.iterrows():
            o = auth[r["stea"] + r["steb"]]
            for c in ("twist", "roll", "tilt", "shift", "slide", "rise"):
                st.loc[i, c] = getattr(o, c)
        self.base_step_geometry = st
    DNA3SPN2Parser.parse_config_file = patched
    print("base-step table: authors' BaseSteps.py")
else:
    print("base-step table: OpenABC 3SPN2.conf")
sys.argv[0] = f"{W}/explicit_ion/port_check/param_audit.py"
runpy.run_path(sys.argv[0], run_name="__main__")
