"""Run port_check/param_audit.py with the OpenABC or the authors' base-step table (BaseSteps.py).
If the authors' LAMMPS lists were built from that table, the DNA r0/theta0/phi0 differences should shrink.
  python audit_authors_tbl.py <table openabc|authors> --ref ... --prot ... --dna ...
Since 2026-11-30 the table goes through the model option eim.build_system(base_steps=...) (model/base_steps.py),
the same path as production builds; before that this script patched OpenABC's parser itself (same table, same cells).
"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
which = sys.argv.pop(1)
assert which in ("openabc", "authors"), which
print("base-step table:", "authors' BaseSteps.py" if which == "authors" else "OpenABC 3SPN2.conf")
sys.argv[0] = os.path.join(HERE, "param_audit.py")
sys.argv += ["--base-steps", which]
runpy.run_path(sys.argv[0], run_name="__main__")
