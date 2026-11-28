"""Record what a machine (or one run) used, for comparing PCs and tracking down errors.
Read-only: changes no settings and runs no simulation.

  python provenance.py <outdir> [code_dir ...]

Writes into <outdir>:
  provenance.json    host, OS, GPUs and driver, python and package versions, OpenMM platforms,
                     sha256 (first 12 hex) of every .py/.sh/.json/.pdb/.par/.in/.txt file in the code dirs
  conda_explicit.txt `conda list --explicit` of the active env (exact package builds)
  pip_freeze.txt     `pip freeze`
Default code dirs: the folder this file is in, plus ../stage2/inputs if it exists.
"""
import sys, os, json, hashlib, platform, socket, subprocess, time


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def code_hashes(dirs):
    out = {}
    for d in dirs:
        d = os.path.abspath(d)
        for root, _, files in os.walk(d):
            if "__pycache__" in root:
                continue
            for n in sorted(files):
                if n.rsplit(".", 1)[-1] in ("py", "sh", "json", "pdb", "par", "in", "txt", "seq", "conf"):
                    p = os.path.join(root, n)
                    out[os.path.relpath(p, os.path.dirname(d))] = sha(p)
    return out


def versions():
    v = {"python": sys.version.split()[0]}
    for m in ("openmm", "openabc", "numpy", "pandas", "scipy", "mdtraj", "MDAnalysis"):
        try:
            mod = __import__(m)
            v[m] = getattr(mod, "__version__", "?")
        except Exception:
            v[m] = None
    try:
        import openmm as mm
        v["openmm_git"] = mm.version.git_revision
        plats = {}
        for i in range(mm.Platform.getNumPlatforms()):
            p = mm.Platform.getPlatform(i)
            plats[p.getName()] = p.getSpeed()
        v["openmm_platforms"] = plats
        v["openmm_plugin_load_failures"] = list(mm.Platform.getPluginLoadFailures())
    except Exception as e:
        v["openmm_platforms"] = f"error: {e}"
    return v


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = sys.argv[2:] or [here] + [d for d in [os.path.join(here, "..", "stage2", "inputs")] if os.path.isdir(d)]
    os.makedirs(out, exist_ok=True)
    smi = "nvidia-smi" if os.system("command -v nvidia-smi >/dev/null 2>&1") == 0 else "/usr/lib/wsl/lib/nvidia-smi"
    rec = dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S"),
        host=socket.gethostname(),
        os=platform.platform(),
        wsl=os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop") or "microsoft" in platform.release().lower(),
        cpu=sh(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]).strip(),
        n_cpu=os.cpu_count(),
        gpus=sh([smi, "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"]).splitlines(),
        cuda_by_driver=sh(["bash", "-c", f"{smi} | grep -o 'CUDA Version: [0-9.]*'"]),
        conda_env=os.environ.get("CONDA_DEFAULT_ENV") or os.path.basename(sys.prefix),
        python_exe=sys.executable,
        versions=versions(),
        x3dna=sh(["bash", "-c", "command -v x3dna-dssr fiber find_pair 2>/dev/null | head -3"]) or None,
        code_dirs=[os.path.abspath(d) for d in dirs],
        code_sha=code_hashes(dirs),
    )
    json.dump(rec, open(os.path.join(out, "provenance.json"), "w"), indent=1)
    conda = os.path.join(os.path.dirname(os.path.dirname(sys.prefix)), "bin", "conda")
    conda = conda if os.path.exists(conda) else "conda"
    open(os.path.join(out, "conda_explicit.txt"), "w").write(sh([conda, "list", "-p", sys.prefix, "--explicit"]) + "\n")
    open(os.path.join(out, "pip_freeze.txt"), "w").write(sh([sys.executable, "-m", "pip", "freeze"]) + "\n")
    print(f"wrote {out}: {len(rec['code_sha'])} files hashed, GPUs {rec['gpus']}")


if __name__ == "__main__":
    main()
