"""Pin the OpenMM platform that OpenABC's fix_pdb uses for DNA template builds (CUDA standard, decided 2026-11-29).

Why: DNA3SPN2Parser.from_atomistic_pdb -> openabc.utils.fix_pdb -> PDBFixer.addMissingHydrogens ->
openmm.app.Modeller.addHydrogens creates an OpenMM Context with NO platform (modeller.py:1101). OpenMM then picks the
fastest platform it finds: CUDA single if a GPU is visible, CPU otherwise. Reading the positions back from a CUDA single
context rounds every heavy-atom coordinate to float32 (~3e-5 A at 450 A). So the same code built two different models
depending on GPU visibility. Production has always been built GPU-visible, so the standard is CUDA single, now explicit.
The hydrogens that PDBFixer minimizes on the GPU are dropped by aa_to_cg, and the inputs used so far have no missing
heavy atoms. So the CUDA template is just an IEEE float32 rounding, identical on any GPU: checked byte-for-byte on
RTX 3080 Ti and RTX 2070 Super.

Usage: call force_template_platform() before any DNA3SPN2Parser.from_atomistic_pdb / build_x3dna_template call.
Calling it again does nothing. template_platform_info() returns what was pinned, for setup.json / provenance.

Device: CG_TPL_DEVICE (default "0") is the CUDA DeviceIndex among the visible devices. Inside scripts/cgrun.sh only the
pinned GPU is visible, and it is always device 0. For native runs, pin the GPU with CUDA_VISIBLE_DEVICES. With more than
one GPU visible this refuses to run unless CG_TPL_DEVICE is set AND CUDA_DEVICE_ORDER=PCI_BUS_ID, since CUDA's default
FASTEST_FIRST numbering can differ from nvidia-smi's and land on someone else's GPU.
No visible GPU or no CUDA means an exception, never a silent CPU fallback. That includes scripts that only build a system
and evaluate it on CPU/Reference (gate a, port_check, validate_full): under the standard they need a GPU for the template.
"""
import os, subprocess

_INFO = None


def _visible_gpu_count():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:                       # "" hides every GPU
        return len([x for x in cvd.split(",") if x.strip()])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("cg_platform: cannot count GPUs (nvidia-smi failed); pin one with CUDA_VISIBLE_DEVICES")
    return len([l for l in out.splitlines() if l.startswith("GPU ")])


def _template_device():
    """DeviceIndex (among the visible devices) for the template build. Never chooses among several GPUs on its own."""
    n = _visible_gpu_count()
    if n == 0:
        raise RuntimeError("cg_platform: no visible GPU (CUDA_VISIBLE_DEVICES is empty or nvidia-smi lists none); "
                           "DNA template builds need CUDA (CUDA template standard)")
    dev = os.environ.get("CG_TPL_DEVICE")
    if n > 1:
        if not dev:
            raise RuntimeError(f"cg_platform: {n} GPUs visible and none pinned; set CUDA_VISIBLE_DEVICES (preferred) "
                               "or CG_TPL_DEVICE (never pick a GPU that may belong to someone else)")
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            # CUDA numbers devices FASTEST_FIRST by default, which can differ from nvidia-smi's index.
            raise RuntimeError(f"cg_platform: {n} GPUs visible and CG_TPL_DEVICE={dev}, but CUDA_DEVICE_ORDER is not "
                               "PCI_BUS_ID, so CUDA's device numbering may not match nvidia-smi; set "
                               "CUDA_DEVICE_ORDER=PCI_BUS_ID or pin one GPU with CUDA_VISIBLE_DEVICES")
    return dev or "0"


def force_template_platform():
    """Make OpenABC's fix_pdb run PDBFixer on CUDA, Precision single, DeviceIndex from _template_device(). Idempotent."""
    global _INFO
    if _INFO is not None:
        return _INFO
    import openmm as mm
    import pdbfixer
    import openabc.forcefields.parsers.dna_3spn2_parser as dna_parser
    dev = _template_device()
    plat = mm.Platform.getPlatformByName("CUDA")
    props = {"Precision": "single", "DeviceIndex": dev}
    # Probe now so a missing GPU fails here and not halfway through a build; it also gives the device name.
    probe = mm.System(); probe.addParticle(1.0)
    ctx = mm.Context(probe, mm.VerletIntegrator(0.001), plat, props)
    name = plat.getPropertyValue(ctx, "DeviceName"); prec = plat.getPropertyValue(ctx, "Precision")
    del ctx
    orig_fix_pdb = dna_parser.fix_pdb

    def fix_pdb_pinned(pdb_file):
        # PDBFixer passes a bare Platform (no properties) to its Contexts, so Precision/DeviceIndex go in as platform
        # defaults, set only for the duration of this call and then restored. Contexts elsewhere are unaffected.
        old = {k: plat.getPropertyDefaultValue(k) for k in props}
        orig_init = pdbfixer.PDBFixer.__init__

        def init(self, *a, platform=None, **k):
            orig_init(self, *a, platform=plat if platform is None else platform, **k)
        pdbfixer.PDBFixer.__init__ = init
        for k, v in props.items():
            plat.setPropertyDefaultValue(k, v)
        try:
            return orig_fix_pdb(pdb_file)
        finally:
            pdbfixer.PDBFixer.__init__ = orig_init
            for k, v in old.items():
                plat.setPropertyDefaultValue(k, v)

    dna_parser.fix_pdb = fix_pdb_pinned
    _INFO = dict(template_platform="CUDA", template_precision=prec, template_device_index=dev,
                 template_device_name=name)
    return _INFO


def template_platform_info():
    """What force_template_platform() pinned, or None if it was never called in this process."""
    return _INFO
