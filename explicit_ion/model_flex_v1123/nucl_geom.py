"""Index sets and per-frame observables for a flexible mononucleosome (one octamer + one duplex, optional ions)."""
import numpy as np
from scipy.spatial import cKDTree

TAIL_NAMES = ["H3a", "H4a", "H2Aa_N", "H2Aa_C", "H2Ba", "H3b", "H4b", "H2Ab_N", "H2Ab_C", "H2Bb"]


class NuclIndex:
    def __init__(self, atoms, tail, n_end_bp=2):
        """atoms: model.atoms (one octamer of 974 CA first, or none for bare DNA, then one duplex); tail: mask (974)."""
        a = atoms.reset_index(drop=True)
        npro = int((a["name"] == "CA").sum()); assert npro in (0, 974), npro
        self.prot = np.arange(npro)
        ch = a.loc[:npro - 1, "chainID"].to_numpy()
        self.core = self.prot[~tail[:npro]] if npro else self.prot
        self.sub = {s: self.core[np.isin(ch[self.core], list(c))] for s, c in
                    (("T", "ABEF"), ("D1", "CD"), ("D2", "GH"))}
        # tails: contiguous tail segments per chain; H2A has N and C tails
        self.tails = {}
        names = iter(TAIL_NAMES)
        for c in ("ABCDEFGH" if npro else ""):
            idx = self.prot[(ch == c) & tail]
            if len(idx) == 0:
                continue
            seg = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for s in seg:
                self.tails[next(names)] = s
        dna = a.index[a["name"] != "CA"].to_numpy()
        dch = a.loc[dna, "chainID"].to_numpy()
        c1, c2 = list(dict.fromkeys(dch))
        self.s1 = [dna[(dch == c1) & (a.loc[dna, "resSeq"].to_numpy() == r)] for r in dict.fromkeys(a.loc[dna[dch == c1], "resSeq"])]
        self.s2 = [dna[(dch == c2) & (a.loc[dna, "resSeq"].to_numpy() == r)] for r in dict.fromkeys(a.loc[dna[dch == c2], "resSeq"])]
        self.nbp = len(self.s1); assert len(self.s2) == self.nbp
        # base pair i = strand-1 nucleotide i + strand-2 nucleotide nbp-1-i
        self.bp_sites = [np.concatenate([self.s1[i], self.s2[self.nbp - 1 - i]]) for i in range(self.nbp)]
        self.site_bp = np.full(len(a), -1)
        for i, s in enumerate(self.bp_sites):
            self.site_bp[s] = i
        self.dna = dna
        self.end1 = np.concatenate(self.bp_sites[:n_end_bp])
        self.end2 = np.concatenate(self.bp_sites[-n_end_bp:])

    def bound_bp(self, x, cutoff=1.0):
        """Boolean per bp: any site of the bp within cutoff (nm) of a core CA."""
        if len(self.core) == 0:
            return np.zeros(self.nbp, bool)
        t = cKDTree(x[self.core])
        d, _ = t.query(x[self.dna], distance_upper_bound=cutoff)
        hit = np.zeros(self.nbp, bool)
        hit[np.unique(self.site_bp[self.dna[d <= cutoff]])] = True
        return hit

    def dimer_distances(self, x):
        if len(self.core) == 0:
            return float("nan"), float("nan")
        cT = x[self.sub["T"]].mean(0)
        return np.linalg.norm(x[self.sub["D1"]].mean(0) - cT), np.linalg.norm(x[self.sub["D2"]].mean(0) - cT)

    def tail_partners(self, x, bound, cutoff=0.8):
        """Per tail: fraction of tail residues whose nearest partner within cutoff is
        bound (wrapped) DNA / unbound DNA / core histone / none."""
        dna_t = cKDTree(x[self.dna]); core_t = cKDTree(x[self.core])
        out = {}
        for nm, idx in self.tails.items():
            dd, jd = dna_t.query(x[idx]); dc, _ = core_t.query(x[idx])
            bp = self.site_bp[self.dna[jd]]
            k = np.full(len(idx), 3)                          # 3 none
            near_dna = (dd <= cutoff) & (dd <= dc)
            k[near_dna & bound[bp]] = 0                       # wrapped DNA
            k[near_dna & ~bound[bp]] = 1                      # free / unwrapped DNA
            k[(dc <= cutoff) & ~near_dna] = 2                 # core histone
            out[nm] = np.bincount(k, minlength=4) / len(idx)
        return out


def fill_gaps(bound, maxgap=8):
    """Wrapped mask: bound bp plus gaps of <= maxgap bp between bound bp (the 1 nm CA criterion misses bp whose
    minor/major groove faces away from the core; on the 1KX5 crystal the raw count is 96 of 147, the filled 143)."""
    w = np.where(bound)[0]
    out = bound.copy()
    for a, b in zip(w[:-1], w[1:]):
        if 1 < b - a <= maxgap + 1:
            out[a:b] = True
    return out


def wrapped_summary(bound, win=10, min_hits=3):
    """Unwrapping proceeds from the DNA ends, so the wrapped region is taken as the span between the outermost
    supported contacts: first / last bp whose +-win/2 window holds >= min_hits bound bp (ignores stray contacts of
    free DNA). Returns n bound (raw), n wrapped (span), first, last (-1 if none). Internal gaps do not split it
    (an earlier largest-gap-filled-run definition did, giving spurious 30-80 bp drops)."""
    c = np.convolve(bound.astype(int), np.ones(win, int), mode="same")
    ok = np.where(bound & (c >= min_hits))[0]
    if len(ok) == 0:
        return int(bound.sum()), 0, -1, -1
    return int(bound.sum()), int(ok[-1] - ok[0] + 1), int(ok[0]), int(ok[-1])


def bp_centres(x, idx):
    """Base-pair centres (mean of the two S and two B sites) along the duplex, (nbp, 3)."""
    return np.array([x[s].mean(0) for s in idx.bp_sites])


def axis_points(x, idx, w=10):
    """Helical-axis estimate: running mean of bp centres over w bp (one helical turn), (nbp - w + 1, 3)."""
    c = bp_centres(x, idx)
    k = np.ones(w) / w
    return np.stack([np.convolve(c[:, d], k, mode="valid") for d in range(3)], 1)
