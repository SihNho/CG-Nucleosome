"""WLC fits of MT lambda-DNA force-calibration traces (Kimlab 2025-09-29, Batch2).

Z in TraceImport.mat is already focal-corrected (x0.88) and reference-subtracted (MTTraceImportAll.m).
There is no reliable absolute zero (the magnet-far plateau leaves the coil ~1 um off the surface),
so every fit has a free offset z0 and uses only the shape of z(F).
Force is the calibrated force column (from the same calibration, +-10 %).

Models (kT = 4.047 pN nm, 20 C; Lc = 48502 bp x 0.34 nm unless freed):
  odijk : z = z0 + Lc (1 - 0.5 sqrt(kT/(F Lp)) + F/S)          (MT V6 MT6WLC.m form)
  ms    : Marko-Siggia extensible, solved numerically for x = (z - z0)/Lc
"""
import sys, json
import numpy as np
import scipy.io as sio
from scipy.optimize import curve_fit, brentq

KT = 4.047
LC = 48502 * 0.34


def plateaus(path, min_fr=1000):
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    TF, TM = np.asarray(m['TracesTFRXYZ']), np.asarray(m['TracesTMRXYZ'])
    if TF.dtype == object:
        TF, TM = TF.flat[0], TM.flat[0]
    F, mag, z = TF[:, 1], TM[:, 1], TF[:, 5]
    br = np.r_[0, np.where(np.abs(np.diff(mag)) > 1e-4)[0] + 1, len(mag)]
    rows, seen = [], set()
    for a, b in zip(br[:-1], br[1:]):
        if b - a < min_fr or mag[a] < 1:  # skip short plateaus and the magnet-far plateau
            continue
        key = round(mag[a], 3)
        if key in seen:  # keep the first (up-ramp) pass only
            continue
        seen.add(key)
        rows.append((np.median(F[a:b]), np.median(z[a:b]), np.std(z[a:b]), b - a))
    return np.array(rows)


def odijk(F, z0, lp, S, lc=LC):
    return z0 + lc * (1 - 0.5 * np.sqrt(KT / (F * lp)) + F / S)


def ms_x(F, lp, S):
    def g(x, f):
        e = x - f / S
        return KT / lp * (0.25 / (1 - e) ** 2 - 0.25 + e) - f
    return np.array([brentq(g, -0.5, 1 + f / S - 1e-9, args=(f,)) for f in np.atleast_1d(F)])


def ms(F, z0, lp, S, lc=LC):
    return z0 + lc * ms_x(F, lp, S)


def fit(F, z, sd, model, fmin, fmax, free_lc=False):
    k = (F >= fmin) & (F <= fmax)
    fn = odijk if model == 'odijk' else ms
    p0 = [z[k][0] - LC * 0.85, 50.0, 1200.0]
    if free_lc:
        g = lambda F, z0, lp, S, lc: fn(F, z0, lp, S, lc)
        p, c = curve_fit(g, F[k], z[k], p0=p0 + [LC], sigma=np.maximum(sd[k], 5), maxfev=20000)
    else:
        p, c = curve_fit(fn, F[k], z[k], p0=p0, sigma=np.maximum(sd[k], 5), maxfev=20000)
    e = np.sqrt(np.diag(c))
    res = z[k] - (fn(F[k], *p) if not free_lc else fn(F[k], *p))
    out = {'model': model, 'range': [fmin, fmax], 'n': int(k.sum()), 'Lp': p[1], 'Lp_err': e[1],
           'S': p[2], 'S_err': e[2], 'rms_nm': float(np.sqrt(np.mean(res ** 2)))}
    if free_lc:
        out['Lc_um'] = p[3] / 1e3
    return out


def main():
    results = {}
    for path in sys.argv[1:]:
        name = path.replace('\\', '/').split('/')[-1]
        P = plateaus(path)
        F, z, sd = P[:, 0], P[:, 1], P[:, 2]
        # a jump > 300 nm beyond the WLC increment marks drift / a bead event: cut everything above it
        dz = np.diff(z)
        jump = np.where((dz > 300) & (F[1:] > 10))[0]
        if len(jump):
            cut = jump[0] + 1
            print(f'{name}: jump of {dz[jump[0]]:.0f} nm at {F[cut]:.1f} pN, keeping F < {F[cut]:.1f}')
            F, z, sd = F[:cut], z[:cut], sd[:cut]
        print(f'{name}: {len(F)} plateaus, F {F.min():.2f}-{F.max():.1f} pN')
        rs = []
        for model in ('odijk', 'ms'):
            for fr in ((1, 10), (1, 50), (3, 50)):
                if model == 'odijk' and fr[0] < 1:
                    continue
                try:
                    rs.append(fit(F, z, sd, model, *fr))
                except Exception as ex:
                    rs.append({'model': model, 'range': fr, 'error': str(ex)})
        try:
            rs.append(dict(fit(F, z, sd, 'ms', 1, 50, free_lc=True), note='Lc free'))
        except Exception as ex:
            rs.append({'model': 'ms', 'note': 'Lc free', 'error': str(ex)})
        for r in rs:
            if 'error' in r:
                print('  ', r); continue
            extra = f" Lc {r['Lc_um']:.2f} um" if 'Lc_um' in r else ''
            print(f"  {r['model']:5s} {r['range'][0]:>2}-{r['range'][1]:<2} pN n={r['n']:2d}  Lp {r['Lp']:6.1f} +- {r['Lp_err']:5.1f}  "
                  f"S {r['S']:7.0f} +- {r['S_err']:6.0f}  rms {r['rms_nm']:5.1f} nm{extra}")
        results[name] = {'plateaus': P.tolist(), 'fits': rs}
    json.dump(results, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
