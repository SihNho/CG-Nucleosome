"""Build report/array_geometry_2026-11-17.html from out/geom_*/ (array_geometry.py output)."""
import json, os, html
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report", "array_geometry_2026-11-17.html")
RUNS = [("geom_run1", "run1", "1 mM MgCl₂, 열린 시작, 50–182 ns", "s1"),
        ("geom_ga", "Na150Mg2 box75", "150 mM NaCl + 2 mM MgCl₂, 열린 시작, 50–100 ns", "s2"),
        ("geom_twostart", "two-start", "1 mM MgCl₂, two-start 시작, 10–100 ns", "s3"),
        ("geom_na", "Na150Mg2 box60", "run1 149 ns → 150 mM NaCl + 2 mM MgCl₂, 10–100 ns", "s4")]
S, F, ST = {}, {}, {}
for d, *_ in RUNS:
    S[d] = json.load(open(os.path.join(HERE, "out", d, "summary.json")))
    F[d] = np.load(os.path.join(HERE, "out", d, "frames.npz"))
    p = os.path.join(HERE, "out", d, "start.json")
    ST[d] = {k: float(np.mean(v)) for k, v in json.load(open(p)).items()} if os.path.exists(p) else None
REFS = [("1ZBB", "1ZBB_asm", "20 bp, linker histone 없음, 결정 9 Å (대칭으로 만든 4핵소체)"),
        ("5OY7", "5OY7", "9 bp, linker histone 없음, cryo-EM 열린 4핵소체")]
RF = {n: json.load(open(os.path.join(HERE, "out", "geom_ref", f + ".json"))) for n, f, _ in REFS}

# metric key, label, unit, axis range, reference bands [(lo, hi, label)], reference lines [(x, label)], stacked-only
MET = [
    ("d1", "i,i+1 코어 거리", "nm", (0, 25), [], [(15.0, "실험 회귀식 20 bp: 15.0")], False),
    ("d2", "i,i+2 코어 거리 (쌓인 쌍)", "nm", (0, 12), [], [(7.0, "논문 PDB 대부분 ≈7")], True),
    ("rise2", "i,i+2 rise (쌓인 쌍)", "nm", (0, 10), [], [(5.0, "논문 PDB 대부분 ≈5")], True),
    ("shift2", "i,i+2 shift (쌓인 쌍)", "nm", (0, 10), [], [], True),
    ("plane1", "i,i+1 면–면 각도", "°", (0, 90), [(0, 20, "이핵소체"), (50, 90, "3개 이상 array")], [], False),
    ("plane2", "i,i+2 면–면 각도 (쌓인 쌍)", "°", (0, 90), [(0, 40, "논문 PDB 대부분")], [], True),
    ("dyad1", "i,i+1 dyad–dyad 각도", "°", (0, 180), [(120, 180, "논문 PDB 대부분")], [], False),
    ("dyad2", "i,i+2 dyad–dyad 각도 (쌓인 쌍)", "°", (0, 180), [(0, 40, "논문 PDB 대부분")], [], True),
    ("dlink", "이웃 linker 사이 거리", "nm", (0, 16), [], [(4.0, "실험, linker ≥40 bp: ≈4")], False),
    ("alpha", "진입·출구 α", "°", (0, 90), [], [], False),
    ("beta", "진입·출구 β", "°", (0, 90), [], [], False),
]


def vals(d, k, stacked):
    f = F[d]; keep = f["t"] > S[d]["discard_ns"]
    v = f[k][keep]
    if stacked:
        v = v[f["d2"][keep] < 8.0]
    return v.ravel()


def panel(k, lab, unit, rng, bands, lines, stacked):
    W, H, L, R, T, rowh = 640, 0, 92, 20, 26, 26
    NR = len(RUNS) + len(REFS)
    H = T + rowh * NR + 34
    x = lambda v: L + (v - rng[0]) / (rng[1] - rng[0]) * (W - L - R)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(lab)}">']
    for lo, hi, bl in bands:
        o.append(f'<rect x="{x(lo):.1f}" y="{T-6}" width="{x(hi)-x(lo):.1f}" height="{rowh*NR+6}" class="band"/>'
                 f'<text x="{(x(lo)+x(hi))/2:.1f}" y="{T-10}" class="bandlab" text-anchor="middle">{html.escape(bl)}</text>')
    for xv, ll in lines:
        o.append(f'<line x1="{x(xv):.1f}" x2="{x(xv):.1f}" y1="{T-6}" y2="{T+rowh*NR}" class="refline"/>'
                 f'<text x="{x(xv):.1f}" y="{T-10}" class="bandlab" text-anchor="middle">{html.escape(ll)}</text>')
    ticks = np.linspace(rng[0], rng[1], 7 if rng[1] in (90, 180) else 6)
    yb = T + rowh * NR
    for tv in ticks:
        o.append(f'<line x1="{x(tv):.1f}" x2="{x(tv):.1f}" y1="{T-6}" y2="{yb}" class="grid"/>'
                 f'<text x="{x(tv):.1f}" y="{yb+16}" class="tick" text-anchor="middle">{tv:g}</text>')
    o.append(f'<text x="{W-R}" y="{yb+30}" class="tick" text-anchor="end">{unit}</text>')
    for r, (d, name, cond, cls) in enumerate(RUNS):
        v = vals(d, k, stacked)
        y = T + rowh * r + rowh / 2
        o.append(f'<text x="{L-10}" y="{y+4:.1f}" class="rowlab" text-anchor="end">{html.escape(name)}</text>')
        if not len(v):
            continue
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        tip = f"{name}: 중앙값 {p50:.1f} {unit}, 25–75% {p25:.1f}–{p75:.1f}, 5–95% {p5:.1f}–{p95:.1f}, n={len(v)}"
        o.append(f'<g class="{cls}"><title>{html.escape(tip)}</title>'
                 f'<rect x="{x(rng[0]):.1f}" y="{y-rowh/2:.1f}" width="{W-L-R}" height="{rowh}" fill="transparent"/>'
                 f'<line x1="{x(p5):.1f}" x2="{x(p95):.1f}" y1="{y:.1f}" y2="{y:.1f}" class="whisk"/>'
                 f'<rect x="{x(p25):.1f}" y="{y-5:.1f}" width="{max(x(p75)-x(p25),2):.1f}" height="10" rx="3" class="iqr"/>'
                 f'<circle cx="{x(p50):.1f}" cy="{y:.1f}" r="4.5" class="med"/></g>')
        st = ST[d]
        if st is not None and k in st and k != "radius":
            sv = st[k]
            o.append(f'<path d="M{x(sv):.1f},{y-6:.1f} l5,6 l-5,6 l-5,-6z" class="start"><title>{html.escape(name)} 시작 구조: {sv:.1f} {unit}</title></path>')
    for r, (name, _, desc) in enumerate(REFS):
        y = T + rowh * (len(RUNS) + r) + rowh / 2
        o.append(f'<text x="{L-10}" y="{y+4:.1f}" class="rowlab ref" text-anchor="end">{name}</text>')
        if r == 0:
            o.append(f'<line x1="{L-80}" x2="{W-R}" y1="{y-rowh/2:.1f}" y2="{y-rowh/2:.1f}" class="sep"/>')
        for v in RF[name].get(k, []):
            tip = f"{name} ({desc}): {v:.1f} {unit}"
            o.append(f'<rect x="{x(v)-4.5:.1f}" y="{y-4.5:.1f}" width="9" height="9" class="refpt r{r}"><title>{html.escape(tip)}</title></rect>')
    o.append("</svg>")
    return "".join(o)


def fmt(s):
    return "—" if s is None else f"{s['median']:.1f} <span class=q>({s['p25']:.1f}–{s['p75']:.1f})</span>"


rows = []
for k, lab, unit, *_ in MET:
    stacked = MET[[m[0] for m in MET].index(k)][6]
    key = k + "_stacked" if stacked else k
    rows.append(f"<tr><th>{html.escape(lab)} <span class=u>{unit}</span></th>" +
                "".join(f"<td>{fmt(S[d]['all'][key])}</td>" for d, *_ in RUNS) + "</tr>")
rows.append("<tr><th>i,i+2 쌍이 쌓인 비율 <span class=u>(&lt; 8 nm)</span></th>" +
            "".join(f"<td>{S[d]['p_stacked_i2']:.2f}</td>" for d, *_ in RUNS) + "</tr>")
open_rows = []
for k, lab in (("d2", "i,i+2 거리 nm"), ("dyad2", "i,i+2 dyad 각도 °"), ("plane2", "i,i+2 면–면 각도 °")):
    open_rows.append(f"<tr><th>{lab}</th>" + "".join(f"<td>{fmt(S[d]['all'][k+'_open'])}</td>" for d, *_ in RUNS) + "</tr>")
third_rows = []
for d, name, *_ in RUNS:
    for th in S[d]["thirds"]:
        third_rows.append(f"<tr><th>{name} {th['t0']:.0f}–{th['t1']:.0f} ns</th><td>{th['d1']:.1f}</td><td>{th['p_stacked_i2']:.2f}</td>"
                          f"<td>{th['plane1']:.0f}</td><td>{th['dyad2']:.0f}</td><td>{th['alpha']:.0f}</td><td>{th['dlink']:.1f}</td></tr>")

ref_rows = []
for k, lab, unit, *_ in MET:
    stacked = MET[[m[0] for m in MET].index(k)][6]
    key = k + "_stacked" if stacked else k
    fr = lambda v: "—" if not v else (f"{v[0]:.1f}" if max(v) - min(v) < 0.5 else f"{min(v):.1f}–{max(v):.1f}")
    st2 = ST["geom_twostart"]
    meds = [S[d]['all'][key]['median'] for d, *_ in RUNS if S[d]['all'][key]]
    ref_rows.append(f"<tr><th>{html.escape(lab)} <span class=u>{unit}</span></th><td>{fr(RF['1ZBB'].get(k))}</td><td>{fr(RF['5OY7'].get(k))}</td>"
                    f"<td>{st2[k]:.1f}</td><td>{min(meds):.1f}–{max(meds):.1f}</td></tr>")
panels = "".join(f'<figure class="pn"><figcaption>{html.escape(m[1])}</figcaption>{panel(*m)}</figure>' for m in MET)
legend = "".join(f'<span class="lg {cls}"><i></i>{html.escape(n)} <em>{html.escape(c)}</em></span>' for _, n, c, cls in RUNS)
_sv = lambda body, w=34: f'<svg class="mk" viewBox="0 0 {w} 14" width="{w}" height="14" aria-hidden="true">{body}</svg>'
MARKS = [
    (_sv('<g class="s1"><line x1="2" x2="32" y1="7" y2="7" class="whisk"/><rect x="10" y="2" width="14" height="10" rx="3" class="iqr"/>'
         '<circle cx="17" cy="7" r="4.5" class="med"/></g>'), "우리 실행: 점 중앙값, 막대 25–75%, 선 5–95%"),
    (_sv('<path d="M7,1 l5,6 l-5,6 l-5,-6z" class="start"/>', 14), "빈 마름모: 해당 실행의 시작 구조"),
    (_sv('<rect x="2.5" y="2.5" width="9" height="9" class="refpt r0"/>', 14), "꽉 찬 네모: 1ZBB (각 쌍 1개씩)"),
    (_sv('<rect x="2.5" y="2.5" width="9" height="9" class="refpt r1"/>', 14), "빈 네모: 5OY7 (각 쌍 1개씩)"),
    (_sv('<rect x="1" y="1" width="32" height="12" class="band"/><line x1="17" x2="17" y1="0" y2="14" class="refline"/>'),
     "음영·점선: 논문이 PDB 실험 구조 전체에서 보고한 범위"),
]
markleg = "".join(f'<span class="lgm">{s}{html.escape(t)}</span>' for s, t in MARKS)

page = f"""<title>Array 기하 비교</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* layout: single reading column; figures in a two-up grid that stacks on phones */
:root {{
  --bg:#f7f8f8; --surface:#ffffff; --fg:#16191c; --fg2:#4a5058; --muted:#79808a; --rule:#dde1e5;
  --band:#e3ebf3; --ref:#5b6470; --accent:#2a6fb8;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100;
  --sans:"IBM Plex Sans KR", "Apple SD Gothic Neo", "Malgun Gothic", system-ui, sans-serif;
  --mono:"IBM Plex Mono", ui-monospace, Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg:#141619; --surface:#1b1e22; --fg:#eceef0; --fg2:#b9bfc6; --muted:#8a919a; --rule:#30353b;
  --band:#22303e; --ref:#aab3bd; --accent:#6aa5e6;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; color-scheme:dark }} }}
:root[data-theme="dark"] {{
  --bg:#141619; --surface:#1b1e22; --fg:#eceef0; --fg2:#b9bfc6; --muted:#8a919a; --rule:#30353b;
  --band:#22303e; --ref:#aab3bd; --accent:#6aa5e6;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.65 var(--sans); }}
main {{ max-width:1080px; margin:0 auto; padding-block:28px 64px;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
h1 {{ font-size:1.6rem; line-height:1.25; margin:0 0 6px; text-wrap:balance; font-weight:600 }}
h2 {{ font-size:1.15rem; margin:40px 0 10px; text-wrap:balance; font-weight:600 }}
p, li {{ max-width:68ch; color:var(--fg) }}
.sub {{ color:var(--fg2); margin:0 0 18px }}
.mono, code {{ font-family:var(--mono); font-size:.9em }}
.key {{ display:grid; gap:10px; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); margin:18px 0 }}
.key div {{ background:var(--surface); border:1px solid var(--rule); border-radius:6px; padding:12px 14px; min-width:0 }}
.key b {{ display:block; font-size:.78rem; letter-spacing:.04em; color:var(--muted); font-weight:600 }}
.legend {{ display:flex; flex-wrap:wrap; gap:6px 18px; margin:8px 0 14px; font-size:.88rem }}
.lg i {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; background:currentColor; vertical-align:-1px }}
.lg em {{ font-style:normal; color:var(--fg2) }}
.legend.marks {{ color:var(--fg2); margin-top:-6px }}
.lgm {{ display:inline-flex; align-items:center; gap:6px }} .lgm svg.mk {{ width:auto; display:inline-block; overflow:visible; flex:none }}
.lg.s1 i{{color:var(--s1)}} .lg.s2 i{{color:var(--s2)}} .lg.s3 i{{color:var(--s3)}} .lg.s4 i{{color:var(--s4)}}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 480px), 1fr)); gap:14px }}
.pn {{ margin:0; background:var(--surface); border:1px solid var(--rule); border-radius:6px; padding:10px 12px 4px; min-width:0 }}
.pn figcaption {{ font-weight:600; font-size:.92rem; margin-bottom:2px }}
svg {{ width:100%; height:auto; display:block; overflow:visible }}
svg text {{ font-family:var(--sans) }}
.band {{ fill:var(--band) }} .bandlab {{ fill:var(--fg2); font-size:11px }}
.refline {{ stroke:var(--ref); stroke-width:1.5; stroke-dasharray:4 3 }}
.grid {{ stroke:var(--rule); stroke-width:1 }} .tick {{ fill:var(--muted); font-size:11px; font-family:var(--mono) }}
.rowlab {{ fill:var(--fg); font-size:12.5px }}
.whisk {{ stroke-width:2; stroke-linecap:round }}
.s1 .whisk{{stroke:var(--s1)}} .s1 .iqr,.s1 .med{{fill:var(--s1)}}
.s2 .whisk{{stroke:var(--s2)}} .s2 .iqr,.s2 .med{{fill:var(--s2)}}
.s3 .whisk{{stroke:var(--s3)}} .s3 .iqr,.s3 .med{{fill:var(--s3)}}
.s4 .whisk{{stroke:var(--s4)}} .s4 .iqr,.s4 .med{{fill:var(--s4)}}
.iqr {{ opacity:.45 }} .med {{ stroke:var(--surface); stroke-width:2 }}
.refpt {{ stroke:var(--fg); stroke-width:1.5 }} .r0 {{ fill:var(--fg) }} .r1 {{ fill:var(--surface) }}
.rowlab.ref {{ font-weight:600 }} .sep {{ stroke:var(--rule); stroke-width:1 }}
.start {{ fill:none; stroke:var(--fg); stroke-width:1.5 }}
.tw {{ overflow-x:auto; background:var(--surface); border:1px solid var(--rule); border-radius:6px }}
table {{ border-collapse:collapse; width:100%; font-size:.88rem; font-variant-numeric:tabular-nums }}
th, td {{ padding:7px 10px; border-bottom:1px solid var(--rule); text-align:right; white-space:nowrap }}
th {{ text-align:left; font-weight:600 }} thead th {{ color:var(--fg2); font-weight:600; text-align:right }} thead th:first-child {{ text-align:left }}
.q, .u {{ color:var(--muted); font-size:.85em; font-weight:400 }}
.note {{ color:var(--fg2); font-size:.9rem }}
</style>
<main>
<h1>12×167 array 실행의 nucleosome 배치 기하</h1>
<p class="sub">Portillo-Ledesma 외, NAR 2026 (<a href="https://doi.org/10.1093/nar/gkag983">doi 10.1093/nar/gkag983</a>)의 지표 정의를 CG 궤적에 그대로 옮겨 계산했습니다. 2026-11-17, 4개 실행, macro 프레임 0.5 ns 간격.</p>

<div class="key">
<div><b>i,i+1 면–면 각도</b>우리 실행은 중앙값 12–26°입니다. 같은 20 bp linker의 1ZBB는 70°, 5OY7은 65–76°로, 논문의 3개 이상 array 범위(50–90°)와 맞습니다. 가장 큰 차이이고, 실험 구조로 직접 확인했습니다.</div>
<div><b>쌓인 i,i+2 쌍</b>rise는 약 5 nm로 1ZBB(5.3–5.4)와 맞습니다. 하지만 거리는 7–7.5 nm로 1ZBB(5.8)보다 1.2–1.7 nm 멀고, shift가 5–5.6 nm로 1ZBB(2.3)보다 옆으로 밀려 있습니다. two-start만 shift 1.9 nm로 1ZBB처럼 곧게 쌓였습니다.</div>
<div><b>two-start 시작 구조 ≈ 1ZBB</b>시작 구조의 값(i,i+1 15.0–15.4 nm, 면 66–71°, i,i+2 5.7 nm, shift 1.8 nm)이 1ZBB와 거의 같습니다. 그 구조가 시뮬레이션에서 유지되지 않고 면 각도 30°대, i,i+2 7 nm 쪽으로 옮겨 갔습니다.</div>
<div><b>i,i+1 거리</b>중앙값 13.0–14.6 nm로 1ZBB(15.0–15.6)보다 짧습니다. linker가 실험 구조처럼 곧게 펴져 있지 않고 약간 굽어 있습니다.</div>
</div>

<h2>지표별 분포</h2>
<p class="note">점은 중앙값, 진한 막대는 25–75%, 선은 5–95%입니다. 속이 빈 마름모는 만든 시작 구조의 값입니다(run1과 Na150Mg2 box75는 같은 시작, Na150Mg2 box60은 run1 149 ns 프레임에서 시작해서 표시하지 않음). 음영과 점선은 논문이 PDB의 실험 구조들을 분석해 본문에 숫자로 적은 범위입니다(우리 시뮬레이션 값이 아님). 표시가 없는 지표는 논문이 숫자를 본문에 주지 않은 것입니다. "쌓인 쌍"은 i,i+2 거리가 8 nm 미만인 프레임만 썼습니다. 마우스를 올리면 수치가 나옵니다.</p>
<div class="legend">{legend}</div>
<div class="legend marks">{markleg}</div>
<div class="grid2">{panels}</div>

<h2>수치 표</h2>
<p class="note">중앙값 (25–75%). 버린 구간 이후의 모든 프레임과 쌍을 합쳤습니다.</p>
<div class="tw"><table><thead><tr><th>지표</th>{"".join(f"<th>{n}</th>" for _, n, *_ in RUNS)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>

<h2>실험 구조 직접 비교: 1ZBB와 5OY7</h2>
<p class="note">RCSB에서 받은 두 구조에 같은 정의를 적용했습니다(<code>ref_geometry.py</code>). 1ZBB는 비대칭 단위에 nucleosome이 2개뿐이라(논문이 이핵소체로 분류한 이유), 결정 2회 대칭을 적용해 원래의 4핵소체로 만들었습니다. 이때 가운데 linker가 18 bp로 2 bp 짧게 이어집니다. 5OY7은 linker가 9 bp로 10 bp보다 짧아서 α·β를 재지 않았습니다. 그림에서는 네모로 표시했습니다.</p>
<div class="tw"><table><thead><tr><th>지표</th><th>1ZBB</th><th>5OY7</th><th>two-start 시작 구조</th><th>우리 실행 (중앙값 범위)</th></tr></thead><tbody>{"".join(ref_rows)}</tbody></table></div>

<h2>쌓이지 않은 i,i+2 쌍</h2>
<p class="note">i,i+2 거리가 8 nm 이상인 프레임입니다. run1은 이런 쌍이 40%이고 대부분 멀리 떨어져 있어서(18.8 nm), 거리 분포가 두 덩어리로 나뉩니다. Na150Mg2 box75는 마지막 3분의 1 구간에서 거의 모든 쌍이 쌓였습니다.</p>
<div class="tw"><table><thead><tr><th>지표</th>{"".join(f"<th>{n}</th>" for _, n, *_ in RUNS)}</tr></thead><tbody>{"".join(open_rows)}</tbody></table></div>

<h2>시간에 따른 변화</h2>
<p class="note">버린 구간 이후를 3등분한 평균입니다. 각 실행 안에서는 값이 거의 흔들리지 않습니다. two-start만 i,i+1 면–면 각도가 40°에서 30°로 줄고, α는 22°에서 30°로 늘어 다른 실행 쪽으로 다가갑니다.</p>
<div class="tw"><table><thead><tr><th>구간</th><th>i,i+1 거리 nm</th><th>쌓인 비율</th><th>i,i+1 면 °</th><th>i,i+2 dyad °</th><th>α °</th><th>linker 거리 nm</th></tr></thead><tbody>{"".join(third_rows)}</tbody></table></div>

<h2>읽는 법과 해석</h2>
<ul>
<li><b>이웃 nucleosome끼리의 방향이 실험과 다릅니다.</b> 1ZBB와 5OY7에서 i와 i+1은 면이 65–76°로 거의 수직인데, 우리 실행은 12–26°로 거의 나란합니다. 두 줄로 쌓인 더미가 서로 면을 마주하는 사다리 모양에 가깝습니다. 1ZBB도 linker histone이 없으므로, linker histone이 없어서 생긴 차이로 설명할 수는 없습니다.
  <ul><li>run1과 Na150Mg2 box75는 시작 구조가 25°였고 거기서 크게 벗어나지 않았습니다.</li>
  <li>two-start는 1ZBB와 같은 70° 근처에서 시작했는데 1 ns 안에 풀린 뒤 30–40°로 내려왔습니다. 모델이 1ZBB 배치를 유지하지 못한다는 뜻입니다. 결정 환경(이웃 분자와의 접촉, 높은 농도)과 용액 시뮬레이션의 차이일 수도 있습니다.</li></ul></li>
<li><b>쌓임은 생기지만 결정보다 느슨하고 옆으로 밀려 있습니다.</b> 쌓인 i,i+2 쌍의 rise(4.9–5.3 nm, two-start 6.5)는 1ZBB(5.3–5.4)와 비슷합니다. 하지만 shift가 5–5.6 nm(1ZBB 2.3)라서 거리가 7–7.5 nm(1ZBB 5.8)가 됩니다. 논문 전체 구조의 "대부분 약 7 nm"와는 맞지만, 그 대부분은 linker histone이 붙은 구조입니다. two-start는 shift가 1.9 nm로 1ZBB에 가장 가깝지만 rise가 6.5 nm로 더 벌어져 있습니다.</li>
<li><b>i,i+2 dyad 각도</b>는 쌓인 쌍의 중앙값이 37–42°로 1ZBB(25°)보다 크고, 5OY7(33–36°)과 비슷합니다.</li>
<li><b>linker는 살짝 굽어 있습니다.</b> i,i+1 거리 중앙값이 1ZBB보다 0.4–2.6 nm 짧고, α·β 분포에 긴 꼬리(5–95%가 2–78°)가 있습니다. linker 사이 거리도 1ZBB의 4.9 nm보다 큰 5.8–7.5 nm(중앙값)입니다. run1과 two-start가 가장 많이 굽었고 Na150Mg2 box75가 가장 곧습니다.</li>
<li><b>이전 보고서 표현 수정</b>: two-start의 시작 fibre를 "i,i+2 6 nm로 너무 조였다"고 적었는데, 1ZBB 자체가 5.8 nm입니다. 실험 구조보다 조인 것이 아니라, 모델의 쌓임 거리가 1ZBB보다 약 1.2 nm 멀다고 보는 것이 맞습니다.</li>
<li><b>염 조건 효과</b>: Na150Mg2 box75와 Na150Mg2 box60(150 mM NaCl + 2 mM MgCl₂)는 run1(1 mM MgCl₂)보다 i,i+1 거리가 길고, dyad 각도가 실험 범위에 더 가깝고, α가 작습니다. 이 조건에서 fibre가 더 규칙적이라는 기존 결과(쌓인 비율 0.90, 46.1 S)와 같은 방향입니다.</li>
</ul>

<h2>계산 방법</h2>
<ul class="note">
<li>코어 중심: 각 octamer의 꼬리를 뺀 Cα 평균. 꼬리는 OpenABC 목록(H3 1–43, H4 1–24, H2A 1–20과 116–128, H2B 1–35)입니다. 논문은 PDB의 모든 Cα를 쓰지만, 실험 구조에서는 꼬리 대부분이 풀리지 않아 빠져 있어서 이렇게 맞췄습니다.</li>
<li>염기쌍 중심: 짝지은 두 base site의 중점. 논문은 원자 좌표를 씁니다.</li>
<li>원반 법선: 감긴 147 bp 중심의 SVD 세 번째 축. dyad: 두 H3 코어 중심의 수직이등분면에서 0.3 nm 안에 있는 염기쌍 중 73번에 가장 가까운 것. 모든 실행, 모든 프레임에서 중앙값이 73번이었습니다.</li>
<li>rise·shift는 i의 원반 기준입니다. α·β는 코어 가장자리 쪽 linker 10 bp의 직선을 원반 면과 dyad 축 면에 투영해서, 면 안 dyad 방향과 이루는 예각입니다. 논문의 α·β 설명에서 "dyad axis"가 SVD 첫 번째 축인지 H3로 정한 dyad인지 분명하지 않아, H3 dyad를 원반 면에 투영해 썼습니다. 그래서 α·β는 우리 실행끼리만 비교하는 것이 안전합니다.</li>
<li>inter-linker 거리: 20 bp linker 중심 사이 거리(linker 10쌍).</li>
<li>버린 구간: run1과 Na150Mg2 box75 50 ns, two-start와 Na150Mg2 box60 10 ns. 기존 보고서와 같습니다.</li>
<li>코드: <code>explicit_ion/analysis/array_geometry.py</code>, 이 페이지는 <code>array_geometry_report.py</code>로 만들었습니다. 결과는 <code>analysis/out/geom_*</code>에 있습니다.</li>
</ul>

<h2>한계</h2>
<ul class="note">
<li>음영 범위는 논문 본문의 숫자이고, 구조별 값은 1ZBB와 5OY7 두 개만 직접 쟀습니다. 1ZBB는 해상도 9 Å 결정 구조이고 비대칭 단위 2개를 대칭으로 이어 붙였습니다.</li>
<li>실험 구조의 염기쌍 중심은 짝지은 C1' 원자의 중점이고, CG는 두 base site의 중점입니다. 둘 다 helix 축에서 조금 벗어나 있지만, 147 bp에 걸친 평면 맞춤과 중심에는 영향이 작습니다.</li>
<li>α, β의 정의는 논문과 다를 수 있습니다(계산 방법 참고). 같은 코드로 잰 1ZBB와 우리 실행끼리는 비교할 수 있습니다.</li>
<li>프레임은 시간상 서로 상관되어 있어서, 분포의 폭은 실제 불확실성보다 좁게 보일 수 있습니다.</li>
</ul>
</main>
"""
open(OUT, "w", encoding="utf-8").write(page)
print(OUT, len(page))
