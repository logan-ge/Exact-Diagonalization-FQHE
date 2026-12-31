"""Render an offline, dependency-free HTML report with inline SVG."""

import csv

from statistics_run import out


def rows(name):
    with (out / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


summary = rows("summary")
reference = rows("random_reference")[0]


def series(model, metric):
    return [r for r in summary if r["model"] == model and r["metric"] == metric]


def interval(row):
    fmt = lambda v: f"{float(row[v]):.3f}"
    return fmt("mean") + (
        f" [{fmt('ci_low')}, {fmt('ci_high')}]" if int(row["samples"]) > 1 else ""
    )


def table(model, metric="gap", heading="Spacing", subset=None):
    points = series(model, metric)
    s = f'<div class="scroll"><table><thead><tr><th>Strength</th><th>{heading}</th><th>Clean overlap</th></tr></thead><tbody>'
    for a, b in zip(points, series(model, "overlap"), strict=True):
        w = float(a["strength"])
        if subset and w not in subset:
            continue
        s += f"<tr><td>{w:g}</td><td>{interval(a)}</td><td>{interval(b)}</td></tr>"
    return s + "</tbody></table></div>"


teal = "#11675e"
rust = "#a84827"


def chart(model, metric, limit, ticks, overlay=None):
    raw = rows(model)
    points = series(model, metric)
    xmax = float(points[-1]["strength"])

    def x(v):
        return 57 + 623 * float(v) / xmax

    def y(v):
        return 270 - 246 * float(v) / limit

    s = '<svg viewBox="0 0 726 330" role="img" aria-label="Mean and 95% bootstrap intervals by disorder strength">'
    for i in range(5):
        v = limit * i / 4
        s += f'<path d="M57 {y(v)}H680" stroke="#d9d8d2"/><text x="44" y="{y(v) + 5}" text-anchor="end">{v:g}</text>'
    for v in ticks:
        s += f'<text x="{x(v)}" y="296" text-anchor="middle">{v:g}</text>'
    s += '<text x="369" y="324" text-anchor="middle">matrix disorder w</text>'
    if model == "dense12":
        s += f'<rect x="57" y="{y(reference["mean20_high"])}" width="623" height="{y(reference["mean20_low"]) - y(reference["mean20_high"])}" fill="#c7b08a" opacity=".7"/>'
        for point in raw:
            if int(point["trial"]) < 0:
                continue
            jitter = (int(point["trial"]) * 7 % 20 - 9.5) * 1.6
            s += f'<circle cx="{x(point["strength"]) + jitter}" cy="{y(point[metric])}" r="3.1" fill="#254e49" opacity=".37"><title>Trial {point["trial"]}, gap {float(point[metric]):.4f}</title></circle>'
    for key, color in [(metric, teal)] + ([(overlay, rust)] if overlay else []):
        seq = series(model, key)
        loc = " ".join(f"{x(r['strength'])},{y(r['mean'])}" for r in seq)
        s += f'<polyline points="{loc}" fill="none" stroke="{color}" stroke-width="2"/>'
        for r in seq:
            xx = x(r["strength"])
            lo, hi = y(r["ci_low"]), y(r["ci_high"])
            s += f'<path d="M{xx - 5} {lo}h10m-5 0V{hi}m-5 0h10" stroke="{color}" stroke-width="2" fill="none"/><circle cx="{xx}" cy="{y(r["mean"])}" r="4" fill="{color}"><title>{interval(r)}</title></circle>'
    return s + "</svg>"


checks = rows("checks")
count = sum(int(r["solves"]) for r in checks)
resid = max(float(r["max_residual"]) for r in checks)
dense = series("dense12", "gap")
drop = 100 * (1 - float(dense[-1]["mean"]) / float(dense[0]["mean"]))
doc = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Disorder at ν = 5/2 · numerical rerun</title>
<style>
body{background:#faf9f5;color:#252924;font:17px/1.6 Georgia,serif;margin:0 auto;padding:5vw 6vw;max-width:850px}
h1,h2{font-weight:400;line-height:1.1;letter-spacing:-.035em;text-wrap:balance}
h1{font-size:clamp(36px,5.5vw,65px);max-width:780px;margin:.4em 0}
h2{font-size:clamp(27px,3.5vw,37px);margin:.5em 0}
h3{font-size:21px;margin:1.6em 0 .25em}
p{max-width:76ch}header p{font-size:21px}
section{border-top:1px solid #b9b8b1;margin:44px 0;padding-top:26px}
small,footer,th,td,text,summary{font:14px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
small{display:block;color:#565951}header small,section>small:first-child{text-transform:uppercase;letter-spacing:.12em;color:#11675e;font-size:12px;font-weight:650}
svg{width:100%;display:block;margin:14px auto}text{fill:#4e544e}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{border-bottom:1px solid #d6d6cd;text-align:right;padding:9px 8px}td:first-child,th:first-child{text-align:left}
th{font-weight:600}.scroll{overflow:auto;margin:14px 0}a,summary{color:#11675e}summary{cursor:pointer}footer{border-top:1px solid #b9b8b1;padding:20px 0}
</style>"""
doc += f"""<header><small>Logan Ge &nbsp; / &nbsp; Thesis reanalysis &nbsp; / &nbsp; ν = 5/2</small>
<h1>The gap shrinks under matrix noise. A critical strength remains unproven.</h1>
<p>The corrected random-matrix experiment reduced the mean spacing by {drop:.0f}% at w = 0.005. At w = 0.0025 the two lowest entanglement levels were still clearly separated on average. These finite systems do not establish a transition at either value.</p></header>
<section><small>01 &nbsp; / &nbsp; Figure 7 revisited</small><h2>How much of the gap survived?</h2>
<p>For 12 electrons the clean spacing is 2.774812. I used the same six-particle subsystem and angular momentum 36. Each dot is a separate realization of a real symmetric perturbation in the 16,660-state basis.</p>
{chart("dense12", "gap", 4, [0, 0.0015, 0.0025, 0.005])}
<small>Vertical axis · ξ₂ − ξ₁. Dark points show means, with 95% bootstrap intervals. Pale points show individual trials, offset horizontally for visibility. The tan strip shows the central 95% of 20-state mean spacings for a random-state reference. Line segments only connect tested settings.</small>
{table("dense12")}
<p>Even a random real state has a positive spacing in this finite block. Its mean is {float(reference["mean"]):.3f}. For groups of 20 random states, the middle 95% of means span {float(reference["mean20_low"]):.3f} to {float(reference["mean20_high"]):.3f}. The observed mean at w = 0.005 remains above this range. This comparison cannot identify a phase boundary. A shrinking level spacing alone does not demonstrate decoherence.</p>
<p>Twenty independent matrices were sampled at each highlighted strength, using the same realization IDs across strengths. These values use the corrected Coulomb units. They are close to, but not exact replicas of, the original interaction-to-noise ratios.</p></section>
<section><small>02 &nbsp; / &nbsp; Figure 5 revisited</small><h2>How similar are the wavefunctions?</h2>
<p>The 10-electron calculation compares each noisy ground state to the <b style="color:#11675e">clean Coulomb state</b> and the <b style="color:#a84827">exact Moore–Read state</b>. Their clean overlap is 0.837640. Each nonzero strength has 100 independent trials.</p>
{chart("overlap10", "overlap", 1, [0, 0.005, 0.01, 0.015, 0.019], "mr_overlap")}
<small>Vertical axis · absolute overlap amplitude. Whiskers show 95% pointwise bootstrap intervals.</small>
<details><summary>All 19 strengths and the clean state</summary>{table("overlap10", "mr_overlap", "Moore–Read overlap")}</details>
<p>Both overlaps fall as the random perturbation grows. A fixed matrix-entry standard deviation produces a larger overall perturbation in a larger basis. These curves should not be used for finite-size scaling without a normalization model.</p></section>
<section><small>03 &nbsp; / &nbsp; Spatial disorder</small><h2>What changes when electrons see a random potential?</h2>
<p>Here W sets the strength of a projected spatial field. It has different units and normalization from the matrix-entry standard deviation w. Equal numbers in the two experiments need not represent equal physical disorder.</p>
<h3>12 electrons · axially symmetric field</h3>
<p>Restricting the field to latitude-dependent variations allows the same angular momentum diagnostic. The spacing stays near its clean value at weak disorder. At stronger fields, the table refers to the lowest state in the M = 0 sector. A bound verifies the global ground state remains in that sector through W = 0.005 for these samples.</p>
{table("axial12")}
<h3>8 and 10 electrons · all angular momenta</h3>
<p>General spatial white noise mixes angular momenta. Here the spacing uses the whole half-particle subsystem, so it cannot be identified with the original gap at 36. The clean overlap drops substantially even when this spacing grows. That makes the spacing alone a poor universal test.</p>
<h3>8 electrons</h3>{table("full8")}<h3>10 electrons</h3>{table("full10")}
<small>Spatial runs use 20 realizations per setting. Brackets show pointwise 95% bootstrap intervals for the mean. These measure sampling uncertainty within a model only.</small></section>
<section><small>04 &nbsp; / &nbsp; Numerical checks</small><h2>What can be trusted?</h2>
<p>All {count:,} recorded solves passed the eigenpair check. The largest residual norm was {resid:.2e}. The independent Coulomb formulas agreed within 3 × 10⁻¹⁶ in small tests. The clean spectrum contains 210 finite levels after removing null directions with singular-value decomposition.</p>
<p>A defensible revision is that the finite 12-electron signature weakens under increasing random-matrix perturbations. Locating a physical critical strength would require the same spatial model across system sizes, a diagnostic that survives symmetry breaking, and a scaling analysis.</p>
</section><footer><a href="README.md">Methods and references</a> · <a href="results/summary.csv">Summary CSV</a> · <a href="results/paired.csv">Paired changes</a> · <a href="results/validation.txt">Validation log</a></footer></html>"""
(out.parent / "report.html").write_text(doc)
