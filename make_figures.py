"""Make the four poster figures for the IS 204 pilot study.

    python make_figures.py            # computes values from pilot/results.jsonl, checks them, draws 4 PNGs
    python make_figures.py --check    # compute + cross-check only, draw nothing

Everything is computed from the raw results (pilot/results.jsonl), using the same lenient
parser as analyze_pilot.py (imported, not copied) and Spearman rho. The poster-content-map
numbers are only a cross-check: any unapproved disagreement aborts before anything is drawn.

Output: figures/fig1_noise_floor.png ... fig4_similarity.png, saved at the exact sizes in SIZES
with no bbox_inches="tight".
"""
import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import font_manager as fm            # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle   # noqa: E402
from matplotlib.text import Text                     # noqa: E402
from PIL import Image                                # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "pilot" / "results.jsonl"
PROMPTS = ROOT / "pilot" / "prompts.jsonl"
OUT = ROOT / "figures"

sys.path.insert(0, str(ROOT / "pilot"))
_argv, sys.argv = sys.argv, [sys.argv[0]]            # analyze_pilot reads sys.argv at import
from analyze_pilot import lenient_parse              # noqa: E402  (same parsing path as the report)
sys.argv = _argv

# ------------------------------------------------------------------ house style
NUMERIC = "#1D4E79"
PROSE = "#B4700E"
INK = "#1A2238"
INK_SOFT = "#3B4759"
INK_FAINT = "#78839A"
RULE = "#CDC7BA"
BAND = "#E2DED3"                                     # very light grey for the chance band (on #F1EDE4)

BG = {1: "#F1EDE4", 2: "#FAF9F6", 3: "#F1EDE4", 4: "#FAF9F6"}
SIZES = {                                            # figsize inches -> required pixels at 300 dpi
    "fig1_noise_floor.png": ((9.81, 4.97), (2943, 1491)),
    "fig2_distributions.png": ((9.81, 2.69), (2943, 807)),
    "fig3_trait_signal.png": ((9.81, 2.18), (2943, 654)),
    "fig4_similarity.png": ((9.81, 2.46), (2943, 738)),
}
DPI = 300
T_TICK, T_AXIS, T_ANNOT, T_CAT, T_MIN = 16, 18, 18, 18, 14
DASH = (0, (2.4, 1.4))                               # dashed outline pattern for "prose" (scaled by linewidth)


def pick_fonts():
    avail = {f.name for f in fm.fontManager.ttflist}
    fallback = "Arial" if "Arial" in avail else "DejaVu Sans"
    want = {"label": "Oswald", "body": "Public Sans", "num": "JetBrains Mono"}
    got = {k: (v if v in avail else fallback) for k, v in want.items()}
    missing = [v for v in want.values() if v not in avail]
    if missing:
        print(f"[fonts] {', '.join(missing)} not installed -> using {fallback} for everything")
    else:
        print("[fonts] using Oswald / Public Sans / JetBrains Mono")
    return got, fallback


FONTS, _FALLBACK = pick_fonts()
plt.rcParams.update({
    "font.family": [FONTS["body"], "DejaVu Sans"],
    "axes.unicode_minus": True,
    "xtick.labelsize": T_TICK, "ytick.labelsize": T_TICK,
    "axes.labelsize": T_AXIS,
    "text.color": INK, "axes.labelcolor": INK_SOFT,
    "xtick.color": INK_FAINT, "ytick.color": INK_FAINT,
    "xtick.labelcolor": INK_SOFT, "ytick.labelcolor": INK_SOFT,
    "axes.edgecolor": INK_FAINT, "axes.linewidth": 1.2,
    "savefig.transparent": False,
})

_scratch = plt.figure(figsize=(1, 1), dpi=DPI)
_R = _scratch.canvas.get_renderer()


def text_w_in(s, size, weight="normal", family=None):
    t = _scratch.text(0, 0, s, fontsize=size, fontweight=weight, fontfamily=family or FONTS["body"])
    w = t.get_window_extent(_R).width / DPI
    t.remove()
    return w


# ------------------------------------------------------------------ data
def load():
    df = pd.DataFrame([json.loads(l) for l in open(RESULTS, encoding="utf-8")])
    parsed = df.raw_response.map(lenient_parse)
    df["rating"], df["reaction"] = parsed.str[0], parsed.str[1]
    df["ok"] = df.rating.notna() & df.reaction.notna()
    return df


def compute():
    df = load()
    V = {"n_rows": len(df), "n_ok": int(df.ok.sum())}
    main = df[(df.replicate == 1) & df.ok]
    prompts = {}
    for l in open(PROMPTS, encoding="utf-8"):
        r = json.loads(l)
        prompts[r["instance_id"]] = r["prompt"]

    V["neutral"], V["distinct_neutral_prompts"] = {}, {}
    for c in ("numeric", "prose"):
        g = main[(main.condition == c) & (main.trait_value == 0.5)]
        V["neutral"][c] = sorted(int(x) for x in g.rating)
        V["distinct_neutral_prompts"][c] = len({prompts[i] for i in g.instance_id})

    V["hist"], V["n"], V["modal"] = {}, {}, {}
    for c in ("numeric", "prose"):
        g = main[main.condition == c]
        cnt = Counter(int(x) for x in g.rating)
        V["hist"][c] = dict(sorted(cnt.items()))
        V["n"][c] = len(g)
        V["modal"][c] = max(cnt.values()) / len(g)

    traits = ["agreeableness", "conscientiousness", "extraversion", "neuroticism", "openness"]
    V["traits"], V["rho"], V["p_exact"] = traits, {}, {}
    for t in traits:
        V["rho"][t], V["p_exact"][t] = {}, {}
        for c in ("numeric", "prose"):
            g = main[(main.varied_trait == t) & (main.condition == c)]
            if g.rating.nunique() < 2:
                V["rho"][t][c] = float("nan")
                V["p_exact"][t][c] = float("nan")
                continue
            x, y = g.trait_value.to_numpy(), g.rating.to_numpy()
            rho = float(stats.spearmanr(x, y)[0])
            perms = [stats.spearmanr(x, np.array(q))[0] for q in itertools.permutations(y)]   # all 5! orderings, ties counted with multiplicity
            V["rho"][t][c] = rho
            V["p_exact"][t][c] = float(np.mean(np.abs(perms) >= abs(rho) - 1e-12))

    # exact two-sided 95% chance range of Spearman rho at n = 5 (all 120 rank permutations)
    null = np.array([stats.spearmanr(range(5), q)[0] for q in itertools.permutations(range(5))])
    lo, hi = np.percentile(null, [2.5, 97.5])
    V["band"] = (float(lo), float(hi))
    V["p_ge_07"] = float(np.mean(np.abs(null) >= 0.7 - 1e-9))
    V["p_ge_09"] = float(np.mean(np.abs(null) >= 0.9 - 1e-9))

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    a = df[df.ok].copy()
    a["emb"] = list(model.encode(a.reaction.tolist(), normalize_embeddings=True))
    m = a[a.replicate == 1]

    def pair_sims(g):
        E = np.vstack(g.emb)
        return (E @ E.T)[np.triu_indices(len(E), 1)]

    sim = {}
    sim["within numeric"] = pair_sims(m[m.condition == "numeric"])
    sim["within prose"] = pair_sims(m[m.condition == "prose"])
    P = m.pivot(index="persona_id", columns="condition", values="emb").dropna()
    sim["same persona"] = np.array([float(x @ y) for x, y in zip(P.numeric, P.prose)])
    R = a.pivot(index="instance_id", columns="replicate", values="emb").dropna()
    sim["pooled resample"] = np.array([float(x @ y) for x, y in zip(R[1], R[2])])
    for c in ("numeric", "prose"):
        sim[f"identical {c}"] = pair_sims(m[(m.condition == c) & (m.trait_value == 0.5)])
    V["sim"] = {k: (float(v.mean()), len(v)) for k, v in sim.items()}
    return V


# ------------------------------------------------------------------ cross-check against the poster content map
SPEC = {
    "neutral": {"numeric": [6, 6, 7, 8, 8], "prose": [8, 8, 8, 8, 8]},
    "hist": {"numeric": {6: 4, 7: 5, 8: 14}, "prose": {4: 1, 6: 4, 7: 1, 8: 17, 9: 2}},
    "modal": {"numeric": 0.60, "prose": 0.68},
    "rho": {"agreeableness": (0.63, 0.78), "conscientiousness": (-0.22, -0.78), "extraversion": (0.58, 0.89),
            "neuroticism": (0.71, None), "openness": (0.29, 0.67)},
    "sim": {"within numeric": (0.644, 300), "within prose": (0.615, 300), "same persona": (0.634, 25),
            "pooled resample": (0.748, 10), "identical numeric": (0.572, 10), "identical prose": (0.829, 10)},
    "band": 0.7,
}
APPROVED = {   # known disagreements the user has signed off on ("go"): the data wins
    "hist.numeric": "section 4 sums to 23 (strict-parse leftovers); data has all 25 rows",
    "band": "section 4 says 'roughly +/-0.7'; the exact permutation range at n = 5 is +/-0.9",
}


def cross_check(V):
    bad = []
    for c in ("numeric", "prose"):
        if V["neutral"][c] != SPEC["neutral"][c]:
            bad.append((f"neutral.{c}", SPEC["neutral"][c], V["neutral"][c]))
        if V["distinct_neutral_prompts"][c] != 1:
            bad.append((f"neutral prompts identical.{c}", 1, V["distinct_neutral_prompts"][c]))
        if V["hist"][c] != SPEC["hist"][c]:
            bad.append((f"hist.{c}", SPEC["hist"][c], V["hist"][c]))
        if abs(V["modal"][c] - SPEC["modal"][c]) > 0.005:
            bad.append((f"modal.{c}", SPEC["modal"][c], round(V["modal"][c], 3)))
    for t, (rn, rp) in SPEC["rho"].items():
        for c, want in (("numeric", rn), ("prose", rp)):
            got = V["rho"][t][c]
            if want is None:
                if not np.isnan(got):
                    bad.append((f"rho.{t}.{c}", "n/a", round(got, 3)))
            elif np.isnan(got) or abs(got - want) > 0.005:
                bad.append((f"rho.{t}.{c}", want, got))
    for k, (want, n) in SPEC["sim"].items():
        got, gn = V["sim"][k]
        if abs(got - want) > 0.0005 or gn != n:
            bad.append((f"sim.{k}", (want, n), (round(got, 3), gn)))
    if abs(V["band"][1] - SPEC["band"]) > 0.05:
        bad.append(("band", SPEC["band"], round(V["band"][1], 3)))

    print("\n=== cross-check against section 4 ===")
    unapproved = []
    for key, want, got in bad:
        tag = next((k for k in APPROVED if key.startswith(k)), None)
        if tag:
            print(f"  APPROVED DEVIATION  {key}: spec {want} -> data {got}   ({APPROVED[tag]})")
        else:
            print(f"  MISMATCH            {key}: spec {want} -> data {got}")
            unapproved.append(key)
    if not bad:
        print("  all values agree with section 4")
    if unapproved:
        sys.exit(f"\nSTOP: unapproved disagreement(s): {unapproved}. Nothing drawn.")
    min_p = np.nanmin([V["p_exact"][t][c] for t in V["traits"] for c in ("numeric", "prose")])
    print(f"  exact-permutation p, smallest of 9 cells = {min_p:.3f}"
          + ("  (no cell reaches p < 0.05)" if min_p >= 0.05 else "  (!! a cell DOES reach p < 0.05)"))
    return min_p


# ------------------------------------------------------------------ drawing helpers
def make(fig_no, name, rect_in):
    (W, H), _ = SIZES[name]
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor(BG[fig_no])
    l, b, w, h = rect_in
    ax = fig.add_axes([l / W, b / H, w / W, h / H])
    ax.set_facecolor(BG[fig_no])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_FAINT)
        ax.spines[s].set_linewidth(1.2)
    ax.tick_params(length=4, width=1.2, labelsize=T_TICK, pad=4)
    return fig, ax


def dots(ax, xs, ys, kind, diam_in):
    s = (diam_in * 72) ** 2
    if kind == "numeric":
        ax.scatter(xs, ys, s=s, facecolors=NUMERIC, edgecolors=NUMERIC, linewidths=2, zorder=4)
    else:
        ax.scatter(xs, ys, s=s, facecolors=BG[1], edgecolors=PROSE, linewidths=2.4, linestyles=[DASH], zorder=4)


def audit(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches() * DPI
    items = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    problems = []
    for t in items:
        if t.get_fontsize() < T_MIN - 1e-6:
            problems.append(f"font {t.get_fontsize()}pt < {T_MIN}: {t.get_text()!r}")
        bb = t.get_window_extent(r)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            problems.append(f"outside figure: {t.get_text()!r}")
    for a, b in itertools.combinations(items, 2):
        ba, bb_ = a.get_window_extent(r), b.get_window_extent(r)
        ix = min(ba.x1, bb_.x1) - max(ba.x0, bb_.x0)
        iy = min(ba.y1, bb_.y1) - max(ba.y0, bb_.y0)
        if ix > 2 and iy > 2:
            problems.append(f"text overlap ({ix / DPI:.2f} x {iy / DPI:.2f} in): {a.get_text()!r} / {b.get_text()!r}")
    return problems


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, facecolor=fig.get_facecolor(), transparent=False)   # no bbox_inches
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1
def fig1(V):
    name = "fig1_noise_floor.png"
    L, B, AW, AH = 0.30, 0.92, 9.26, 3.93
    fig, ax = make(1, name, (L, B, AW, AH))
    ax.set_xlim(4.4, 10.4)
    ax.set_ylim(0, AH)                                   # y data == inches, so dot spacing is exact
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(4, 11))
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=RULE, linewidth=0.8)
    ax.set_xlabel("Rating", fontsize=T_AXIS, fontfamily=FONTS["label"], labelpad=6)

    D, PITCH = 0.31, 0.36

    def stack(vals, base):
        xs, ys, seen = [], [], Counter()
        for v in sorted(vals):
            xs.append(v)
            ys.append(base + PITCH * seen[v])
            seen[v] += 1
        return xs, ys

    nx, ny = stack(V["neutral"]["numeric"], 2.95)
    px, py = stack(V["neutral"]["prose"], 0.30)
    ax.axhline(2.20, color=RULE, linewidth=0.8, zorder=1)
    dots(ax, nx, ny, "numeric", D)
    dots(ax, px, py, "prose", D)

    lab = dict(fontsize=T_CAT, fontfamily=FONTS["label"], va="bottom", ha="left")
    ax.text(4.5, 3.55, "Numeric — identical prompts", color=NUMERIC, **lab)
    ax.text(4.5, 1.76, "Prose — identical prompts", color=PROSE, **lab)

    # range bracket under the numeric row: three values vs one value, made literal
    lo, hi = min(V["neutral"]["numeric"]), max(V["neutral"]["numeric"])
    by = 2.72
    ax.plot([lo, lo, hi, hi], [by + 0.09, by, by, by + 0.09], color=INK_FAINT, linewidth=1.8, zorder=2, solid_capstyle="butt")
    ax.text((lo + hi) / 2, by - 0.10, f"3 different values ({lo} → {hi})", ha="center", va="top",
            fontsize=T_TICK, color=INK_SOFT)
    ax.text(7.80, py[2], "1 value", ha="right", va="center", fontsize=T_TICK, color=INK_SOFT)

    sd = {c: float(np.std(V["neutral"][c], ddof=1)) for c in ("numeric", "prose")}
    V["_sd"] = sd
    ax.text(9.05, np.mean(ny), f"sd = {sd['numeric']:.1f}", color=NUMERIC, fontsize=T_ANNOT, fontweight="bold",
            fontfamily=FONTS["num"], va="center")
    ax.text(9.05, np.mean(py), f"sd = {sd['prose']:.1f}", color=PROSE, fontsize=T_ANNOT, fontweight="bold",
            fontfamily=FONTS["num"], va="center")
    return fig, name


# ------------------------------------------------------------------ Fig 2
def fig2(V):
    name = "fig2_distributions.png"
    fig, ax = make(2, name, (0.85, 0.66, 8.86, 1.93))
    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(0, 22.5)
    ax.set_xticks(range(1, 11))
    ax.set_yticks([0, 10, 20])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=RULE, linewidth=0.8)
    ax.set_xlabel("Rating", fontsize=T_AXIS, fontfamily=FONTS["label"], labelpad=4)
    ax.set_ylabel("Count", fontsize=T_AXIS, fontfamily=FONTS["label"], labelpad=6)

    xs = np.arange(1, 11)
    bw, off = 0.34, 0.19
    nc = np.array([V["hist"]["numeric"].get(int(r), 0) for r in xs])
    pc = np.array([V["hist"]["prose"].get(int(r), 0) for r in xs])
    m = nc > 0
    ax.bar(xs[m] - off, nc[m], width=bw, color=NUMERIC, edgecolor=NUMERIC, linewidth=1.5, zorder=3)
    m = pc > 0
    ax.bar(xs[m] + off, pc[m], width=bw, facecolor=BG[2], edgecolor=PROSE, linewidth=2.2, linestyle=DASH, zorder=3)

    n = V["n"]["numeric"]
    lim = 0.70 * n
    ax.axhline(lim, color=INK_SOFT, linewidth=1.6, linestyle=(0, (5, 3)), zorder=2)
    ax.text(0.55, lim + 0.5, f"70% limit ({lim:.1f} of {n})", fontsize=T_TICK, color=INK_SOFT, va="bottom", ha="left",
            zorder=5, bbox=dict(facecolor=BG[2], edgecolor="none", pad=1.5))   # masks the y = 20 gridline behind it

    # modal-share labels beside the tallest bars (above them would collide with the limit line)
    nm, pm = int(nc.argmax()), int(pc.argmax())
    ax.text(xs[nm] - off - bw / 2 - 0.08, nc[nm] - 1.2, f"{V['modal']['numeric']:.0%}", ha="right", va="center",
            fontsize=T_ANNOT, fontweight="bold", color=NUMERIC, fontfamily=FONTS["num"])
    ax.text(xs[pm] + off + bw / 2 + 0.08, pc[pm] - 1.2, f"{V['modal']['prose']:.0%}", ha="left", va="center",
            fontsize=T_ANNOT, fontweight="bold", color=PROSE, fontfamily=FONTS["num"])

    # direct series labels in the empty left half
    ax.add_patch(Rectangle((1.2, 11.2), 0.5, 2.2, facecolor=NUMERIC, edgecolor=NUMERIC, linewidth=1.5, zorder=3))
    ax.text(1.9, 12.3, "Numeric", va="center", fontsize=T_CAT, color=NUMERIC, fontfamily=FONTS["label"])
    ax.add_patch(Rectangle((1.2, 7.4), 0.5, 2.2, facecolor=BG[2], edgecolor=PROSE, linewidth=2.2, linestyle=DASH, zorder=3))
    ax.text(1.9, 8.5, "Prose", va="center", fontsize=T_CAT, color=PROSE, fontfamily=FONTS["label"])
    return fig, name


# ------------------------------------------------------------------ Fig 3
def wrap(text, size, max_w, weight="normal"):
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if cur and text_w_in(trial, size, weight) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    return lines


def fig3(V, min_p):
    name = "fig3_trait_signal.png"
    L, B, AW, AH = 0.72, 0.45, 8.99, 1.65
    fig, ax = make(3, name, (L, B, AW, AH))
    YL = 1.08
    ax.set_xlim(0, AW)                                   # x data == inches
    ax.set_ylim(-YL, YL)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks([-1, 0, 1])
    ax.set_ylabel("Spearman ρ", fontsize=T_AXIS, fontfamily=FONTS["label"], labelpad=6)

    lo, hi = V["band"]
    ax.axhspan(lo, hi, color=BAND, zorder=0, linewidth=0)
    ax.axhline(0, color=RULE, linewidth=1.2, zorder=1)

    traits = V["traits"]
    wl = [text_w_in(t.capitalize(), T_CAT, family=FONTS["label"]) for t in traits]
    gap = (AW - sum(wl)) / len(traits)
    if gap < 0.12:
        raise SystemExit(f"Fig 3: trait labels at {T_CAT} pt do not fit across {AW:.2f} in (gap {gap:.2f} in)")
    centers, x = [], 0.0
    for w in wl:
        centers.append(x + (w + gap) / 2)
        x += w + gap

    D, HALF = 0.19, 0.30
    for t, c in zip(traits, centers):
        rn, rp = V["rho"][t]["numeric"], V["rho"][t]["prose"]
        ax.annotate(t.capitalize(), xy=(c, 0), xycoords=("data", "axes fraction"), xytext=(0, -7),
                    textcoords="offset points", ha="center", va="top", fontsize=T_CAT, color=INK,
                    fontfamily=FONTS["label"], annotation_clip=False)
        if not np.isnan(rp):
            ax.plot([c - HALF, c + HALF], [rn, rp], color=INK_FAINT, linewidth=2, zorder=2)
            dots(ax, [c - HALF], [rn], "numeric", D)
            dots(ax, [c + HALF], [rp], "prose", D)
        else:
            dots(ax, [c - HALF], [rn], "numeric", D)
            # prose rho is undefined (all ratings identical): break the slope and say so, in a dashed "prose" box
            bx, by, bw_, bh = c + 0.05, 0.0, 1.30, 0.70
            ax.plot([c - HALF, c - 0.08], [rn, by + bh / 2 + 0.06], color=INK_FAINT, linewidth=2, linestyle=(0, (1, 2)), zorder=2)
            ax.add_patch(FancyBboxPatch((bx - bw_ / 2, by - bh / 2), bw_, bh, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=BG[3], edgecolor=PROSE, linewidth=2, linestyle=DASH, zorder=3))
            ax.text(bx, by, "n/a —\nno variance", ha="center", va="center", fontsize=T_TICK, color=PROSE,
                    linespacing=1.05, zorder=4)

    # column key, once, under the first slope
    c0 = centers[0]
    ax.text(c0 - HALF + 0.31, 0.40, "numeric", ha="right", va="top", fontsize=T_TICK, color=NUMERIC, fontweight="bold")
    ax.text(c0 + HALF - 0.22, 0.40, "prose", ha="left", va="top", fontsize=T_TICK, color=PROSE, fontweight="bold")

    # notes in the empty lower-right region (groups 3-5 have no points below rho = 0.29)
    x0 = centers[2] - (wl[2] + gap) / 2 + 0.1
    region_w = AW - x0 - 0.05
    note1 = f"Grey band: 95% chance range for n = 5 (±{hi:.1f})"
    note2 = ("No cell reaches p < 0.05 (exact permutation)" if min_p >= 0.05
             else f"Smallest exact-permutation p = {min_p:.3f}")
    ys = -0.97
    for note in (note2, note1):
        for ln in reversed(wrap(note, T_MIN, region_w)):
            ax.text(x0, ys, ln, ha="left", va="bottom", fontsize=T_MIN, color=INK_SOFT, zorder=4)
            ys += 0.27
    V["_fig3_layout"] = dict(gap=gap, centers=centers, notes_x0=x0, notes_w=region_w)
    return fig, name


# ------------------------------------------------------------------ Fig 4
def fig4(V):
    name = "fig4_similarity.png"
    rows = [  # argument reads top to bottom: the test, its context, then the floors it must beat
        ("same persona", "Same persona, numeric vs. prose", "test"),
        ("within numeric", "Within numeric", "numeric"),
        ("within prose", "Within prose", "prose"),
        ("identical numeric", "Identical numeric prompts", "numeric"),
        ("identical prose", "Identical prose prompts", "prose"),
        ("pooled resample", "Pooled resample floor", "faint"),
    ]
    N_SIZE = T_TICK
    lab_w = max(text_w_in(lbl, T_CAT, "bold" if kind == "test" else "normal", FONTS["label"]) +
                text_w_in(f"  (n = {V['sim'][k][1]})", N_SIZE) for k, lbl, kind in rows)
    L = lab_w + 0.28
    B, TOP = 0.66, 0.36
    AW, AH = 9.81 - L - 0.28, 2.46 - B - TOP
    fig, ax = make(4, name, (L, B, AW, AH))
    X0, X1 = 0.5, 0.9
    ax.set_xlim(X0, X1)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9"])
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=RULE, linewidth=0.8)
    ax.set_xlabel("Mean cosine similarity (axis starts at 0.5)", fontsize=T_AXIS, loc="right",
                  fontfamily=FONTS["label"], labelpad=3)      # right-aligned so it can run left under the row labels

    fl_n, fl_p = V["sim"]["identical numeric"][0], V["sim"]["identical prose"][0]
    ax.axvline(fl_n, color=NUMERIC, linewidth=2.6, zorder=2, ymin=0, ymax=1.0)
    ax.axvline(fl_p, color=PROSE, linewidth=2.6, linestyle=(0, (3, 1.6)), zorder=2, ymin=0, ymax=1.0)
    top = dict(xycoords=("data", "axes fraction"), textcoords="offset points", va="bottom", fontsize=T_ANNOT,
               fontweight="bold", annotation_clip=False)
    ax.annotate(f"numeric floor {fl_n:.3f}", xy=(fl_n, 1.0), xytext=(-5, 3), ha="right", color=NUMERIC, **top)
    ax.annotate(f"prose floor {fl_p:.3f}", xy=(fl_p, 1.0), xytext=(-5, 3), ha="right", color=PROSE, **top)

    BH = 0.52
    for i, (k, lbl, kind) in enumerate(rows):
        v, n = V["sim"][k]
        w = v - X0
        if kind == "numeric":
            ax.barh(i, w, left=X0, height=BH, color=NUMERIC, edgecolor=NUMERIC, linewidth=1.5, zorder=3)
        elif kind == "prose":
            ax.barh(i, w, left=X0, height=BH, facecolor=BG[4], edgecolor=PROSE, linewidth=2.2, linestyle=DASH, zorder=3)
        elif kind == "test":
            ax.barh(i, w, left=X0, height=BH, facecolor=INK_SOFT, edgecolor=INK, linewidth=3.2, zorder=3)
        else:
            ax.barh(i, w, left=X0, height=BH, facecolor=BG[4], edgecolor=INK_FAINT, linewidth=1.6, zorder=3, hatch="////")
        faint = kind == "faint"
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", ha="left", fontsize=T_TICK,
                fontweight="bold" if kind == "test" else "normal", fontfamily=FONTS["num"],
                color=INK_FAINT if faint else INK, zorder=5)
        # row label (right-aligned against the axes) + n in INK_FAINT
        n_txt = f"  (n = {n})"
        n_pts = text_w_in(n_txt, N_SIZE) * 72
        ax.annotate(n_txt, xy=(0, i), xycoords=("axes fraction", "data"), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=N_SIZE, color=INK_FAINT, annotation_clip=False)
        ax.annotate(lbl, xy=(0, i), xycoords=("axes fraction", "data"), xytext=(-8 - n_pts, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=T_CAT,
                    fontweight="bold" if kind == "test" else "normal", fontfamily=FONTS["label"],
                    color=INK_FAINT if faint else INK, annotation_clip=False)
    V["_fig4_layout"] = dict(left_margin=L, plot_w=AW, plot_h=AH, row_pitch=AH / len(rows))
    return fig, name


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compute and cross-check only; draw nothing")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    print(f"data: {RESULTS.relative_to(ROOT)}  ({'lenient parser from analyze_pilot.py'})")
    V = compute()
    print(f"rows {V['n_rows']}, parsed {V['n_ok']}")
    min_p = cross_check(V)
    if args.check:
        return

    built = [fig1(V), fig2(V), fig3(V, min_p), fig4(V)]
    report, all_ok = [], True
    for fig, name in built:
        problems = audit(fig, name)
        save(fig, name)
        (W, H), want = SIZES[name]
        got = Image.open(OUT / name).size
        ok = got == want
        all_ok &= ok
        report.append((name, want, got, ok, problems))

    print("\n=== values used ===")
    print(f"Fig 1  numeric {V['neutral']['numeric']} (sd {V['_sd']['numeric']:.1f}) | prose {V['neutral']['prose']} (sd {V['_sd']['prose']:.1f})"
          f" | distinct neutral prompts per condition: {V['distinct_neutral_prompts']}")
    print(f"Fig 2  numeric {V['hist']['numeric']} (n={V['n']['numeric']}, modal {V['modal']['numeric']:.0%}) | "
          f"prose {V['hist']['prose']} (n={V['n']['prose']}, modal {V['modal']['prose']:.0%}) | limit 70%")
    print(f"Fig 3  chance band ±{V['band'][1]:.2f} (P(|rho|>=0.7)={V['p_ge_07']:.1%}, P(|rho|>=0.9)={V['p_ge_09']:.1%}); rho (exact perm p):")
    for t in V["traits"]:
        f = lambda c: "n/a" if np.isnan(V["rho"][t][c]) else f"{V['rho'][t][c]:+.2f} (p={V['p_exact'][t][c]:.2f})"
        print(f"         {t:18s} numeric {f('numeric'):18s} prose {f('prose')}")
    print("Fig 4  " + " | ".join(f"{k} {v[0]:.3f} (n={v[1]})" for k, v in V["sim"].items()))

    print("\n=== saved sizes ===")
    for name, want, got, ok, problems in report:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {got[0]} x {got[1]} px (required {want[0]} x {want[1]})")
    print("\n=== layout audit (text overlaps / overflow / <14 pt) ===")
    for name, *_, problems in report:
        print(f"  {name}: {'clean' if not problems else ''}")
        for p in problems:
            print(f"      - {p}")
    print("\n  fig3 layout:", {k: (np.round(v, 2).tolist() if not isinstance(v, float) else round(v, 2))
                                 for k, v in V["_fig3_layout"].items()})
    print("  fig4 layout:", {k: round(v, 2) for k, v in V["_fig4_layout"].items()})
    if not all_ok:
        sys.exit("one or more figures have the wrong pixel size")


if __name__ == "__main__":
    main()
