"""Design 6: the Table IX scorecard as small-multiple radars, one per solution.

Full-width figure. Pipeline parallelism is filled as a fan over its measured spokes, the GPU header says "values as
in Table IX", and variant B adds dimension arcs in the Fig. 1 colours, read from figures/fig_chain.tex.

Every plotted value is read from ../scorecard_data.json (a machine-readable copy of Table IX) and cross-checked
against generated/tab_scorecard.tex and generated/NUMBERS_v2.json; the script stops on any disagreement. The
caveat facts in the caption (the DDP run lengths, the scale and platform of each PPSE_ss value, the extrapolated
power) are read from NUMBERS_v2.json, scorecard_data.json and analysis/gpu_energy.csv, and the generated caption is
written to caption_generated.txt.

Outputs: design6_A.pdf/.png (no dimension arcs), design6_B.pdf/.png (dimension arcs), caption_generated.txt

The GPU panels carry a U spoke (reference efficiency, "usefulness_U" of
scorecard_data.json), in the Usefulness colour of fig_chain.tex (cUse); the CPU panels do not (on CPU, U equals E_ss).
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper_values"                # generated/, figures/, main.pdf
ANALYSIS = HERE.parents[1] / "data" / "derived"
SC = json.loads((HERE / "scorecard_data.json").read_text(encoding="utf-8"))
N2 = json.loads((PAPER / "generated" / "NUMBERS_v2.json").read_text(encoding="utf-8"))
TAB = (PAPER / "generated" / "tab_scorecard.tex").read_text(encoding="utf-8")
CHAIN = (PAPER / "figures" / "fig_chain.tex").read_text(encoding="utf-8")
ENERGY_CSV = list(csv.DictReader((ANALYSIS / "gpu_energy.csv").open(encoding="utf-8")))

ROWS = {r["solution"]: r for r in SC["scorecard"]}
GPU_KEY = {"Data parallel (DDP)": "DDP", "Tensor parallel (MLP split)": "TP", "Pipeline parallel": "PP",
           "FSDP2": "FSDP2", "Megatron Core": "Megatron Core", "JAX": "JAX"}
TAB_NAME = {"Data parallel (DDP)": "DDP"}

MIN_PT = 8.0                                     # smallest text size at print size (figure is printed 1:1)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": MIN_PT, "pdf.fonttype": 42, "ps.fonttype": 42,
})
ACCENT = {"CPU library": "#0072B2", "GPU training method": "#D55E00"}
OTHER = "#c4c4c4"
WEB = "#e0e0e0"
RIM = "#6e6e6e"
INK = "#1a1a1a"
MUTED = "#555555"

# Fig. 1 colours, read from the TikZ source of Fig. 1
_TEXCOL = dict(re.findall(r"\\definecolor\{(\w+)\}\{HTML\}\{([0-9A-Fa-f]{6})\}", CHAIN))
DIM_COL = {"Performance": "#" + _TEXCOL["cPerf"], "Scalability": "#" + _TEXCOL["cScal"],
           "Portability": "#" + _TEXCOL["cPort"], "Usefulness": "#" + _TEXCOL["cUse"],
           "Sustainability": "#" + _TEXCOL["cSust"]}

# Spokes, clockwise from the top: (key, label, dimension)
CPU_AXES = [
    ("E_ss", r"$E_{\mathrm{ss}}$", "Performance"),
    ("E_sess", r"$E_{\mathrm{sess}}$", "Performance"),
    ("S_log", r"$S_{\log}$", "Scalability"),
    ("coverage", "Compat.", "Portability"),   # Table XII's Compatibility; "Compatibility" touched the CPU panels' neighbours (0.3 to 0.7 pt)
    ("C_cons", r"$C_{\mathrm{cons}}$", "Portability"),
    ("eta_work", r"$\eta_{\mathrm{work}}$", "Sustainability"),
]
GPU_AXES = [
    ("E_ss", r"$E_{\mathrm{ss}}$", "Performance"),
    ("E_sess", r"$E_{\mathrm{sess}}$", "Performance"),
    ("S_log", r"$S_{\log}$", "Scalability"),
    ("coverage", "Compat.", "Portability"),   # Table XII's Compatibility; "Compatibility" touched the CPU panels' neighbours (0.3 to 0.7 pt)
    ("C_cons", r"$C_{\mathrm{cons}}$", "Portability"),
    ("usefulness_U", r"$U$", "Usefulness"),   # reference efficiency, GPU panels only
    ("PPSE_ss", r"$\mathit{PPSE}_{\mathrm{ss}}$", "Sustainability"),
    ("PPSE_sess", r"$\mathit{PPSE}_{\mathrm{sess}}$", "Sustainability"),
]


# ----------------------------------------------------------------------------------------------
# Data access and the not-comparable flags (all derived from the data files)
# ----------------------------------------------------------------------------------------------
def value(row, key):
    """(low, high, state): state 'ok', 'nm' (null, not measured) or 'na' (does not apply)."""
    if key == "coverage":
        lo, hi = row["native_share"], row["completed_share"]
        return (None, None, "nm") if lo is None else (float(lo), float(hi), "ok")
    v = row[key]
    if v is None:
        return None, None, "nm"
    if v == "not_applicable":
        return None, None, "na"
    # a value above the ideal of 1 (whole-run retention or energy gain) is drawn on the outer ring, as Table IX caps
    # its shading at 1
    if isinstance(v, list):
        return min(float(v[0]), 1.0), min(float(v[1]), 1.0), "ok"
    return min(float(v), 1.0), min(float(v), 1.0), "ok"


def deepspeed_ppse_sess(row):
    """PPSE_sess taken from the DeepSpeed H100 eight-GPU whole-run value (Table IX: not comparable)."""
    g = N2["gpu_scorecard"].get(GPU_KEY.get(row["solution"], ""), {})
    return "PPSE_sess_8gpu" in g and row["PPSE_sess"] == g["PPSE_sess_8gpu"]


def archived_e_sess(row):
    """Data parallelism's E_sess comes from archived whole-run times (NUMBERS_v2 'ddp_sess_source')."""
    return GPU_KEY.get(row["solution"]) == "DDP" and "archived" in N2["ddp_sess_source"]


NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def words(n):
    return NUM.get(n, str(n))


def ppse_ss_source(row):
    """Where a GPU row's PPSE_ss was measured: (platform, scale, unit, extrapolated power?)."""
    v = row["PPSE_ss"]
    for r in SC["gpu_per_scale_rows_oct2026"]:
        if r["row_type"] == "energy" and r.get("PPSE_ss") and abs(float(r["PPSE_ss"]) - v) < 1e-12:
            platform = " ".join(r["lane"].split()[:2])
            unit = "stages" if r["method"] == "PP" else "GPUs"
            return platform, int(r["scale"]), unit, False
    for r in ENERGY_CSV:
        if r["row_type"] == "ladder_scale" and r["PPSE_P"] and abs(float(r["PPSE_P"]) - v) < 1e-12:
            platform = " ".join(r["ladder"].split()[:2])
            return platform, int(r["ranks"]), "GPUs", r["power_extrapolated"] == "True"
    raise ValueError(f"no source row for PPSE_ss of {row['solution']}")


def ppse_sess_platform(row):
    if deepspeed_ppse_sess(row):
        return "DeepSpeed H100"
    return ppse_ss_source(row)[0]


# ----------------------------------------------------------------------------------------------
# Cross-check against Table IX and NUMBERS_v2 (stops on any disagreement)
# ----------------------------------------------------------------------------------------------
def table_ix_rows():
    """Table IX cells per solution: [name, rank, E_sess, rho, S_log, native, C_cons, eta_work, PPSE_ss, PPSE_sess,
    'changes; packages']. Read from generated/tab_scorecard.tex when it holds Table IX; otherwise (the file
    was overwritten by make_artifacts.py) read Table IX as typeset in main.pdf."""
    cell = re.compile(r"\\cellcolor\{[^}]*\}")
    tab = {}
    for line in TAB.splitlines():
        if line.count("&") == 13 and line.rstrip().endswith("\\\\"):  # the U column is included
            parts = [cell.sub("", p).strip() for p in line.rstrip()[:-2].split("&")]
            if parts[0] != "Solution":
                tab[parts[0]] = parts
    if len(tab) == 10:
        return tab, "generated/tab_scorecard.tex"
    import fitz  # PyMuPDF
    from collections import defaultdict
    doc = fitz.open(PAPER / "main.pdf")
    page = next(pg for pg in doc if "SCORECARD OF THE CPU" in pg.get_text().upper())
    lines = defaultdict(list)
    for w in page.get_text("words"):
        lines[round(w[1])].append((w[0], w[4]))
    names = [TAB_NAME.get(s, s) for s in ROWS]
    for y in sorted(lines):
        toks = [t for _, t in sorted(lines[y])]
        for nm in names:
            k = len(nm.split())
            if toks[:k] == nm.split() and len(toks) == k + 12:
                rest = [t.replace("–", "--") for t in toks[k:]]
                tab[nm] = [nm] + rest[:10] + [rest[10] + " " + rest[11]]
    assert len(tab) == 10, sorted(tab)
    return tab, "Table IX in main.pdf"


def check_against_sources():
    n = 0
    tab, TAB_SRC = table_ix_rows()
    # Table IX: name, rank, kTok/s per GPU, E_sess, rho, S_log, native share, C_cons, eta_work, PPSE_ss,
    # PPSE_sess, changes; packages
    cols = {"E_sess": 4, "retention_rho": 5, "S_log": 6, "native_share": 7, "C_cons": 8, "eta_work": 9,
            "PPSE_ss": 10, "PPSE_sess": 11, "usefulness_U": 13}   # share of peak is column 3; U is 13
    for sol, row in ROWS.items():
        t = tab[TAB_NAME.get(sol, sol)]
        if row["steady_state_speedup_rank"] is None:   # not ranked: N/M, or a dash once it has data but no rank
            assert t[1] in ("N/M", "--"), (sol, t[1])
        else:
            assert t[1].rstrip("=") == str(row["steady_state_speedup_rank"]), (sol, t[1])
        for key, ci in cols.items():
            v, txt = row[key], t[ci]
            if v is None:
                assert txt == "N/M", (sol, key, txt)
            elif v == "not_applicable":
                assert txt == "--", (sol, key, txt)
            elif isinstance(v, list):
                lo, hi = (float(x) for x in txt.split("--"))
                assert (round(v[0], 2), round(v[1], 2)) == (lo, hi), (sol, key, v, txt)
            else:
                assert f"{v:.2f}" == txt, (sol, key, v, txt)
            n += 1
        ch, pk = (int(x.strip().lstrip("+")) for x in t[12].split(";"))
        assert (ch, pk) == (row["changes"], row["added_packages"]), (sol, t[12])
        n += 3
    for b in ("Loky", "Threading", "Dask", "Ray"):
        assert ROWS[b]["E_ss"] == N2["cpu"][f"Lonestar6_{b.lower()}_112"]["E_ss"]
        n += 1
    for sol, k in GPU_KEY.items():
        assert ROWS[sol]["completed_share"] == N2["port_configs"][k]["completed_share"]  # per configuration
        n += 1
        if k in N2["gpu_perf_x4"]:
            assert ROWS[sol]["E_ss"] == N2["gpu_perf_x4"][k]["E_ss"]
            n += 1
    for fam in ACCENT:   # the E_ss spoke is the speedup-ranking spoke
        ranked = [r for r in SC["scorecard"] if r["family"] == fam and r["steady_state_speedup_rank"]]
        order = sorted(ranked, key=lambda r: -r["E_ss"])
        rk = [r["steady_state_speedup_rank"] for r in order]
        assert not rk or (rk == sorted(rk) and rk[0] == 1), fam   # ties share a rank
    return n, TAB_SRC


# ----------------------------------------------------------------------------------------------
# Geometry and drawing
# ----------------------------------------------------------------------------------------------
def angles(n):
    return np.deg2rad(90.0 - 360.0 * np.arange(n) / n)


def xy(r, th):
    return r * np.cos(th), r * np.sin(th)


def measured_runs(ok):
    """Cyclic runs of consecutive measured spokes. Returns (runs, complete)."""
    n = len(ok)
    if all(ok):
        return [list(range(n))], True
    start = next(i for i in range(n) if not ok[i])
    runs, cur = [], []
    for s in range(1, n + 1):
        i = (start + s) % n
        if ok[i]:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs, False


def draw_web(ax, axes, ring_labels, arcs, emphasize_ess=True):
    n = len(axes)
    th = angles(n)
    for r in (0.25, 0.5, 0.75):
        px, py = xy(r, np.r_[th, th[:1]])
        ax.plot(px, py, color=WEB, lw=0.45, zorder=1)
    px, py = xy(1.0, np.r_[th, th[:1]])
    ax.plot(px, py, color=RIM, lw=0.7, zorder=2)
    for i, (key, lab, _) in enumerate(axes):
        x1, y1 = xy(1.0, th[i])
        if key == "E_ss" and emphasize_ess:
            ax.plot([0, x1], [0, y1], color=INK, lw=0.9, zorder=3.5, solid_capstyle="butt")
        else:
            ax.plot([0, x1], [0, y1], color=WEB, lw=0.45, zorder=1)
        c, s = np.cos(th[i]), np.sin(th[i])
        lx, ly = xy(1.17, th[i])
        ha = "left" if c > 0.3 else ("right" if c < -0.3 else "center")
        va = "bottom" if s > 0.3 else ("top" if s < -0.3 else "center")
        if SHOW_VALUES and VALUES_AT_LABEL and CURRENT_ROW is not None:
            v = value(CURRENT_ROW, key)          # the spoke's value beside its name (lowest of a band)
            if v[2] == "ok":
                vt = "1" if v[0] >= 0.995 else f"{v[0]:.2f}"
                if abs(c) <= 0.3:                # top and bottom spokes: one line
                    lab = f"{lab} {vt}"
                elif s < -0.3:                   # lower spokes: the value sits nearer the ring
                    lab = f"{vt}\n{lab}"
                else:
                    lab = f"{lab}\n{vt}"
        ax.text(lx, ly, lab, ha=ha, va=va, fontsize=MIN_PT, color=INK, zorder=6, multialignment=ha if ha != "center" else "center")
    if arcs:   # dimension arcs: a coloured stroke just outside the ideal ring
        fa = 1.075

        def on_edge(k, t):
            p, q = xy(fa, th[k % n]), xy(fa, th[(k + 1) % n])
            return (1 - t) * p[0] + t * q[0], (1 - t) * p[1] + t * q[1]

        groups = []
        for i, (_, _, dim) in enumerate(axes):
            if groups and groups[-1][0] == dim:
                groups[-1][2] = i
            else:
                groups.append([dim, i, i])
        for dim, i, j in groups:
            path = [on_edge(i - 1, 0.6)] + [xy(fa, th[k]) for k in range(i, j + 1)] + [on_edge(j, 0.4)]
            ax.plot(*zip(*path), color=DIM_COL[dim], lw=1.7, solid_capstyle="butt", solid_joinstyle="miter",
                    zorder=2)
    if ring_labels and not SHOW_VALUES:     # the printed values replace the ring numbers
        mid = (th[0] + th[1]) / 2
        for rv, txt in ((0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1")):
            tx, ty = xy(rv, th[0])
            ax.text(tx + 0.05, ty, txt, fontsize=MIN_PT, color=MUTED, ha="left", va="center", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.0", fc="white", ec="none", alpha=0.7))


def draw_other(ax, axes, row):
    th = angles(len(axes))
    vals = [value(row, k) for k, _, _ in axes]
    ok = [v[2] == "ok" for v in vals]
    runs, complete = measured_runs(ok)
    for run in runs:
        seq = run + [run[0]] if complete else run
        px, py = xy(np.array([vals[i][0] for i in seq]), th[seq])
        ax.plot(px, py, color=OTHER, lw=0.5, zorder=2.5, solid_joinstyle="round")


def draw_focal(ax, axes, row, color):
    n = len(axes)
    th = angles(n)
    vals = [value(row, k) for k, _, _ in axes]
    ok = [v[2] == "ok" for v in vals]
    lo = np.array([v[0] if v[2] == "ok" else np.nan for v in vals])
    hi = np.array([v[1] if v[2] == "ok" else np.nan for v in vals])
    assert np.nanmax(hi) <= 1.0, (row["solution"], "a drawn value exceeds 1")
    runs, complete = measured_runs(ok)
    for run in runs:
        # fill: a closed polygon, or a fan from the centre over the measured spokes when some are N/M
        for arr, alpha, z in ((hi, 0.07, 2.6), (lo, 0.15, 2.8)):
            px, py = xy(arr[run], th[run])
            if not complete:
                px, py = np.r_[0.0, px], np.r_[0.0, py]
            ax.fill(px, py, color=color, alpha=alpha, lw=0, zorder=z)
        seq = run + [run[0]] if complete else run
        px, py = xy(lo[seq], th[seq])
        ax.plot(px, py, color=color, lw=1.05, zorder=4, solid_joinstyle="round", solid_capstyle="round")
        if np.any(hi[run] > lo[run]):          # thin edge of the band
            for a, b in zip(seq[:-1], seq[1:]):
                if hi[a] > lo[a] or hi[b] > lo[b]:
                    (xa, ya), (xb, yb) = xy(hi[a], th[a]), xy(hi[b], th[b])
                    ax.plot([xa, xb], [ya, yb], color=color, lw=0.45, alpha=0.7, zorder=3.6)
    pending = []                               # value labels, placed after all points are drawn
    for i in np.where(ok)[0]:
        if hi[i] > lo[i]:                      # range bar along the spoke, with an end tick
            (xa, ya), (xb, yb) = xy(lo[i], th[i]), xy(hi[i], th[i])
            ax.plot([xa, xb], [ya, yb], color=color, lw=2.0, alpha=0.5, zorder=4.2, solid_capstyle="butt")
            px_, py_ = -np.sin(th[i]) * 0.07, np.cos(th[i]) * 0.07
            ax.plot([xb - px_, xb + px_], [yb - py_, yb + py_], color=color, lw=0.8, zorder=4.6)
        key = axes[i][0]
        hollow = key == "PPSE_sess" and deepspeed_ppse_sess(row)
        x0, y0 = xy(lo[i], th[i])
        ax.plot(x0, y0, marker="o", ms=2.7 if hollow else 2.2, mfc="white" if hollow else color, mec=color,
                mew=0.75, zorder=5)
        if SHOW_VALUES and not VALUES_AT_LABEL:  # the value itself, printed on its own spoke
            top = hi[i] if hi[i] > lo[i] else lo[i]
            fmt = lambda v: "1" if v >= 0.995 else f"{v:.2f}"
            if LOWER_LABEL:                      # the lowest value only;
                txt = fmt(lo[i])                 # the band itself stays drawn
                pending.append((i, txt, lo[i], top))
                continue
            else:
                txt = fmt(lo[i]) if hi[i] <= lo[i] else f"{fmt(lo[i])}\u2013{fmt(hi[i])}"
            if LOWER_LABEL:
                pass
            elif hi[i] > lo[i]:                  # a range is long: it goes outside the ring, past the band
                rr = max(hi[i], 0.9) + 0.32 if RANGE_OUTSIDE else max(lo[i] - 0.3, 0.32)
            else:
                rr = top + VAL_GAP if top + VAL_GAP <= VAL_MAX else max(lo[i] - VAL_GAP, 0.12)
            tx, ty = xy(rr, th[i])
            ax.text(tx, ty, txt, fontsize=MIN_PT, color=INK, ha="center", va="center", zorder=8,
                    bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.85))
        if key == "E_sess" and archived_e_sess(row) and SHOW_DAGGER:
            ax.annotate("†", (x0, y0), xytext=(-1.6, -1.2), textcoords="offset points", fontsize=8, color=INK,
                        ha="right", va="top", zorder=7)
    nm_texts = []
    for i in np.where(~np.array(ok))[0]:
        tx, ty = xy(0.55, th[i])
        nm_texts.append(ax.text(tx, ty, "N/M", fontsize=MIN_PT, color=MUTED, style="italic", ha="center",
                                va="center", zorder=7, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none")))
    if pending:
        place_values(ax, th, pending, [xy(lo[i], th[i]) for i in np.where(ok)[0]], nm_texts, row["solution"])


def place_values(ax, th, pending, points, fixed_texts, name):
    """Put each value on its own spoke: first just inside its point (outside when the point is near the centre),
    then further along the same spoke until the label clears every other label, every point and the N/M marks."""
    rend = ax.figure.canvas.get_renderer()
    px_per_pt = ax.figure.dpi / 72.0
    pad = 1.4 * px_per_pt
    obstacles = [t.get_window_extent(rend).expanded(1.0, 1.0) for t in fixed_texts]
    r_pt = 1.4 * px_per_pt
    for (x, y) in points:
        X, Y = ax.transData.transform((x, y))
        obstacles.append(Bbox.from_extents(X - r_pt, Y - r_pt, X + r_pt, Y + r_pt))

    def hits(bb):
        return any(bb.x0 - pad < o.x1 and o.x0 < bb.x1 + pad and bb.y0 - pad < o.y1 and o.y0 < bb.y1 + pad
                   for o in obstacles)

    for i, txt, lo_i, top_i in pending:
        first = lo_i - VAL_GAP if lo_i - VAL_GAP >= VAL_MIN else top_i + VAL_GAP
        other = top_i + VAL_GAP if first < lo_i else lo_i - VAL_GAP
        grid = [round(0.2 + 0.04 * k, 2) for k in range(18)]            # 0.20 .. 0.88 along the same spoke
        cands = [first, other] + sorted(grid, key=lambda c: abs(c - first))
        cands = [c for k, c in enumerate(cands) if 0.2 <= c <= 0.88 and all(abs(c - d) > 0.015 for d in cands[:k])]
        cands = [c for c in cands if abs(c - lo_i) >= 0.12]               # never on top of its own point
        chosen = None
        for rr in cands:
            tx, ty = xy(rr, th[i])
            t = ax.text(tx, ty, txt, fontsize=MIN_PT, color=INK, ha="center", va="center", zorder=8,
                        bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.85))
            bb = t.get_window_extent(rend)
            if not hits(bb):
                chosen = t
                break
            t.remove()
        if chosen is None:                      # nothing clear: keep the first place and report it
            tx, ty = xy(cands[0], th[i])
            chosen = ax.text(tx, ty, txt, fontsize=MIN_PT, color=INK, ha="center", va="center", zorder=8,
                             bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.85))
            print(f"WARNING value label overlaps: {name}, spoke {i}, {txt}")
        obstacles.append(chosen.get_window_extent(rend))


def rank_text(row):
    if row["steady_state_speedup_rank"] is None:
        return "not ranked"
    return f"speedup rank {row['steady_state_speedup_rank']} of {row['rank_among']}"


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def complexity_text(row):
    return f"{plural(row['changes'], 'change')}, {plural(row['added_packages'], 'added package')}"


# ----------------------------------------------------------------------------------------------
# Layout (inches). The figure is printed at 7.16 in, so font sizes are print sizes.
# ----------------------------------------------------------------------------------------------
W = 7.16
MX_L, MX_R, GAP = 0.12, 0.03, 0.28
CW = (W - MX_L - MX_R - GAP) / 5
R_IN = 0.32                     # radar radius (the ideal ring) in inches
LEG_H = 0.44
HEAD = 0.31
UP, DOWN = 0.69, 0.585           # extent of a panel above / below its radar centre (titles, labels, counts)
ROW_GAP = 0.05
H = LEG_H + 0.04 + 2 * (UP + DOWN) + ROW_GAP + HEAD


def panel(fig, cx, cy, axes, row, family_rows, ring_labels, arcs):
    lim = (CW / 2) / R_IN
    ax = fig.add_axes([(cx - CW / 2) / W, (cy - CW / 2) / H, CW / W, CW / H])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_web(ax, axes, ring_labels, arcs)
    for other in family_rows:
        if other is not row:
            draw_other(ax, axes, other)
    draw_focal(ax, axes, row, ACCENT[row["family"]])
    fig.text(cx / W, (cy + UP) / H, row["solution"], ha="center", va="top", fontsize=7.4, fontweight="bold",
             color=INK)
    fig.text(cx / W, (cy + UP - 0.125) / H, rank_text(row), ha="center", va="top", fontsize=MIN_PT, color=MUTED)
    fig.text(cx / W, (cy - R_IN * 1.17 - 0.115) / H, complexity_text(row), ha="center", va="top",
             fontsize=MIN_PT, color=INK)


def by_rank(rows):
    return sorted(rows, key=lambda r: (r["steady_state_speedup_rank"] is None, r["steady_state_speedup_rank"] or 0))


def legend_entries(arcs):
    lo_s, hi_s = N2["ddp_archived_run_s"]
    cpu = Line2D([], [], color=ACCENT["CPU library"], lw=1.05, marker="o", ms=2.2)
    gpu = Line2D([], [], color=ACCENT["GPU training method"], lw=1.05, marker="o", ms=2.2)
    band = (Patch(fc=ACCENT["GPU training method"], alpha=0.12, lw=0),
            Line2D([], [], color=ACCENT["GPU training method"], lw=2.0, alpha=0.5))
    hollow = Line2D([], [], color="none", marker="o", ms=2.9, mfc="white", mec=ACCENT["GPU training method"],
                    mew=0.75)
    dagger = Line2D([], [], color="none", marker="$†$", ms=6.5, mfc=INK, mec=INK, mew=0)
    nm = Line2D([], [], color="none", marker=r"$N/M$", ms=11, mfc=MUTED, mec=MUTED, mew=0)
    e = [
        ((cpu, gpu), "the solution named above the radar"),
        (Line2D([], [], color=OTHER, lw=0.6), "the other solutions in its group"),
        (Line2D([], [], color=INK, lw=0.9), r"$E_{\mathrm{ss}}$: the only value a speedup ranking uses"),
        (band, "band: lowest to highest value seen"),
        (hollow, "hollow point: from another system, do not compare"),
        (dagger, f"from very short runs ({lo_s:.0f} to {hi_s:.0f} s), less precise"),
        (nm, "not measured"),
        (Line2D([], [], color=RIM, lw=0.7), "outer ring: 1, the best possible"),
    ]
    if arcs:
        e.append((tuple(Line2D([], [], color=DIM_COL[d], lw=1.7) for d in DIM_COL),
                  "colours: performance, scalability, portability, energy"))
    return e


def make_figure(variant):
    arcs = variant == "B"
    cpu = by_rank([r for r in SC["scorecard"] if r["family"] == "CPU library"])
    gpu = by_rank([r for r in SC["scorecard"] if r["family"] == "GPU training method"])
    fig = plt.figure(figsize=(W, H))
    cy2 = LEG_H + 0.04 + DOWN
    cy1 = cy2 + DOWN + UP + ROW_GAP
    xg0 = MX_L + 2 * CW + GAP
    fig.text((MX_L + CW) / W, (H - 0.04) / H, "CPU libraries", ha="center", va="top", fontsize=8.2,
             fontweight="bold", color=ACCENT["CPU library"])
    fig.text((MX_L + CW) / W, (H - 0.185) / H, "Lonestar6, 112 workers", ha="center", va="top",
             fontsize=MIN_PT + 0.4, color=MUTED)
    fig.text((xg0 + 1.5 * CW) / W, (H - 0.04) / H, "GPU training methods", ha="center", va="top", fontsize=8.2,
             fontweight="bold", color=ACCENT["GPU training method"])
    fig.text((xg0 + 1.5 * CW) / W, (H - 0.185) / H, "Values as in Table IX", ha="center", va="top",
             fontsize=MIN_PT + 0.4, color=MUTED)
    xd = (MX_L + 2 * CW + GAP / 2) / W
    fig.add_artist(Line2D([xd, xd], [(LEG_H + 0.05) / H, (H - 0.05) / H], color="#d0d0d0", lw=0.6))
    for k, row in enumerate(cpu):
        r_, c_ = divmod(k, 2)
        panel(fig, MX_L + (c_ + 0.5) * CW, cy1 if r_ == 0 else cy2, CPU_AXES, row, cpu, k == 0, arcs)
    for k, row in enumerate(gpu):
        r_, c_ = divmod(k, 3)
        panel(fig, xg0 + (c_ + 0.5) * CW, cy1 if r_ == 0 else cy2, GPU_AXES, row, gpu, k == 0, arcs)
    ent = legend_entries(arcs)
    fig.legend([h for h, _ in ent], [t for _, t in ent], loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=3, frameon=False, fontsize=MIN_PT, handlelength=2.0, columnspacing=1.4, handletextpad=0.5,
               borderaxespad=0.1, labelspacing=0.35, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    fig.add_artist(Line2D([0.01, 0.99], [(LEG_H + 0.02) / H] * 2, color="#d0d0d0", lw=0.6))
    # every text element at least MIN_PT
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_fontsize() < MIN_PT]
    assert not small, small
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"design6_{variant}.{ext}", dpi=200)
    plt.close(fig)


PROSE = {"DDP": "data parallelism", "TP": "tensor parallelism", "PP": "pipeline parallelism",
         "FSDP2": "FSDP2", "Megatron Core": "Megatron Core", "JAX": "JAX"}


def join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def caption():
    """Three-sentence caption; every number and platform in it is read from the data files."""
    lo_s, hi_s = N2["ddp_archived_run_s"]
    gpu = [r for r in SC["scorecard"] if r["family"] == "GPU training method"]       # Table IX order
    unpaired = [PROSE[GPU_KEY[r["solution"]]] for r in gpu if r["PPSE_ss"] is not None and r["PPSE_sess"] is not None
                and ppse_sess_platform(r) != ppse_ss_source(r)[0]]
    if all(u.endswith(" parallelism") for u in unpaired):
        unpaired_txt = join([u.replace(" parallelism", "") for u in unpaired]) + " parallelism"
    else:
        unpaired_txt = join(unpaired)
    groups = {}
    for r in gpu:
        plat, scale, unit, extrap = ppse_ss_source(r)
        text = f"{words(scale)} {plat.split()[0] if unit == 'stages' else plat} {unit}"
        if extrap:
            text += " with power extrapolated from the first node"
        groups.setdefault(text, []).append(PROSE[GPU_KEY[r["solution"]]])
    where = join([f"{t} for {join(w)}" for t, w in groups.items()])
    return (
        "Each radar is one solution of Table IX, in steady-state speedup-rank order; a speedup ranking reads only "
        "the black E_ss spoke, and the outer ring, 1, is ideal on every spoke. "
        "Grey outlines are the other solutions of the same family, light bands are reported ranges, counts under "
        "each panel give complexity, N/M marks values not measured, hollow points mark PPSE_sess from the DeepSpeed "
        "H100 system, and the dagger marks data parallelism's E_sess, taken from archived runs of "
        f"{lo_s:.0f} to {hi_s:.0f} s timed to the second. "
        f"For {unpaired_txt}, PPSE_ss and PPSE_sess come from different platforms and scales, so the two spokes "
        f"are not a pair, and PPSE_ss should not be compared across panels: it is measured at {where}."
    )


# ----------------------------------------------------------------------------------------------
# Variant C (a simplification of B): no rank line, no counts, no grey outlines, no E_ss emphasis,
# uniform group headers, a short plain legend, larger radars. Built only with `python make_design6.py C`.
# ----------------------------------------------------------------------------------------------
C_MX_L, C_MX_R, C_GAP = 0.10, 0.24, 0.22   # right margin 0.24 in, so the eight-spoke GPU panels'
#                                            "Native share" label stays on the page (canvas unchanged)
C_CWC = 1.19                     # CPU panel width, so (a) and (b)'s side values stay apart
C_CWG = (W - C_MX_L - C_MX_R - C_GAP - 2 * C_CWC) / 3   # GPU panel width (seven spokes, longer labels)
C_R = 0.35                       # radar radius in inches
C_UP, C_DOWN = 0.637, 0.517        # panel extent above / below the radar centre (name + top label / bottom labels)
C_ROW_GAP = 0.04
C_LEG_H = 0.32
C_HEAD = 0.16
C_H = C_LEG_H + 0.04 + 2 * (C_UP + C_DOWN) + C_ROW_GAP + C_HEAD
C_LABEL = {"Data parallel (DDP)": "Data parallelism", "Tensor parallel (MLP split)": "Tensor parallelism (MLP split)",
           "Pipeline parallel": "Pipeline parallelism"}   # the text's names
C_HEADERS = {"CPU library": "CPU training libraries", "GPU training method": "GPU training methods"}


def panel_c(fig, cx, cy, axes, row, ring_labels, letter="", cw=None):
    cw = cw or CW
    lim = (cw / 2) / C_R
    ax = fig.add_axes([(cx - cw / 2) / W, (cy - cw / 2) / C_H, cw / W, cw / C_H])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    global CURRENT_ROW
    CURRENT_ROW = row                    # draw_web prints this row's values beside the spoke names
    draw_web(ax, axes, ring_labels, arcs=True, emphasize_ess=False)
    CURRENT_ROW = None
    draw_focal(ax, axes, row, ACCENT[row["family"]])
    # the long tensor-parallel title leans left, into the space above the short "(h) JAX" title
    dx = -0.12 if "MLP split" in C_LABEL.get(row["solution"], row["solution"]) else 0.0
    fig.text((cx + dx) / W, (cy + C_UP) / C_H, (f"({letter}) " if letter else "") + C_LABEL.get(row["solution"], row["solution"]), ha="center", va="top", fontsize=8, fontweight="bold",
             color=INK)


def legend_entries_c():
    col = ACCENT["GPU training method"]
    band = (Patch(fc=col, alpha=0.12, lw=0), Line2D([], [], color=col, lw=2.0, alpha=0.5))
    hollow = Line2D([], [], color="none", marker="o", ms=2.9, mfc="white", mec=col, mew=0.75)
    blank = Line2D([], [], color="none")
    gpu = [r for r in SC["scorecard"] if r["family"] == "GPU training method"]
    any_hollow = any(deepspeed_ppse_sess(r) for r in gpu)
    return [
        (band, "Band: the value differs by platform; the printed value is the lowest"),
    ] + ([(hollow, "Open circle: measured on the DeepSpeed H100 system")] if any_hollow else []) + (
        [(blank, "N/M: not measured")] if any(value(r, k)[2] == "nm" for r in gpu for k, _, _ in GPU_AXES) else []) + [
        (Line2D([], [], color=RIM, lw=0.7), "Outer ring: 1, the best score"),
        (tuple(Line2D([], [], color=DIM_COL[d], lw=1.7) for d in DIM_COL),
         "Arc colors: performance, scalability, portability, usefulness, sustainability"),
    ]


SHOW_DAGGER = True
SHOW_VALUES = True    # print the values on the spokes
LOWER_LABEL = True    # print only the lowest value of a band
VALUES_AT_LABEL = True  # 8 values at 8 pt do not fit inside the radars, so each sits beside its spoke name
CURRENT_ROW = None
VAL_GAP, VAL_MAX, VAL_MIN = 0.2, 1.0, 0.3
RANGE_OUTSIDE = False  # design 6 prints spoke names outside the ring  # A and B mark data parallelism's archived E_sess; C carries no such mark


def make_figure_c():
    global SHOW_DAGGER
    SHOW_DAGGER = False
    # Table IX row order (the order of scorecard_data.json)
    cpu = [r for r in SC["scorecard"] if r["family"] == "CPU library"]
    gpu = [r for r in SC["scorecard"] if r["family"] == "GPU training method"]
    fig = plt.figure(figsize=(W, C_H))
    cy2 = C_LEG_H + 0.04 + C_DOWN
    cy1 = cy2 + C_DOWN + C_UP + C_ROW_GAP
    xg0 = C_MX_L + 2 * C_CWC + C_GAP
    for fam, xc in (("CPU library", C_MX_L + C_CWC), ("GPU training method", xg0 + 1.5 * C_CWG)):
        fig.text(xc / W, (C_H - 0.03) / C_H, C_HEADERS[fam], ha="center", va="top", fontsize=9,
                 fontweight="bold", color=ACCENT[fam])
    xd = (C_MX_L + 2 * C_CWC + C_GAP / 2) / W
    fig.add_artist(Line2D([xd, xd], [(C_LEG_H + 0.05) / C_H, (C_H - 0.05) / C_H], color="#d0d0d0", lw=0.6))
    for k, row in enumerate(cpu):
        r_, c_ = divmod(k, 2)
        panel_c(fig, C_MX_L + (c_ + 0.5) * C_CWC, cy1 if r_ == 0 else cy2, CPU_AXES, row, True, "abcd"[k], C_CWC)
    ring_gpu = next(r for r in gpu if not archived_e_sess(r))   # keep the 0.5 and 1 labels clear of the dagger
    for k, row in enumerate(gpu):
        r_, c_ = divmod(k, 3)
        panel_c(fig, xg0 + (c_ + 0.5) * C_CWG, cy1 if r_ == 0 else cy2, GPU_AXES, row, True, "efghij"[k], C_CWG)
    ent = legend_entries_c()
    fig.legend([h for h, _ in ent], [t for _, t in ent], loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=2, frameon=False, fontsize=MIN_PT, handlelength=2.0, columnspacing=1.4, handletextpad=0.5,
               borderaxespad=0.1, labelspacing=0.2, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    fig.add_artist(Line2D([0.01, 0.99], [(C_LEG_H + 0.02) / C_H] * 2, color="#d0d0d0", lw=0.6))
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_fontsize() < MIN_PT]
    assert not small, small
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"design6_C.{ext}", dpi=200)
    plt.close(fig)


def caption_c():
    """Plain caption for variant C; the energy sentence states where every GPU PPSE value comes from."""
    gpu = [r for r in SC["scorecard"] if r["family"] == "GPU training method"]
    unpaired = [PROSE[GPU_KEY[r["solution"]]] for r in gpu if r["PPSE_ss"] is not None and r["PPSE_sess"] is not None
                and ppse_sess_platform(r) != ppse_ss_source(r)[0]]
    first = ("Each radar shows one solution from Table IX, with every measure scaled so that the outer ring, 1, is the "
             "best score, and the arc colours group the measures into performance, scalability, portability, "
             "usefulness (GPU panels) and sustainability. ")
    if not unpaired:
        return first + ("Every GPU PPSE value comes from Stampede3 H100 runs metered over both the training steps "
                        "and the whole run.")
    if all(u.endswith(" parallelism") for u in unpaired):
        unpaired_txt = join([u.replace(" parallelism", "") for u in unpaired]) + " parallelism"
    else:
        unpaired_txt = join(unpaired)
    return first + f"For {unpaired_txt}, the two PPSE spokes come from different systems and scales."


if __name__ == "__main__":
    import sys
    n, src = check_against_sources()
    print(f"cross-check passed: {n} values agree with {src} and NUMBERS_v2.json")
    if sys.argv[1:] == ["C"]:
        make_figure_c()
        cap_c = caption_c()
        (HERE / "caption_C.txt").write_text(cap_c + "\n", encoding="utf-8")
        print(f"design6_C: {W:.2f} x {C_H:.2f} in")
        print(cap_c)
        raise SystemExit
    print(f"figure size {W:.2f} x {H:.2f} in")
    for v in ("A", "B"):
        make_figure(v)
    cap = caption()
    (HERE / "caption_generated.txt").write_text(cap + "\n", encoding="utf-8")
    print(cap)
