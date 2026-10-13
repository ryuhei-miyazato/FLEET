#!/usr/bin/env python3
"""Two figures from the benchmark: Fig. 1 and the results comparison.

    python -m src.plot_figures --sweep logs/sweep_qwen_baselines.json \
        --sizes results/sizes_qwen.json --out figs/

Fig. 1  ours offline vs ours streaming. The same detector computed two ways, so
        every difference in these panels is the cost of retaining activations
        and running a second forward pass -- the thing streaming removes.

Results ours (streaming, offline) against SAPLMA, MIND and MHAD, on detection
        overhead, peak memory, what each must persist per sample, and how large
        the trained detector is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- paper style: method name and font scale, shared by all figure scripts
#   METHOD_NAME=FLEET  FIG_FONT_SCALE=1.35  python -m src.<script> ...
import os as _os
METHOD = _os.environ.get("METHOD_NAME", "FLEET")
FS = float(_os.environ.get("FIG_FONT_SCALE", "1.35"))
plt.rcParams.update({
    "font.size": 10 * FS, "axes.titlesize": 10.5 * FS, "axes.labelsize": 10 * FS,
    "xtick.labelsize": 9 * FS, "ytick.labelsize": 9 * FS, "legend.fontsize": 8.5 * FS,
    "legend.title_fontsize": 8.5 * FS, "figure.titlesize": 11 * FS,
})
import numpy as np
import pandas as pd

NICE = {"generate": "generation only", "loop_nodetect": "generation only", "streaming": f"{METHOD} (streaming)",
        "offline_detector": f"{METHOD} (offline)", "pooled_detector": f"{METHOD} (pooled)",
        "saplma": "SAPLMA",
        "mind": "MIND", "mhad": "MHAD"}
COLOR = {"generate": "#888888", "loop_nodetect": "#888888", "streaming": "#4c72b0",
         "offline_detector": "#dd8452", "pooled_detector": "#c4ad66",
         "saplma": "#8172b3",
         "mind": "#937860", "mhad": "#da8bc3"}
MARKER = {"generate": "o", "loop_nodetect": "o", "streaming": "^", "offline_detector": "D",
          "pooled_detector": "s",
          "saplma": "v", "mind": "P", "mhad": "X"}
METHODS = ["streaming", "pooled_detector", "offline_detector", "saplma", "mind", "mhad"]
OURS3 = ["offline_detector", "pooled_detector", "streaming"]          # Fig. 1
VERSUS = ["streaming", "saplma", "mind", "mhad"]                     # results figure


def gentime(ax, points):
    """Generation time itself, without any detection: ms per sample.

    Kept apart from the overhead panel so the reader sees both the absolute
    cost of decoding and what detection adds on top of it.
    """
    for cond, ls, lab in (("loop_nodetect", "-", "decode loop (used by all methods)"),
                          ("generate", "--", "HF generate()")):
        bs, rows = series(points, cond, "seconds")
        if bs:
            ms = [np.mean(p["seconds"]) / p["n_samples"] * 1000 for p in rows]
            ax.plot(bs, ms, ls, marker="o", color="#555555" if ls == "-" else "#aaaaaa",
                    ms=5, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("generation time (ms / sample)")
    ax.set_title("Generation time (no detection)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8 * FS)


# With --offline-mode collect every detection method runs inside the same
# decode loop, so all of them are measured against that loop; with a second
# pass the offline methods run model.generate() and are measured against it.
ALL_ON_LOOP = False


def load_points(paths: list[Path]) -> list[dict]:
    """Merge several sweep files; later files win on the same (condition, bs)."""
    by_key = {}
    for p in paths:
        for pt in json.loads(p.read_text())["points"]:
            by_key[(pt["condition"], pt["batch_size"])] = pt
    return list(by_key.values())


def series(points, cond, field):
    rows = sorted((p for p in points if p["condition"] == cond and p["ok"]),
                  key=lambda p: p["batch_size"])
    return [p["batch_size"] for p in rows], rows


def overhead(ax, points, conds):
    gen = {p["batch_size"]: p for p in points
           if p["condition"] == "generate" and p["ok"]}
    # Streaming is compared with the same decode loop run without scoring, so
    # its overhead is the detector alone. Offline methods run model.generate()
    # and are compared with it. Mixing the two baselines would fold the loops'
    # speed difference into the detector's cost.
    loop = {p["batch_size"]: p for p in points
            if p["condition"] == "loop_nodetect" and p["ok"]}
    for cond in conds:
        base = loop if (cond == "streaming" or ALL_ON_LOOP) and loop else gen
        bs, rows = series(points, cond, "seconds")
        xs, ys, es = [], [], []
        for b, p in zip(bs, rows):
            if b not in base:
                continue
            g = base[b]
            gm, gs = np.mean(g["seconds"]), np.std(g["seconds"], ddof=1) if len(g["seconds"]) > 1 else 0
            m = np.mean(p["seconds"])
            s = np.std(p["seconds"], ddof=1) if len(p["seconds"]) > 1 else 0
            xs.append(b)
            ys.append((m / gm - 1) * 100)
            # Propagated: numerator and baseline both carry run-to-run noise.
            es.append(100 * (s / gm + m * gs / gm ** 2))
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=MARKER[cond], color=COLOR[cond],
                        capsize=3, ms=5, label=NICE[cond])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    # The baseline goes in the axis label, not in a note inside the axes: a
    # note collides with whichever curve happens to pass there, and it has to
    # say different things for the two ways the sweep can be run.
    if ALL_ON_LOOP and loop:
        ax.set_ylabel("time overhead vs decoding\nwithout detection (%)")
    elif loop:
        ax.set_ylabel("time overhead (%)\nstreaming: vs own loop; others: vs generate()")
    else:
        ax.set_ylabel("time overhead vs generation (%)")
    ax.set_title("Detection overhead")
    ax.grid(alpha=0.3)
    # Room above the curves for a two-column legend: at a large font size
    # there is no empty corner inside the data to put it in.
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.55 * (hi_ - lo_))
    ax.legend(fontsize=8 * FS, loc="upper center", ncol=2, columnspacing=1.0,
              handletextpad=0.4, borderaxespad=0.3)


def memory(ax, points, conds):
    base_line = "loop_nodetect" if ALL_ON_LOOP else "generate"
    for cond in [base_line] + list(conds):
        bs, rows = series(points, cond, "peak_gib")
        if bs:
            ax.plot(bs, [p["peak_gib"] for p in rows], marker=MARKER[cond],
                    color=COLOR[cond], ms=5, label=NICE[cond])
    lo, hi = ax.get_ylim()
    for cond in conds:
        oom = sorted(p["batch_size"] for p in points
                     if p["condition"] == cond and not p["ok"])
        if oom:
            ax.axvline(oom[0], color=COLOR[cond], ls=":", alpha=0.7)
            ax.annotate(f"{NICE[cond]} OOM", xy=(oom[0], lo + 0.6 * (hi - lo)),
                        color=COLOR[cond], fontsize=7 * FS, ha="right",
                        xytext=(-4, 0), textcoords="offset points")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("peak GPU memory (GiB)")
    ax.set_title("Peak memory")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8 * FS)


def throughput(ax, points, conds):
    best = {}
    for cond in ["generate"] + list(conds):
        bs, rows = series(points, cond, "seconds")
        if not bs:
            continue
        tps = [p["gen_tokens"] / np.mean(p["seconds"]) for p in rows]
        ax.plot(bs, tps, marker=MARKER[cond], color=COLOR[cond], ms=5,
                label=NICE[cond])
        ax.scatter([bs[-1]], [tps[-1]], s=110, facecolors="none",
                   edgecolors=COLOR[cond], linewidths=1.5, zorder=5)
        best[cond] = (bs[-1], tps[-1])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("tokens / s")
    title = "Throughput"
    if "streaming" in best and "offline_detector" in best:
        r = best["streaming"][1] / best["offline_detector"][1]
        title += f" ({r:.2f}x at each ceiling)"
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8 * FS)


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GiB"


def bars(ax, labels, values, colors, title, ylabel):
    x = np.arange(len(labels))
    b = ax.bar(x, values, color=colors, width=0.6)
    ax.set_yscale("log")
    ax.set_ylim(min(values) / 2, max(values) * 4)   # room for the labels
    for bar, v in zip(b, values):
        ax.annotate(human(v), xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8 * FS)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8 * FS, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")


def cost_table(points, sizes: dict, bss: list[int], out: Path) -> pd.DataFrame:
    """Time, memory and storage for the five methods, at a few batch sizes.

    Time is what detection *adds*: streaming against the same decode loop with
    scoring switched off, the offline methods against model.generate(), which
    is what each of them actually runs on top of. Memory is the peak above
    generation alone at the same batch size, plus the largest batch that ran
    at all. Storage is what has to be written per sample.
    """
    def pt(cond, bs):
        return next((p for p in points if p["condition"] == cond
                     and p["batch_size"] == bs), None)

    has_loop = any(p["condition"] == "loop_nodetect" and p["ok"] for p in points)
    rows = []
    for m in METHODS:
        if not any(p["condition"] == m for p in points):
            continue
        base_cond = ("loop_nodetect" if (m == "streaming" or ALL_ON_LOOP) and has_loop
                     else "generate")
        row = {"method": NICE[m]}
        for bs in bss:
            p, g = pt(m, bs), pt(base_cond, bs)
            if p is None or g is None:
                row[f"ms/sample bs={bs}"] = row[f"% bs={bs}"] = np.nan
                row[f"+GiB bs={bs}"] = np.nan
                continue
            if not p["ok"]:
                row[f"ms/sample bs={bs}"] = row[f"% bs={bs}"] = "OOM"
                row[f"+GiB bs={bs}"] = "OOM"
                continue
            t, t0 = np.mean(p["seconds"]), np.mean(g["seconds"])
            row[f"ms/sample bs={bs}"] = (t - t0) / p["n_samples"] * 1000
            row[f"% bs={bs}"] = (t / t0 - 1) * 100
            gen = pt(base_cond, bs)
            row[f"+GiB bs={bs}"] = p["peak_gib"] - gen["peak_gib"] if gen and gen["ok"] else np.nan
        ok = [p["batch_size"] for p in points if p["condition"] == m and p["ok"]]
        row["max batch"] = max(ok) if ok else np.nan
        key = "ours" if m in ("streaming", "offline_detector", "pooled_detector") else m
        row["detector size"] = sizes.get(key, {}).get("bytes", np.nan)
        rows.append(row)
    ref_cond = "loop_nodetect" if has_loop else "generate"
    ref = {"method": "generation only (ms/sample, absolute)"}
    for bs in bss:
        g = pt(ref_cond, bs)
        ref[f"ms/sample bs={bs}"] = (np.mean(g["seconds"]) / g["n_samples"] * 1000
                                     if g and g["ok"] else np.nan)
        ref[f"% bs={bs}"] = ref[f"+GiB bs={bs}"] = np.nan
    rows.insert(0, ref)
    df = pd.DataFrame(rows).set_index("method")
    df.to_csv(out.with_suffix(".csv"))

    # LaTeX: time and memory per batch size, then the batch-independent columns.
    def fmt(v, kind):
        if isinstance(v, str):
            return v
        if v != v:
            return "--"
        return {"ms": f"{v:.1f}", "pct": f"{v:+.1f}\\%", "gib": f"{v:+.2f}",
                "bytes": human(v).replace("iB", "iB"), "int": f"{int(v)}"}[kind]
    cols = []
    for bs in bss:
        cols += [(f"ms/sample bs={bs}", "ms"), (f"% bs={bs}", "pct"), (f"+GiB bs={bs}", "gib")]
    cols += [("max batch", "int"), ("detector size", "bytes")]
    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{batch {bs}}}" for bs in bss)
    head2 = " & ".join(["ms/sample & time & memory"] * len(bss))
    lines = ["\\begin{tabular}{l" + "rrr" * len(bss) + "rr}", "\\toprule",
             f"& {head1} & \\multicolumn{{2}}{{c}}{{}} \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(bss))),
             f"Method & {head2} & max batch & detector \\\\", "\\midrule"]
    for meth, r in df.iterrows():
        lines.append(f"{meth} & " + " & ".join(fmt(r[c], k) for c, k in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.with_suffix(".tex").write_text("\n".join(lines))

    show = df.copy()
    for c in show.columns:
        if c.startswith("detector"):
            show[c] = show[c].map(lambda v: human(v) if v == v and not isinstance(v, str) else v)
    pd.set_option("display.width", 200)
    print("\n" + show.to_string(float_format=lambda v: f"{v:.2f}"))
    if not has_loop:
        print("note: no loop_nodetect run in this sweep; streaming is measured "
              "against model.generate(), which mixes in the loops' speed difference")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="+", required=True,
                    help="One or more bench_sweep JSON files, merged")
    ap.add_argument("--sizes", default=None, help="detector_sizes JSON")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--detector", default=None,
                    help="Our bundle. When given, the offline detector's "
                         "per-sample footprint is recomputed from it as the "
                         "pooled feature vectors its probes read, which sweeps "
                         "run before this fix recorded as the final scores.")
    ap.add_argument("--table-bs", default="1,8,64",
                    help="Batch sizes to report in the cost table")
    a = ap.parse_args()

    points = load_points([Path(p) for p in a.sweep])
    global ALL_ON_LOOP
    cfg = json.loads(Path(a.sweep[0]).read_text()).get("config", {})
    ALL_ON_LOOP = cfg.get("offline_mode") == "collect"
    print(f"offline methods: {'collected during decoding' if ALL_ON_LOOP else 'second pass'}"
          + f"; baseline: {'decode loop without detection' if ALL_ON_LOOP else 'model.generate()'}")
    if a.detector:
        try:
            from .streaming_detector import DetectorBundle
        except ImportError:
            from streaming_detector import DetectorBundle
        b = DetectorBundle.load(a.detector)
        seen = {}
        for p in b.probes:
            key = (p.site, p.layers[0], getattr(p, "pooling", "mean"),
                   p.heads[0] if p.heads is not None else None)
            seen[key] = int(p.feat_dim)
        vec_bytes = 2 * sum(seen.values())
        for p in points:
            if p["condition"] == "offline_detector":
                p["bytes_per_sample"] = vec_bytes
        print(f"offline detector: {len(seen)} pooled vectors, "
              f"{vec_bytes} bytes per sample (recomputed from {a.detector})")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Fig. 1 --------------------------------------------------------
    # Our detector three ways: every token's vector kept, vectors aggregated
    # on the fly, and streaming scalars. Same probes, same scores.
    trio = [c for c in OURS3 if any(p["condition"] == c for p in points)]
    sizes = json.loads(Path(a.sizes).read_text()) if a.sizes else {}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.3),
                             gridspec_kw={"width_ratios": [1.1, 1.2, 1.2, 0.8]})
    gentime(axes[0], points)
    overhead(axes[1], points, trio)
    memory(axes[2], points, trio)
    if "ours" in sizes:
        b_ = sizes["ours"]["bytes"]
        bars(axes[3], [NICE[c] for c in trio], [b_] * len(trio),
             [COLOR[c] for c in trio], "Detector size", "bytes")
    else:
        axes[3].set_axis_off()
    fig.suptitle("The same detector: every vector kept, aggregated, or streamed",
                 fontsize=12 * FS)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_offline_vs_streaming.{ext}", dpi=a.dpi)
    print(f"Wrote {out}/fig1_offline_vs_streaming.png")

    # ---- Results -------------------------------------------------------
    present = [m for m in VERSUS if any(p["condition"] == m for p in points)]
    # Generation time, what detection adds to it, memory, detector size.
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.6),
                             gridspec_kw={"width_ratios": [1.1, 1.2, 1.2, 0.9]})
    gentime(axes[0], points)
    overhead(axes[1], points, present)
    memory(axes[2], points, present)

    # Detector size. Both ours variants are the same detector.
    size_key = {"streaming": "ours", "offline_detector": "ours", "pooled_detector": "ours",
                "saplma": "saplma", "mind": "mind", "mhad": "mhad"}
    labels, vals, cols = [], [], []
    for m in present:
        k = size_key[m]
        if k in sizes and m != "offline_detector":
            labels.append(METHOD if k == "ours" else NICE[m])
            vals.append(sizes[k]["bytes"])
            cols.append(COLOR[m])
    if vals:
        bars(axes[3], labels, vals, cols, "Detector size", "bytes")
    else:
        axes[3].text(0.5, 0.5, "pass --sizes to show detector size",
                     ha="center", va="center", transform=axes[3].transAxes,
                     color="gray")
        axes[3].set_axis_off()

    fig.suptitle(f"Cost of detection: {METHOD} vs published detectors", fontsize=12 * FS)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"results_cost.{ext}", dpi=a.dpi)
    print(f"Wrote {out}/results_cost.png")

    # ---- cost table: time / memory / storage per method -----------------
    cost_table(points, sizes,
               [int(b) for b in a.table_bs.split(",") if b.strip()],
               out / "table_cost")
    print(f"Wrote {out}/table_cost.tex and table_cost.csv")

    # ---- table ---------------------------------------------------------
    print("\nbs  | " + " | ".join(f"{NICE[m]:>16}" for m in present))
    gen = {p["batch_size"]: np.mean(p["seconds"]) for p in points
           if p["condition"] == "generate" and p["ok"]}
    # Same baselines as the cost table: streaming against its own loop.
    loop = {p["batch_size"]: np.mean(p["seconds"]) for p in points
            if p["condition"] == "loop_nodetect" and p["ok"]}
    for b in sorted(gen):
        cells = []
        for m in present:
            p = next((q for q in points if q["condition"] == m
                      and q["batch_size"] == b), None)
            if p is None:
                cells.append(f"{'-':>16}")
            elif not p["ok"]:
                cells.append(f"{'OOM':>16}")
            else:
                ref = loop.get(b, gen[b]) if (m == "streaming" or ALL_ON_LOOP) else gen[b]
                ov = (np.mean(p["seconds"]) / ref - 1) * 100
                cells.append(f"{ov:+6.1f}% {p['peak_gib']:5.1f}G")
        print(f"{b:<3} | " + " | ".join(cells))


if __name__ == "__main__":
    main()