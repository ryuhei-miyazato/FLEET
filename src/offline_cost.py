#!/usr/bin/env python3
"""Cost of the same FLEET detector, streamed or run offline, from existing sweeps.

    python -m src.offline_cost --collect logs/v3_sweep_qwen_collect.json \
        --second-pass logs/v3_sweep_qwen.json --batch-sizes 4,16,64 --out figs/analysis

Rows (each against its own no-detection baseline):
  streaming            collect sweep, `streaming` vs `loop_nodetect`
  offline (kept)       collect sweep, `offline_detector` vs `loop_nodetect`:
                       every answer token's representations kept during
                       decoding, pooled and scored after generation
  offline (2nd pass)   second-pass sweep, `offline_detector` vs `generate`:
                       the conventional pipeline, representations extracted by
                       a second forward pass after generation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    pts = json.loads(Path(path).read_text())["points"]
    return {(p["condition"], p["batch_size"]): p for p in pts if p.get("ok", True)}


def cost(pts, cond, base, bs):
    p, b = pts.get((cond, bs)), pts.get((base, bs))
    if p is None or b is None:
        return None
    return ((np.mean(p["seconds"]) / np.mean(b["seconds"]) - 1) * 100,
            p["peak_gib"] - b["peak_gib"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", required=True, help="sweep with offline-mode collect")
    ap.add_argument("--second-pass", required=True, help="sweep with the second-pass offline mode")
    ap.add_argument("--batch-sizes", default="4,16,64")
    ap.add_argument("--out", default="figs/analysis")
    a = ap.parse_args()
    col, sec = load(a.collect), load(a.second_pass)
    base2 = "generate" if any(k[0] == "generate" for k in sec) else "loop_nodetect"
    bss = [int(x) for x in a.batch_sizes.split(",")]
    rows = [("Streaming", col, "streaming", "loop_nodetect"),
            ("Offline (vectors kept)", col, "offline_detector", "loop_nodetect"),
            ("Offline (second pass)", sec, "offline_detector", base2)]

    print(f"{'':<26}" + "".join(f"{'bs=' + str(b):>22}" for b in bss))
    print(f"{'':<26}" + "".join(f"{'time %':>11}{'+GiB':>11}" for _ in bss))
    lines = ["\\begin{tabular}{l" + "cc" * len(bss) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{batch {b}}}" for b in bss) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(bss))),
             "FLEET & " + " & ".join(["time (\\%) & memory (GiB)"] * len(bss)) + " \\\\", "\\midrule"]
    for name, pts, cond, base in rows:
        cells, txt = [], ""
        for b in bss:
            c = cost(pts, cond, base, b)
            if c is None:
                cells += ["--", "--"]; txt += f"{'--':>11}{'--':>11}"
            else:
                cells += [f"{c[0]:+.1f}", f"{c[1]:+.2f}"]; txt += f"{c[0]:>+11.1f}{c[1]:>+11.2f}"
        print(f"{name:<26}{txt}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "table_offline_cost.tex").write_text("\n".join(lines))
    print(f"\nwrote {out}/table_offline_cost.tex")


if __name__ == "__main__":
    main()
