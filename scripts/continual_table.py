"""Continual-learning comparison table (notes/continual.md 3) from eval output directories. No sim.

  python3 continual_table.py RUN [RUN ...] [--ref-station LABEL] [--ref-clutter LABEL]

RUN = LABEL:SCENE:DIR, SCENE station | clutter.
  station DIR: a run_station_val.sh output (DIR/eval.log)
  clutter DIR: a run_clutter_val.sh output (DIR/stomp/eval.log, DIR/lazy/eval.log)
Optional per eval.log directory: gate.txt = the output of `dagger_gate.py check rollouts.zarr`
(the same order as eval.log) -> gate-clean count (success and the gate never fires).

Per variant (rows grouped by LABEL): success, gate-clean, mean time over successes, obstacle
disturbances (clutter), guidance firing rate; forgetting = station success - the station reference's,
plasticity = clutter success - the clutter reference's, each with an exact two-sided sign test on
the paired layouts (only layouts both runs have). Prints markdown.

e.g. python3 continual_table.py Base:station:val_dagger2 Base:clutter:cval_base \\
       Base+Guidance:clutter:cval_base_guidance LoRA-UNet:clutter:cval_lora_unet \\
       LoRA-UNet:station:val_lora_unet --ref-station Base --ref-clutter Base
"""
import argparse
import os
import re
from math import comb

EP = re.compile(r"^episode (\d+) .*?: (SUCCESS|FAIL) \((.*?)\) \| ([\d.]+)s sim")
GUIDE = re.compile(r"guidance fired (\d+)/(\d+) queries")
MOVED = re.compile(r"obstacles max moved ([\d.]+) mm")
GATE = re.compile(r"^ep\s+\d+ \(seed .*?\) (OK  |FAIL) .*\| first: (.*)$")


def parse_dir(d, prefix):
    """{(prefix, episode): dict(ok, reason, t, fired, queries, disturbed, clean)} from d/eval.log (+ gate.txt)."""
    path = os.path.join(d, "eval.log")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    rows = []
    for line in open(path):
        m = EP.match(line)
        if not m:
            continue
        g, mv = GUIDE.search(line), MOVED.search(line)
        rows.append(dict(key=(prefix, int(m.group(1))), ok=m.group(2) == "SUCCESS", reason=m.group(3),
                         t=float(m.group(4)), fired=int(g.group(1)) if g else None,
                         queries=int(g.group(2)) if g else None,
                         disturbed="obstacle disturbed" in m.group(3), moved=float(mv.group(1)) if mv else None,
                         clean=None))
    gpath = os.path.join(d, "gate.txt")
    if os.path.exists(gpath):
        gate = [GATE.match(l) for l in open(gpath)]
        gate = [m for m in gate if m]
        if len(gate) == len(rows):
            for r, m in zip(rows, gate):
                r["clean"] = r["ok"] and m.group(2).strip() == "-"
    return {r["key"]: r for r in rows}


def load(scene, d):
    d = os.path.expanduser(d)
    if scene == "station":
        return parse_dir(d, "station")
    out = {}
    for s in ("stomp", "lazy"):
        if os.path.isdir(os.path.join(d, s)):
            out.update(parse_dir(os.path.join(d, s), s))
    if not out:
        raise FileNotFoundError(f"{d}: no stomp/ or lazy/ eval output")
    return out


def sign_test(a, b):
    """Paired a vs b on common keys: (n common, a-only wins, b-only wins, two-sided exact p)."""
    keys = sorted(set(a) & set(b))
    wa = sum(a[k]["ok"] and not b[k]["ok"] for k in keys)
    wb = sum(b[k]["ok"] and not a[k]["ok"] for k in keys)
    n = wa + wb
    if n == 0:
        return len(keys), 0, 0, 1.0
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wa, wb) + 1)) / 2 ** n)
    return len(keys), wa, wb, p


def summary(runs):
    n = len(runs)
    ok = [r for r in runs.values() if r["ok"]]
    clean = [r["clean"] for r in runs.values()]
    fired = [r for r in runs.values() if r["queries"]]
    return dict(
        n=n, ok=len(ok),
        clean=sum(bool(c) for c in clean) if all(c is not None for c in clean) else None,
        t=sum(r["t"] for r in ok) / len(ok) if ok else float("nan"),
        disturbed=sum(r["disturbed"] for r in runs.values()),
        fire=(sum(r["fired"] for r in fired) / sum(r["queries"] for r in fired)) if fired else None,
        by_set={s: (sum(r["ok"] for k, r in runs.items() if k[0] == s), sum(k[0] == s for k in runs))
                for s in sorted({k[0] for k in runs})})


def fmt_delta(cur, ref):
    if ref is None or cur is None:
        return "—"
    n, w, l, p = sign_test(cur, ref)
    dsucc = sum(cur[k]["ok"] for k in set(cur) & set(ref)) - sum(ref[k]["ok"] for k in set(cur) & set(ref))
    return f"{dsucc:+d}/{n} (+{w} −{l}, p={p:.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="LABEL:SCENE:DIR")
    ap.add_argument("--ref-station", default=None, help="LABEL of the station reference (forgetting)")
    ap.add_argument("--ref-clutter", default=None, help="LABEL of the clutter reference (plasticity)")
    args = ap.parse_args()
    data, order = {}, []
    for spec in args.runs:
        label, scene, d = spec.split(":", 2)
        if scene not in ("station", "clutter"):
            raise SystemExit(f"{spec}: SCENE must be station or clutter")
        data[(label, scene)] = load(scene, d)
        if label not in order:
            order.append(label)
    ref_s = data.get((args.ref_station, "station")) if args.ref_station else None
    ref_c = data.get((args.ref_clutter, "clutter")) if args.ref_clutter else None

    print("| Variant | Station success | Station clean | Forgetting vs ref | Clutter success (STOMP / LazyPRM\\*) "
          "| Clutter clean | Obstacle disturbed | Plasticity vs ref | Mean time (s, successes) station / clutter "
          "| Guidance fired |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label in order:
        s, c = data.get((label, "station")), data.get((label, "clutter"))
        ss, cs = (summary(s) if s else None), (summary(c) if c else None)
        cells = [label]
        cells += [f"{ss['ok']}/{ss['n']}", "—" if ss["clean"] is None else f"{ss['clean']}/{ss['n']}",
                  "ref" if label == args.ref_station else fmt_delta(s, ref_s)] if ss else ["—", "—", "—"]
        if cs:
            sets = " / ".join(f"{a}/{b}" for a, b in cs["by_set"].values())
            cells += [f"{cs['ok']}/{cs['n']} ({sets})", "—" if cs["clean"] is None else f"{cs['clean']}/{cs['n']}",
                      str(cs["disturbed"]), "ref" if label == args.ref_clutter else fmt_delta(c, ref_c)]
        else:
            cells += ["—"] * 4
        cells.append(f"{ss['t']:.1f}" if ss else "—")
        cells[-1] += f" / {cs['t']:.1f}" if cs else " / —"
        cells.append(f"{cs['fire'] * 100:.0f}% of queries" if cs and cs["fire"] is not None else "—")
        print("| " + " | ".join(cells) + " |")

    # failure reasons per clutter run
    print()
    for label in order:
        c = data.get((label, "clutter"))
        if not c:
            continue
        fails = sorted((k, r["reason"]) for k, r in c.items() if not r["ok"])
        if fails:
            print(f"- **{label}** clutter failures: " + "; ".join(f"{s}{e}: {why[:60]}" for (s, e), why in fails))


if __name__ == "__main__":
    main()
