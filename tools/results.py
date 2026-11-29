"""Read the results of one or more DAgger arms. No GPU, no model, no network.

Everything comes from files the loop already wrote:
  rounds/round_NN/train/metrics_final.json   the reported metric, per round
  dagger_summary.json                        planner success per round, per generation arm
  rounds/round_NN/relabel_eval.json          planner vs policy on identical tasks (needs B8 fixed)

usage:
  python tools/results.py $SCRATCH/dagger/w1a_nodag $SCRATCH/dagger/w1b_froz ...
  python tools/results.py --metric reach_rs/max_success_rate $SCRATCH/dagger/*
"""
import glob
import json
import os
import sys

DEFAULT_METRIC = "reach_rs/max_success_rate"


def _load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def arm_rows(arm, metric):
    """Per round: the reported metric, the planner's own success, and the relabel gap."""
    summ = _load(os.path.join(arm, "dagger_summary.json")) or {}
    by_round = {int(r.get("round", -1)): r for r in summ.get("rounds", [])}
    rows = []
    for d in sorted(glob.glob(os.path.join(arm, "rounds", "round_*"))):
        rnd = int(os.path.basename(d).split("_")[1])
        m = _load(os.path.join(d, "train", "metrics_final.json")) or {}
        best = (m.get("best") or {})
        final = (m.get("final") or {})
        # match by suffix so the pass name does not have to be spelled exactly
        def pick(dct):
            if metric in dct:
                return dct[metric]
            hits = [v for k, v in dct.items() if k.endswith(metric) or metric.endswith(k)]
            return hits[0] if hits else None
        s = by_round.get(rnd, {})
        gen = (s.get("generated") or {})
        rel = _load(os.path.join(d, "relabel_eval.json"))
        gap = None
        if isinstance(rel, list) and rel:
            r0 = rel[-1]
            hs = sorted(int(k.split("_h")[-1]) for k in r0
                        if k.startswith("policy_max_success_h"))
            pl = r0.get("planner_success_rate")
            if hs and pl is not None:
                pm = r0.get("policy_max_success_h%d" % hs[0])
                if pm is not None:
                    gap = pl - pm
        rows.append({
            "round": rnd,
            "best": pick(best),
            "final": pick(final),
            "sel_epoch": m.get("select_best_epoch"),
            "plan_random": (gen.get("random") or {}).get("success_rate"),
            "plan_relabel": (gen.get("relabel") or {}).get("success_rate"),
            "plan_measure": (gen.get("measure") or {}).get("success_rate"),
            "pool": s.get("pool_trajectories"),
            "gap": gap,
            "done": os.path.isfile(os.path.join(d, "DONE")),
        })
    return rows


def fmt(v, w=6, p=3):
    if v is None:
        return " " * (w - 1) + "-"
    if isinstance(v, bool):
        return ("%%%ds" % w) % ("yes" if v else "no")
    if isinstance(v, float):
        return ("%%%d.%df" % (w, p)) % v
    return ("%%%ds" % w) % v


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    metric = DEFAULT_METRIC
    for i, a in enumerate(sys.argv):
        if a == "--metric" and i + 1 < len(sys.argv):
            metric = sys.argv[i + 1]
    if not args:
        print(__doc__)
        return 1

    print("metric: %s\n" % metric)
    summary = []
    for arm in args:
        name = os.path.basename(arm.rstrip("/"))
        rows = arm_rows(arm, metric)
        if not rows:
            print("### %-16s no rounds found\n" % name)
            continue
        done = sum(1 for r in rows if r["done"])
        print("### %s   (%d/%d rounds complete)" % (name, done, len(rows)))
        print("  rnd   best  final sel_ep  plan_rnd plan_rel plan_msr   pool    gap")
        for r in rows:
            print("  %3d %s %s %s   %s %s %s %s %s"
                  % (r["round"], fmt(r["best"]), fmt(r["final"]), fmt(r["sel_epoch"], 6, 0),
                     fmt(r["plan_random"], 8), fmt(r["plan_relabel"], 8),
                     fmt(r["plan_measure"], 8), fmt(r["pool"], 6, 0), fmt(r["gap"], 6)))
        vals = [r["best"] for r in rows if r["best"] is not None]
        msr = [r["plan_measure"] for r in rows if r["plan_measure"] is not None]
        ep0 = sum(1 for r in rows if r["sel_epoch"] == 0)
        n_ep = sum(1 for r in rows if r["sel_epoch"] is not None)
        if vals:
            print("  -> best over the arm %.3f   last round %.3f   mean %.3f"
                  % (max(vals), vals[-1], sum(vals) / len(vals)))
        if msr:
            print("  -> measure arm (fixed tasks, distance-controlled): mean %.3f over %d rounds"
                  % (sum(msr) / len(msr), len(msr)))
        if n_ep:
            print("  -> rounds whose best epoch was 0 (training improved nothing): %d/%d"
                  % (ep0, n_ep))
        print()
        summary.append((name, max(vals) if vals else None, vals[-1] if vals else None,
                        (sum(msr) / len(msr)) if msr else None, done, len(rows)))

    if len(summary) > 1:
        print("=" * 74)
        print("%-16s %8s %8s %10s %10s" % ("arm", "best", "last", "measure", "rounds"))
        for n, b, l, m, d, t in summary:
            print("%-16s %8s %8s %10s %10s"
                  % (n, fmt(b, 8), fmt(l, 8), fmt(m, 10), "%d/%d" % (d, t)))
        print("=" * 74)
        print("best = the highest value the arm reached on any round; last = its final round.")
        print("measure = planner success on a FIXED task set repeated every round, so it is the")
        print("one planner number comparable across arms and rounds.")
        print("plan_rnd/plan_rel = the planner's success on that round's own generated tasks,")
        print("whose difficulty RISES every round by design -- not comparable across rounds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
