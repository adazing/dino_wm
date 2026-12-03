"""Read the results of one or more DAgger arms. No GPU, no model, no network.

Everything comes from files the loop already wrote:
  rounds/round_NN/train/metrics_final.json   the reported metric, per round
  dagger_summary.json                        planner success per round, per generation arm
  rounds/round_NN/relabel_eval.json          planner vs policy on identical tasks, written by the
                                             loop itself
  relabel_eval.json (at the ARM root)        the same, written by running
                                             tools/eval_policy_on_relabel.py --run_dir <arm> by
                                             hand; one list covering every round
  rounds/round_NN/gen/measure/planned/manifest.json
                                             the fixed-task measurement arm: planner success AND
                                             world-model latent error on the SAME tasks every
                                             round, so both are comparable across rounds and arms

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


def relabel_rows(arm):
    """Round -> relabel row, merged from the two places the comparison can be written.

    tools/eval_policy_on_relabel.py writes ONE list to `--out`, defaulting to
    `<run_dir>/relabel_eval.json`. The loop calls it per round with
    `--out rounds/round_NN/relabel_eval.json`, so each of those holds a single row; running the
    tool by hand over a finished arm writes `<arm>/relabel_eval.json` holding every round. This
    reader takes both, and prefers whichever row actually carries a planner rate, because the
    loop's own per-round call can produce None: it resolves the planner rate from
    `dagger_summary.json`, which may not yet hold the current round when the call runs.
    """
    out = {}
    for p in [os.path.join(arm, "relabel_eval.json")] + sorted(
            glob.glob(os.path.join(arm, "rounds", "round_*", "relabel_eval.json"))):
        rows = _load(p)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            r = row.get("round")
            if r is None:
                continue
            prev = out.get(int(r))
            if prev is None or (prev.get("planner_success_rate") is None
                                and row.get("planner_success_rate") is not None):
                out[int(r)] = row
    return out


def _horizons(row):
    """The relabel horizons present in a row, ascending."""
    return sorted(int(k.split("_h")[-1]) for k in row
                  if k.startswith("policy_max_success_h"))


def measure_row(arm, rnd):
    """The fixed-task measurement arm for one round.

    Two sources, in order. `dagger_summary.json` carries a "measure" key only for rounds run
    after that was added to dagger_loop.py, so for every earlier round the authoritative copy is
    the generation subprocess manifest, which has existed all along. Reading the manifest is what
    makes this column recoverable for arms that already finished.

    The arm runs from round 1 onward: it is gated on the relabel pass having run, and round 0 has
    no policy to relabel from, so round 0 legitimately has no row.
    """
    p = os.path.join(arm, "rounds", "round_%02d" % rnd, "gen", "measure", "planned",
                     "manifest.json")
    return _load(p) or {}


def arm_rows(arm, metric):
    """Per round: the reported metric, the planner's own success, and the relabel gap."""
    summ = _load(os.path.join(arm, "dagger_summary.json")) or {}
    rel_by_round = relabel_rows(arm)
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
        msr = s.get("measure") or measure_row(arm, rnd)
        r0 = rel_by_round.get(rnd) or {}
        gap = None
        hs = _horizons(r0)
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
            "plan_measure": msr.get("success_rate"),
            "wm_err": msr.get("wm_latent_err"),
            "pool": s.get("pool_trajectories"),
            "gap": gap,
            "rel_planner": pl,
            "rel_policy": {h: r0.get("policy_max_success_h%d" % h) for h in hs},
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
        print("  rnd   best  final sel_ep  plan_rnd plan_rel plan_msr  wm_err   pool    gap")
        for r in rows:
            print("  %3d %s %s %s   %s %s %s %s %s %s"
                  % (r["round"], fmt(r["best"]), fmt(r["final"]), fmt(r["sel_epoch"], 6, 0),
                     fmt(r["plan_random"], 8), fmt(r["plan_relabel"], 8),
                     fmt(r["plan_measure"], 8), fmt(r["wm_err"], 7, 4),
                     fmt(r["pool"], 6, 0), fmt(r["gap"], 6)))
        vals = [r["best"] for r in rows if r["best"] is not None]
        msr = [r["plan_measure"] for r in rows if r["plan_measure"] is not None]
        we = [r["wm_err"] for r in rows if r["wm_err"] is not None]
        ep0 = sum(1 for r in rows if r["sel_epoch"] == 0)
        n_ep = sum(1 for r in rows if r["sel_epoch"] is not None)
        if vals:
            print("  -> best over the arm %.3f   last round %.3f   mean %.3f"
                  % (max(vals), vals[-1], sum(vals) / len(vals)))
        if msr:
            print("  -> measure arm (fixed tasks, identical every round): mean %.3f over %d "
                  "rounds, first %.3f -> last %.3f"
                  % (sum(msr) / len(msr), len(msr), msr[0], msr[-1]))
        if we:
            # The direct read on whether fine-tuning improves the world model: its own prediction
            # error on the SAME tasks every round. Lower is better. A frozen arm should be flat.
            print("  -> world-model latent error on those fixed tasks: first %.4f -> last %.4f "
                  "(%+.1f%%), mean %.4f"
                  % (we[0], we[-1], 100.0 * (we[-1] - we[0]) / max(abs(we[0]), 1e-12),
                     sum(we) / len(we)))
        if n_ep:
            print("  -> rounds whose best epoch was 0 (training improved nothing): %d/%d"
                  % (ep0, n_ep))
        _rp = [r["rel_planner"] for r in rows if r["rel_planner"] is not None]
        if _rp:
            # Planner and policy on IDENTICAL start/goal pairs. The planner gets goal_H*frameskip
            # = 25 environment actions; the policy is scored at each relabel horizon, so the
            # h25 column is the only like-for-like comparison and any gain at h300 is the larger
            # action budget rather than a better controller.
            _hs_all = sorted({h for r in rows for h in (r["rel_policy"] or {})})
            _parts = ["planner %.3f" % (sum(_rp) / len(_rp))]
            for h in _hs_all:
                _v = [r["rel_policy"][h] for r in rows
                      if r["rel_policy"] and r["rel_policy"].get(h) is not None]
                if _v:
                    _parts.append("policy@h%d %.3f" % (h, sum(_v) / len(_v)))
            print("  -> same tasks, means over %d rounds: %s" % (len(_rp), ", ".join(_parts)))
        print()
        summary.append((name, max(vals) if vals else None, vals[-1] if vals else None,
                        (sum(msr) / len(msr)) if msr else None,
                        (sum(we) / len(we)) if we else None, done, len(rows)))

    if len(summary) > 1:
        print("=" * 85)
        print("%-16s %8s %8s %10s %10s %10s"
              % ("arm", "best", "last", "measure", "wm_err", "rounds"))
        for n, b, l, m, w, d, t in summary:
            print("%-16s %8s %8s %10s %10s %10s"
                  % (n, fmt(b, 8), fmt(l, 8), fmt(m, 10), fmt(w, 10, 4),
                     "%d/%d" % (d, t)))
        print("=" * 85)
        print("best = the highest value the arm reached on any round; last = its final round.")
        print("measure = planner success on a FIXED task set repeated every round, so it is the")
        print("one planner number comparable across arms and rounds.")
        print("plan_rnd/plan_rel = the planner's success on that round's own generated tasks,")
        print("whose difficulty RISES every round by design -- not comparable across rounds.")
        print("wm_err = the world model's own latent prediction error on the measure arm's fixed")
        print("tasks. LOWER IS BETTER. This is the direct test of whether fine-tuning helps:")
        print("a frozen arm should be flat across rounds, a fine-tuned arm should fall.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
