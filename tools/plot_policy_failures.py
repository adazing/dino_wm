"""Where do the policy's FAILED episodes end up?

The wall task always requires crossing: env/wall/envs/wall.py samples every start on the LEFT of
the wall (start_max_x = left_wall_x - padding) and every goal on the RIGHT
(target_min_x = right_wall_x + padding). So a failure is one of two very different things, and
which one it is decides what kind of extra data could help:

  STRATEGY failure    the agent never approaches the goal at all -- it stalls on its own side.
                      min_dist stays large. More short-move training data cannot fix this.
  RELIABILITY failure the agent gets close and does not finish, or crosses and drifts away.
                      min_dist is small. More data plausibly does fix this.

`min_dist` (the closest the episode ever came to the goal) separates them, and policy_rollout
already records it per episode, together with the full state trajectory.

Reads only; writes a plot and an npz next to the chosen output path.

    python tools/plot_policy_failures.py --run_dir $SCRATCH/dagger/w1b_froz
    python tools/plot_policy_failures.py --run_dir $SCRATCH/dagger/w1b_froz --round 4 --n 100
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# tools/ is not a package (no __init__.py), so import the sibling by module name
from eval_policy_on_relabel import load_run_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--round", type=int, default=None,
                    help="which round's policy to roll out; default the highest with a checkpoint")
    ap.add_argument("--n", type=int, default=100, help="episodes (the real eval uses 100)")
    ap.add_argument("--horizon", type=int, default=None, help="default cfg.eval_horizon (300)")
    ap.add_argument("--out", default=None, help="output prefix; default <run_dir>/failpos")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpts = {int(p.parents[2].name.split("_")[1]): p
             for p in run_dir.glob("rounds/round_*/train/checkpoints/model_final.pt")}
    if not ckpts:
        raise SystemExit(f"no checkpoints under {run_dir}")
    rnd = args.round if args.round is not None else max(ckpts)
    if rnd not in ckpts:
        raise SystemExit(f"round {rnd} has no checkpoint; have {sorted(ckpts)}")
    ckpt = ckpts[rnd]
    best = ckpt.with_name("model_best.pt")
    if best.is_file():
        ckpt = best
    print(f"[ckpt] round {rnd}: {ckpt}")

    cfg = load_run_cfg(run_dir, rnd)
    OmegaConf.set_struct(cfg, False)
    cfg.env.goal_dim = int(cfg.encoder.output_dim) if bool(cfg.get("goal_conditional", False)) else 0
    OmegaConf.update(cfg, "policy.goal_dim", int(cfg.env.goal_dim), force_add=True)
    # the exam's task distribution, not a demo split
    OmegaConf.update(cfg, "rollout_goal_source", "random_state", force_add=True)
    horizon = int(args.horizon or cfg.get("eval_horizon") or 300)

    import hydra
    import train_policy as tp
    import policy_rollout as pr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = hydra.utils.instantiate(cfg.encoder).to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    policy = hydra.utils.instantiate(cfg.policy).to(device)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = (payload["model"] if isinstance(payload, dict) and "model" in payload
          else payload.state_dict() if hasattr(payload, "state_dict") else payload)
    policy.load_state_dict(tp._fix_vqvae_keys(sd))
    policy.eval()

    env = tp.make_eval_env(cfg, int(cfg.n_envs))
    try:
        records = pr.rollout_policy(
            cfg, encoder, policy, device, env,
            n_episodes=int(args.n), horizon=horizon, base_seed=4242,
            use_diffusion="diffusion" in cfg.policy["_target_"])
    finally:
        env.close()

    succ = np.array([bool(r["success"]) for r in records])
    mind = np.array([float(r["min_dist"]) for r in records])
    init = np.stack([np.asarray(r["init_state"], dtype=float).ravel()[:2] for r in records])
    goal = np.stack([np.asarray(r["goal_state"], dtype=float).ravel()[:2] for r in records])
    final = np.stack([np.asarray(r["states"], dtype=float)[-1].ravel()[:2] for r in records])
    traj = [np.asarray(r["states"], dtype=float)[:, :2] for r in records]

    # start-to-goal distance, so min_dist can be read as a fraction of the task
    span = np.linalg.norm(goal - init, axis=1)
    frac = mind / np.maximum(span, 1e-6)

    print(f"\nround {rnd}, {len(records)} episodes at horizon {horizon}")
    print(f"  success rate                 {succ.mean():.3f}")
    print(f"  start x: mean {init[:,0].mean():.1f}   goal x: mean {goal[:,0].mean():.1f}")
    for lbl, m in (("succeeded", succ), ("FAILED", ~succ)):
        if not m.any():
            continue
        print(f"  {lbl:>10}  n={m.sum():<4} min_dist mean {mind[m].mean():7.2f} "
              f"median {np.median(mind[m]):7.2f}   as a fraction of the start-goal distance: "
              f"mean {frac[m].mean():.3f}")
    if (~succ).any():
        f = frac[~succ]
        print(f"\n  of the {int((~succ).sum())} failures:")
        print(f"    got within 25% of the goal (reliability-shaped)  {(f < 0.25).mean():.2f}")
        print(f"    never got closer than 75%  (strategy-shaped)     {(f > 0.75).mean():.2f}")
        print(f"    final x still left of the mean goal x            "
              f"{(final[~succ, 0] < goal[:, 0].mean()).mean():.2f}")

    out = Path(args.out) if args.out else run_dir / "failpos"
    np.savez(out.with_suffix(".npz"), success=succ, min_dist=mind, init=init, goal=goal,
             final=final, horizon=horizon, round=rnd)

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    a = ax[0]
    a.scatter(init[:, 0], init[:, 1], s=18, c="#999999", marker="s", label="start")
    a.scatter(goal[:, 0], goal[:, 1], s=18, c="#4a7fb5", marker="*", label="goal")
    a.scatter(final[~succ, 0], final[~succ, 1], s=26, c="#c4542f", label="end (failed)")
    a.set_title(f"where failed episodes end  (round {rnd})")
    a.set_xlabel("state[0]")
    a.set_ylabel("state[1]")
    a.legend(fontsize=8)

    a = ax[1]
    bins = np.linspace(0, max(1.5, float(frac.max())), 30)
    a.hist(frac[succ], bins=bins, alpha=0.65, label=f"succeeded (n={int(succ.sum())})",
           color="#4a7fb5")
    a.hist(frac[~succ], bins=bins, alpha=0.65, label=f"failed (n={int((~succ).sum())})",
           color="#c4542f")
    a.axvline(0.25, ls="--", lw=1, c="#555555")
    a.set_title("closest approach / start-goal distance\nleft = nearly solved, right = never close")
    a.set_xlabel("min_dist / span")
    a.legend(fontsize=8)

    a = ax[2]
    for i in np.flatnonzero(~succ)[:20]:
        a.plot(traj[i][:, 0], traj[i][:, 1], lw=0.9, alpha=0.7, c="#c4542f")
        a.scatter(*init[i], s=12, c="#999999", marker="s")
        a.scatter(*goal[i], s=22, c="#4a7fb5", marker="*")
    a.set_title("20 failed trajectories")
    a.set_xlabel("state[0]")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print(f"\nwrote {out.with_suffix('.png')} and {out.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
