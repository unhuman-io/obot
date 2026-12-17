"""Train the sweep in Isaac Lab, or score a policy there. In Isaac Lab's container (run.sh here):

    run.sh train.py --space task --steps 1e8 --out /data/impedance/isaac_mjw_1 --engine newton_mjwarp
    run.sh train.py --space task --play /data/impedance/sweep_task_3 --engine isaacsim_physx

The policy is train.py's (the same network, input and output), so a policy from here runs in
sim.py's MuJoCo (evaluate.py), on the robot (run_policy.py), and the other way round.
"""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--space", choices=["joint", "task"], default="task")
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--engine", choices=["newton_mjwarp", "isaacsim_physx"], default="newton_mjwarp", help="MuJoCo Warp or PhysX")
ap.add_argument("--play", type=Path, help="score the policy in this folder instead of training")
ap.add_argument("--episodes", type=int, default=4096)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402

train.add_ppo_args(ap, steps=1e8, horizon=32, epochs=5, minibatches=8)
add_launcher_args(ap)
args = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402


class Tensors:
    """The environment as train.ppo wants it."""

    def __init__(self, env):
        self.env, self.n = env, env.num_envs

    def reset(self):
        return self.env.reset()[0]["policy"]

    def step(self, a):
        obs, rew, term, out, _ = self.env.step(a)
        return obs["policy"], rew, term | out, {k: v.tolist() for k, v in self.env.finished.items()}


def play(env, agent, episodes):
    obs, logs = env.reset(), {}
    with torch.inference_mode():
        while len(logs.get("fault", [])) < episodes:
            obs, _, _, log = env.step(agent.pi(agent.norm(obs[:, :agent.obs_dim])).clamp(-1, 1))
            for k, v in log.items():
                logs.setdefault(k, []).extend(v)
    k = {n: np.array(v) for n, v in logs.items()}
    ok = (k["both_down"] > 0.9) & (k["middle_m"] < 0.015) & (k["grip_err"] < 0.1) & (k["fault"] == 0)
    print(f"RESULT success {ok.mean():.0%}  both tips on the floor {k['both_down'].mean():.0%} of the closing  force error "
          f"{np.median(k['force_err_N']):.2f} N  peak {np.median(k['peak_N']):.1f} N  middle off {np.median(k['middle_m']) * 1000:.1f} mm  "
          f"gripper behind {np.median(k['grip_err']):.2f} rad  faults {k['fault'].mean():.0%}", flush=True)


def main():
    import sweep_env
    from isaaclab_tasks.utils import resolve_presets

    cfg = sweep_env.configure(resolve_presets(sweep_env.SweepEnvCfg(), [args.engine]), args.engine)
    cfg.space, cfg.scene.num_envs = args.space, args.num_envs
    cfg.seed = args.seed
    with launch_simulation(cfg, args):
        env = Tensors(sweep_env.SweepEnv(cfg))
        task = sweep_env.sim.SweepEnv
        agent = train.Agent(task.obs_dim, task.act_dim, task.priv_dim).to("cuda")
        if args.play:
            agent.load_state_dict(torch.load(args.play / "policy.pt", map_location="cuda"))
            play(env, agent, args.episodes)
        else:
            train.ppo(env, agent, args, {"space": args.space, "task": "sweep"}, device="cuda")


main()
sys.stdout.flush()
os._exit(0)  # Isaac Sim does not always come to an end by itself
