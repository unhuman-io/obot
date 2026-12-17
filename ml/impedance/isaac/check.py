"""Is the arm in Isaac Lab the arm of sim.py? Its jaws' tips against arm.py's, and how it holds
still and settles, in the engine asked for.   run.sh check.py [--engine isaacsim_physx]"""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--engine", choices=["newton_mjwarp", "isaacsim_physx"], default="newton_mjwarp")
add_launcher_args(ap)
args = ap.parse_args()
sys.path.insert(0, str(Path(__file__).parent))

import torch  # noqa: E402


def main():
    import sweep_env
    from isaaclab.utils.math import quat_apply
    from isaaclab_tasks.utils import resolve_presets

    sweep_env.DR = sweep_env.sim.DomainRandom.exact()
    cfg = sweep_env.configure(resolve_presets(sweep_env.SweepEnvCfg(), [args.engine]), args.engine)
    cfg.scene.num_envs = 16
    with launch_simulation(cfg, args), torch.inference_mode():
        e = sweep_env.SweepEnv(cfg)
        e.reset()
        r = e.robot
        q = e.believed()
        p = r.data.body_link_pos_w.torch[:, e.jaw_bodies]
        tips = p + quat_apply(r.data.body_link_quat_w.torch[:, e.jaw_bodies], e.tips_local.expand(16, -1, -1).contiguous())
        tips = tips - e.scene.env_origins[:, None] + torch.tensor([0, 0, e.floor_z], device=e.device)
        want = sweep_env.batch.jaw_tips(e.arm, q[:, :4], q[:, 5])
        print("RESULT tips off by at most mm (along x, z)", ((tips - want)[:, :, [0, 2]].abs().amax((0, 1)) * 1000).tolist())
        print("RESULT masses", r.body_names, r.data.body_mass.torch[0].tolist())
        for i in range(60):
            a = torch.zeros(16, 10, device=e.device)
            e.step(a)
            if i in (0, 1, 2, 5, 10, 20, 40, 59):
                v = r.data.joint_vel.torch[:, e.joints]
                off = (e.believed() - torch.cat([e.space.q_target, 0 * q[:, 4:5], e.space.g_target[:, None]], 1)).abs().amax(0)
                print("RESULT step", i, "speed", [round(x, 2) for x in v.abs().amax(0).tolist()], "off", [round(x, 3) for x in off.tolist()],
                      "tau", [round(x, 2) for x in e.servos.tau_out[0].tolist()], "faults", int(e.servos.tripped.sum()),
                      "ended", len(e.finished.get("fault", [])))


main()
sys.stdout.flush()
os._exit(0)  # Isaac Sim does not always come to an end by itself
