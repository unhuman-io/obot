"""Is the arm in Isaac Lab the arm of sim.py? Its jaws' tips against arm.py's, and how it holds
still and settles, in the engine asked for.   run.sh check.py [--engine isaacsim_physx]"""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--engine", choices=["newton_mjwarp", "isaacsim_physx", "ovphysx"], default="newton_mjwarp")
add_launcher_args(ap)
args = ap.parse_args()
sys.path.insert(0, str(Path(__file__).parent))

import torch  # noqa: E402


def main():
    import sweep_env
    from isaaclab.utils.math import quat_apply
    from isaaclab_tasks.utils import resolve_presets

    sweep_env.DR = sweep_env.sim.DomainRandom.exact()
    cfg = resolve_presets(sweep_env.SweepEnvCfg(), [args.engine])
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
        # Does the base stay where it is put, up or down and tilted, for the floor's sake?
        dr = sweep_env.DR
        dr.floor_height, dr.floor_tilt = 0.005, 0.017
        e.reset()
        for _ in range(15):
            e.step(torch.zeros(16, 10, device=e.device))
        tips = sweep_env.batch.jaw_tips(e.arm, e.believed()[:, :4], e.believed()[:, 5])
        base = sweep_env.quat_from_euler_xyz(e.tilt[:, 0], e.tilt[:, 1], 0 * e.floor_true)
        want = quat_apply(base[:, None].expand(-1, 2, -1).contiguous(), tips)[:, :, 2] - e.floor_true[:, None]
        print("RESULT on a floor that is off and tilted: heights over it off by at most mm", round(float((e.true_heights() - want).abs().max()) * 1000, 2),
              "where not minding it would give", round(float((e.true_heights() - tips[:, :, 2] + e.floor_z).abs().max()) * 1000, 2))
        dr.floor_height = dr.floor_tilt = 0.0
        # Is each joint's friction and damping what was asked for, in the engine itself?
        if e.mujoco:
            from isaaclab_newton.physics.newton_manager import NewtonManager

            e.step(torch.zeros(16, 10, device=e.device))
            mjw = NewtonManager._solver.mjw_model
            got = [torch.tensor(getattr(mjw, n).numpy()[:16], device=e.device)[:, e.joints] for n in ("dof_frictionloss", "dof_damping")]
        else:
            v = e.robot.root_view
            got = [torch.as_tensor(x.numpy(), device=e.device)[:, e.joints] for x in (v.get_dof_friction_properties(), v.get_dof_dampings())]
            got[0] = got[0][:, :, 0]
        for n, x, w in zip(("friction", "damping"), got, (e.friction, e.servos.d), strict=True):
            good = torch.allclose(x, w, atol=1e-3)
            print(f"RESULT {n} in the engine is {'as asked' if good else 'WRONG: ' + str(x[0].tolist()) + ' for ' + str(w[0].tolist())}")
        if e.mujoco:  # does the floor's hardness take? Press with a stiff arm and see how far it sinks
            from isaaclab_newton.physics.newton_manager import NewtonManager

            mjw = NewtonManager._solver.mjw_model
            print("RESULT hardness: priority of arm geoms", sorted(set(mjw.geom_priority.numpy().tolist())),
                  "solref of world 0 and 1 for a jaw geom", mjw.geom_solref.numpy()[:2, -1].round(4).tolist(),
                  "drawn", e.hardness[:2].tolist())
        e.reset()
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
