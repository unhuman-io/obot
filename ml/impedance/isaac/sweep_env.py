"""sim.SweepEnv in Isaac Lab, thousands at once, on PhysX or MuJoCo Warp (physics=...).

The same controller, servo and bus model, observations, reward and figures (batch.py); the
arm alone, from make_asset.py. What differs from sim.py: the floor is one plane and each
robot stands a little higher, lower or tilted on it instead; the links' lengths and angles
are as configured (the joints' zeros, 2 degrees off, stand in for them); friction, masses
and armature are drawn once per environment, not per episode; the floor's hardness is drawn
on MuJoCo Warp only (PhysX's floor is rigid).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg

sys.path.insert(0, str(Path(__file__).parent))
import batch  # noqa: E402  (puts ml/impedance on the path)
import arm as ref  # noqa: E402
import sim  # noqa: E402

ASSET = Path(os.environ.get("SO101_ASSET", "/data/impedance/so101_isaac"))
JAWS = ["wrist_roll_link", "gripper_link"]  # the fixed jaw is the hand's
DR = sim.DomainRandom()


@configclass
class Physics(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    ovphysx: OvPhysxCfg = OvPhysxCfg()  # PhysX without Isaac Sim
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=80, nconmax=40, cone="elliptic", impratio=10.0, integrator="implicitfast"),
        num_substeps=1, debug_mode=False, use_cuda_graph=True)
    default: NewtonCfg = newton_mjwarp


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.1, dynamic_friction=0.1, friction_combine_mode="max")))
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET / "usd/arm/arm.usda"), activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2376)),
        actuators={"servos": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0, effort_limit_sim=20.0,
                                                 velocity_limit_sim=20.0, armature=0.02)})
    contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_link", history_length=sim.SUBSTEPS)


@configclass
class Events:
    friction = EventTermCfg(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot"), "static_friction_range": DR.floor_friction, "dynamic_friction_range": DR.floor_friction,
        "restitution_range": (0.0, 0.0), "num_buckets": 250, "make_consistent": True})


@configclass
class SweepEnvCfg(DirectRLEnvCfg):
    decimation = sim.SUBSTEPS
    episode_length_s = 10.0  # each sweep ends by itself before that
    action_space = ref.SWEEP_ACTION_DIM
    observation_space = sim.SweepEnv.obs_dim
    state_space = 0
    space: str = "task"  # or "joint", "hand"
    sim: SimulationCfg = SimulationCfg(dt=sim.TIMESTEP, render_interval=sim.SUBSTEPS, physics=Physics(), use_newton_actuators=False)
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=1.5, replicate_physics=True)
    events: Events = Events()


def closeness(d):
    return 0.5 * torch.exp(-d / 0.1) + 0.5 * torch.exp(-d / 0.01)


class SweepEnv(DirectRLEnv):
    cfg: SweepEnvCfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        n, dev = self.num_envs, self.device
        self.robot, self.contact = self.scene["robot"], self.scene["contact"]
        asset = json.loads((ASSET / "asset.json").read_text())
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
        z = lambda *s: torch.zeros(n, *s, device=dev)  # noqa: E731
        self.joints = torch.tensor(self.robot.find_joints(sim.JOINTS, preserve_order=True)[0], device=dev)
        self.jaw_bodies = torch.tensor(self.robot.find_bodies(JAWS, preserve_order=True)[0], device=dev)
        self.wrist = self.robot.find_bodies("wrist_flex_link")[0]
        names = self.contact.body_names
        self.jaw_feels = [names.index(b) for b in JAWS]
        self.others_feel = [i for i in range(len(names)) if i not in self.jaw_feels]
        self.tips_local = t(asset["tips_local"])
        self.floor_z = asset["floor_z"]
        self.arm = batch.Arm(ref.Arm.from_config(), dev)
        self.space = batch.Space(cfg.space, self.arm, n, dev, tuple(asset["gripper_range"]))
        self.servos = batch.Servos(n, DR, sim, dev)
        self.history = batch.History(n, 5, ref.SWEEP_ACTION_DIM, dev)
        self.goal = batch.SweepGoal(n, self.floor_z, dev)
        self.impedance = torch.tensor([[True] * 4 + [False, True]], device=dev)
        self.arm_and_gripper = [0, 1, 2, 3, 5]
        self.bias, self.floor_true, self.friction = z(6), z(), z(6)
        self.prev_a, self.a, self.steps, self.max_steps = z(10), z(10), z(), z()
        self.push, self.push_left = z(1, 3), z()
        self.forces, self.sat, self.sums = z(2), z(), z(6)
        self.start_q = t([0.6, 0.4, 0.4])
        self.finished = {}
        # Once per environment: masses and armature.
        u = lambda r, j: r[0] + (r[1] - r[0]) * torch.rand(n, j, device=dev)  # noqa: E731
        ids = torch.arange(n, device=dev, dtype=torch.int32)
        self.robot.write_joint_armature_to_sim_index(armature=u(DR.armature, 6), joint_ids=self.joints, env_ids=ids)
        bodies = torch.tensor(self.robot.find_bodies([f"{j}_link" for j in sim.JOINTS], preserve_order=True)[0], device=dev)
        mass = self.robot.data.body_mass.torch[:, bodies].clone() * u(DR.mass, 6)
        mass[:, 4:5] += u(DR.payload, 1)
        self.robot.set_masses_index(masses=mass.contiguous(), body_ids=bodies, env_ids=ids)
        self.hardness = torch.full((n,), 0.002, device=dev)  # s, the contact's time constant: PhysX's is rigid
        self.mujoco = "newton" in type(self.robot).__module__
        if self.mujoco:
            self._floor_hardness_setup()

    def _floor_hardness_setup(self):
        """MuJoCo Warp: the arm's contacts take precedence over the floor's (geom priority), so
        the friction and hardness drawn for the arm's shapes in each environment are the floor's."""
        import warp as wp
        from isaaclab_newton.physics.newton_manager import NewtonManager

        model, mjw = NewtonManager.get_model(), NewtonManager._solver.mjw_model
        on_body = mjw.geom_bodyid.numpy() != 0
        priority = mjw.geom_priority.numpy()
        priority[on_body] = 1
        mjw.geom_priority.assign(priority)
        self._ke = wp.to_torch(self.robot._root_view.get_attribute("shape_material_ke", model)[:, 0])
        self._kd = wp.to_torch(self.robot._root_view.get_attribute("shape_material_kd", model)[:, 0])
        self._mu = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        self._changed = NewtonManager.add_model_change

    # --- what is so -------------------------------------------------------------------

    def believed(self):
        return self.robot.data.joint_pos.torch[:, self.joints] + self.bias

    def true_heights(self):
        """Of the jaws' tips over the floor."""
        p = self.robot.data.body_link_pos_w.torch[:, self.jaw_bodies]
        q = self.robot.data.body_link_quat_w.torch[:, self.jaw_bodies]
        return (p + quat_apply(q, self.tips_local.expand(self.num_envs, -1, -1).contiguous()))[:, :, 2]

    # --- a step ------------------------------------------------------------------------

    def _pre_physics_step(self, actions):
        self.a = actions.clamp(-1, 1)
        self.space.act(self.a, self.servos.meas_q[:, :4])
        begin = (self.push_left <= 0) & (torch.rand(self.num_envs, device=self.device) < DR.push_prob)
        v = torch.randn(self.num_envs, 1, 3, device=self.device)
        self.push = torch.where(begin[:, None, None], DR.push_force * v / v.norm(dim=2, keepdim=True), self.push)
        self.push_left = torch.where(begin, torch.randint(5, 15, (self.num_envs,), device=self.device).float(), self.push_left)
        f = self.push * (self.push_left > 0)[:, None, None]
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(forces=f, torques=torch.zeros_like(f), body_ids=self.wrist,
                                                                          is_global=True)
        self.push_left -= 1
        self.sub, self.sat = 0, torch.zeros_like(self.sat)

    def _apply_action(self):
        s = self.servos
        if self.sub % sim.IMP_EVERY == 0:
            (q, kp, kd, tau), (gq, gkp, gkd) = self.space.command(s.meas_q[:, :4])
            z = torch.zeros(self.num_envs, 1, device=self.device)
            six = lambda a, g: torch.cat([a, z, g[:, None]], 1)  # noqa: E731
            s.command(torch.cat([q, self.goal.roll[:, None], gq[:, None]], 1), torch.zeros(self.num_envs, 6, device=self.device), six(kp, gkp), six(kd, gkd), six(tau, z[:, 0]), self.impedance)
        self.sub += 1
        tau = s.step(self.believed(), self.robot.data.joint_vel.torch[:, self.joints])
        self.sat += (s.tau_out[:, :4].abs() >= s.tau_lim[:, :4] * 0.99).float().mean(1) / sim.SUBSTEPS
        self.robot.set_joint_effort_target_index(target=tau, joint_ids=self.joints)

    def _get_dones(self):
        self.steps += 1
        t = self.steps / ref.POLICY_HZ
        g = self.goal
        up = self.contact.data.net_normal_forces_w_history.torch[:, :, :, 2].abs()  # (n, physics steps, bodies)
        f = self.forces = up[:, :, self.jaw_feels].mean(1)
        bad = (up[:, :, self.others_feel] > 0.01).any(2).float().mean(1)
        q = self.believed()
        mid = (batch.jaw_tips(self.arm, q[:, :4], q[:, 5], g.roll)[:, :, :2].mean(1) - g.xy).norm(dim=1)
        self.high = self.true_heights()
        high = (self.high - 0.002).clamp(min=0)
        off = (q[:, 5] - g.gripper_at(t)).abs()
        on = f > 0.05
        miss = (f - g.force[:, None]).abs()
        press = torch.where(on, 0.5 + 0.5 * torch.exp(-miss / 2), 0.0)
        follow = 0.5 * torch.exp(-off / 0.3) + 0.5 * torch.exp(-off / 0.05)
        there = torch.exp(-mid / 0.03)
        r = 1.0 * closeness(mid) + 0.25 * (0.5 * closeness(high) + 0.5 * torch.exp(-high / 0.004)).sum(1) + 1.5 * follow
        r = r + there * (0.4 * press.sum(1) + 1.5 * press.amin(1)) * follow
        r = r - 0.5 * (~on).float().sum(1) * g.closing(t).float()
        r = r - 0.1 * (f - g.force[:, None] - 2.0).clamp(min=0).sum(1) - 0.05 * ((self.a - self.prev_a) ** 2).sum(1)
        r = r - 0.5 * bad - 0.2 * self.sat
        broken = self.servos.tripped | ~torch.isfinite(q).all(1)
        self.reward = torch.nan_to_num(r) - 10.0 * broken
        self.prev_a = self.a
        row = torch.stack([on.all(1).float(), miss.mean(1), mid, off, f.amax(1), torch.ones_like(mid)], 1) * g.closing(t).float()[:, None]
        self.sums[:, [0, 1, 2, 3, 5]] += row[:, [0, 1, 2, 3, 5]]
        self.sums[:, 4] = torch.maximum(self.sums[:, 4], row[:, 4])
        over = self.steps >= self.max_steps
        # Figures of the sweeps that end now, as sim.SweepEnv's "log".
        i = (broken | over).nonzero()[:, 0]
        self.finished = {}
        if len(i):
            x, k = self.sums[i], self.sums[i, 5].clamp(min=1)
            self.finished = {"both_down": x[:, 0] / k, "force_err_N": x[:, 1] / k, "middle_m": x[:, 2] / k, "grip_err": x[:, 3] / k,
                             "peak_N": x[:, 4], "fault": broken[i].float()}
        return broken, over

    def _get_rewards(self):
        return self.reward

    def _get_observations(self):
        s, i = self.servos, self.arm_and_gripper
        now = s.meas_q[:, i], s.meas_qd[:, i], s.meas_i[:, i]
        t = self.steps / ref.POLICY_HZ
        obs = torch.cat([batch.observe_sweep(self.arm, self.space, *now, self.goal, t, self.prev_a), self.history.add(*now, self.prev_a)], 1)
        high = self.true_heights()
        n, one = self.num_envs, torch.ones(self.num_envs, 1, device=self.device)
        known = torch.cat([
            high / 0.02, torch.exp(-high.clamp(min=0) / 0.003), self.forces / 3.0, self.robot.data.joint_vel.torch[:, self.joints] * 0.5,
            self.bias / 0.03, torch.log(s.k / s.k_nominal), self.friction * 10, (s.goal - s.meas_q) * 20,
            (self.floor_true - self.floor_z)[:, None] / 0.005, self.tilt / 0.02, self.floor_mu()[:, None], self.hardness[:, None] * 100, (self.steps / self.max_steps.clamp(min=1))[:, None]], 1)
        assert known.shape == (n, sim.SweepEnv.priv_dim)
        return {"policy": torch.nan_to_num(torch.cat([obs, known], 1))}

    def floor_mu(self):
        return self._mu.mean(1) if self.mujoco else torch.full((self.num_envs,), 0.6, device=self.device)

    # --- a new episode -------------------------------------------------------------------

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids.long()
        k, g = len(ids), self.goal
        u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(k, *s, device=self.device)  # noqa: E731
        if not hasattr(self, "tilt"):
            self.tilt = torch.zeros(self.num_envs, 2, device=self.device)
        self.bias[ids] = u(-DR.zero, DR.zero, 6)
        self.bias[ids, 4] = 0
        self.friction[ids] = torch.tensor(sim.FRICTION, dtype=torch.float32, device=self.device) * u(*DR.friction_scale, 6)
        self.tilt[ids] = u(-DR.floor_tilt, DR.floor_tilt, 2)
        self.floor_true[ids] = self.floor_z + u(-DR.floor_height, DR.floor_height)
        if self.mujoco:  # from a hard floor to a gym mat: Newton's ke, kd for a time constant at damping ratio 1
            from newton import ModelFlags

            tc = u(*DR.floor_time)
            self.hardness[ids] = tc
            self._kd[ids] = (2.0 / tc)[:, None]
            self._ke[ids] = (1.0 / tc**2)[:, None]
            self._changed(ModelFlags.SHAPE_PROPERTIES)
        pan, radius = u(-1.2, 0.4), u(*sim.SweepEnv.RADIUS)
        roll = g.roll[ids] = u(-ref.ROLL, ref.ROLL) * (u(0, 1) > 0.15)  # some straight, as before
        psi = self.arm.turn_sign * pan
        way = torch.stack([torch.cos(psi), torch.sin(psi)], 1)
        g.xy[ids], g.force[ids], g.q_open[ids], g.q_closed[ids] = radius[:, None] * way, u(*ref.SWEEP_FORCE), u(0.4, 1.0), ref.SHUT
        g.q_open[ids] = 0.4 + (g.q_open[ids] - 0.4) * (0.3 + 0.7 * torch.cos(roll) ** 2)  # see sim.SweepEnv
        g.t_down[ids], g.t_close[ids] = 1.0, u(*ref.SWEEP_TIME)
        above = batch.sweep_pose(g.xy[ids], self.floor_z + u(0.035, 0.085), g.q_open[ids], roll)
        near = torch.atan2(above[:, 1], above[:, 0]) / self.arm.turn_sign
        q4 = self.arm.ik(above, torch.cat([near[:, None], self.start_q.expand(k, -1)], 1), iters=50) + 0.05 * torch.randn(k, 4, device=self.device)
        q4 = torch.minimum(torch.maximum(q4, self.arm.q_min), self.arm.q_max)
        q = torch.cat([q4, roll[:, None], g.q_open[ids][:, None]], 1)
        e = ids.int()
        pose = torch.zeros(k, 7, device=self.device)
        pose[:, :3] = self.scene.env_origins[ids]
        pose[:, 2] -= self.floor_true[ids]
        pose[:, 3:] = quat_from_euler_xyz(self.tilt[ids, 0], self.tilt[ids, 1], torch.zeros(k, device=self.device))
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=e)
        self.robot.write_joint_position_to_sim_index(position=q, joint_ids=self.joints, env_ids=e)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=self.joints, env_ids=e)
        self.servos.reset(ids, q + self.bias[ids])
        f, v = self.friction[ids], self.servos.d[ids]
        if self.mujoco:
            # As viscous friction: a drive that had no gains when the model was built does not exist in
            # MuJoCo Warp, and its damping goes nowhere without a word (so it was until 2026-12-18).
            self.robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=f, joint_viscous_friction_coeff=v,
                                                                     joint_ids=self.joints, env_ids=e)
        else:  # PhysX tells friction at rest from friction in motion; MuJoCo has the one
            self.robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=f, joint_dynamic_friction_coeff=f,
                                                                     joint_ids=self.joints, env_ids=e)
            self.robot.write_joint_damping_to_sim_index(damping=v, joint_ids=self.joints, env_ids=e)
        self.space.reset(ids, self.servos.meas_q[ids, :4], self.servos.meas_q[ids, 5])
        self.history.reset(ids)
        for x in (self.prev_a, self.steps, self.push_left, self.sums, self.forces):
            x[ids] = 0
        self.max_steps[ids] = torch.floor((g.t_down[ids] + g.t_close[ids] + sim.SweepEnv.HOLD_S) * ref.POLICY_HZ)
