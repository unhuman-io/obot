# A learned impedance controller for the arm

Goal: a network trained in physics simulation that runs on r1's Jetson, reads the arm's
actuators as they move and sets their impedance (where each joint is pulled to, and how
stiffly), so that the arm meets the world (the floor, a Lego piece, a pile, a bin's edge)
softly and reacts in real time instead of following a stiff planned path. obot-rtd keeps
the fast loop; the policy runs above it at a lower rate. Both a joint-space and a
task-space version are trained, in MuJoCo first and then Isaac Lab.

Code: `ml/impedance/` (the simulation, training, the runner on the robot), `docker/learn/`
(the container), and Impedance mode for the Feetech arm in obot-rtd
(`rt/src/actuator/obot_driver.cpp`, `servo_stiffness` in the configuration).

## The loops and their rates

```
policy (ONNX, 50 Hz)  ->  joint or task space (arm.py, 200 Hz)  ->  shm RobotCommand, Impedance
  -> obot-rtd (1 kHz): goal = q_meas + clamp(kp (q* - q) + kd (qd* - qd) + tau, tau_max) / servo_stiffness
  -> Feetech bus thread (~200 Hz): goals out, positions, speeds, currents back
  -> each STS3215's own position loop (its P gain, dead band, torque limit)
```

**Impedance on a position servo.** The SO-101's STS3215s only take goal positions (their
own loop, gains set in the servo); obot-rtd until now treated Impedance like Position for
them. With `servo_stiffness` set for a joint (N m/rad: the servo's loop seen as a spring),
obot-rtd now puts the torque our impedance asks for into the goal: it sets the goal
`tau / servo_stiffness` away from the measured position. Without the key nothing changes
(Position and Impedance both go straight to the target), so the Lego loop and every other
client behave as before. This is the usual way to get compliance from hobby servos; its
limits are the servo's dead band and friction (small torques do nothing), and a 200 Hz
bus with a few ms of latency, which bounds how stiff a joint can be made before it rings.
The simulation models this chain, so the policy learns within those limits.

With `servo_stiffness` set, an Impedance target also skips obot-rtd's setpoint filter: it
moves at up to `qd_max`, without the filter's braking for each new target, which had it
trail a policy's moving target by up to 0.19 rad. `qd_max` still bounds the target's speed,
`kp_max` and `tau_max` the push, and a joint faster than 1.5 times `qd_max` is a fault, in
the simulation too (it ends the episode).

**Later, true torque.** The STS3215 has an open-loop PWM mode (mode 2: register 33; the
PWM in register 44). obot-rtd could run a torque loop there from the reported current, at
the bus rate. Worth trying once the goal-shift version is measured; the same policy
interface (Impedance commands) stays.

**Rates on the Nano.** The policy is an MLP of two 256-wide layers on the present moment
and the last 0.72 s. The first, smaller one (34 inputs, 128 wide) took 0.1 ms on the Nano's
CPU with onnxruntime, so 50 Hz is limited by the bus, not the network. The runner
(`run_policy.py`) is Python at 200 Hz; if its timing proves ragged on the Nano, it moves
into C++, or its task-space part into obot-rtd.

**Memory.** With the floor up to a centimetre from where the robot believes it is, one
moment's measurements do not say whether the tips touch. Without memory the sweep kept both
tips down for 72 % of the closing when the uncertainty was small and 31 % when it was as
wide as it is now. So the policy also gets what it measured and did over the last 0.72 s
(`arm.History`), and in training the critic, which never leaves the simulation, is told the
truth (tip heights, forces, floor, errors).

## Two action spaces

Both are 8 numbers in [-1, 1] at 50 Hz, for the four joints that move the hand
(shoulder pan, shoulder lift, elbow, wrist flex; wrist roll and the gripper are held):

- **Joint**: move each joint's target by up to 0.04 rad, and set each joint's stiffness
  (0.3 to 12 N m/rad, log scale). Damping follows from the stiffness (zeta 0.7).
- **Task**: move the finger tips' target (x, y, z, pitch) by up to 8 mm / 0.04 rad, and
  set the stiffness along x, y, z (30 to 1500 N/m) and in pitch (0.2 to 6 N m/rad). Four
  joints for four coordinates, so the Jacobian is square: the joint target is the inverse
  kinematics of the task target, the joint stiffness J^T K J. obot-rtd takes one kp per
  joint, so the runner sends the diagonal as kp and the coupling as a feed-forward torque,
  recomputed at 200 Hz from the newest position.

The kinematics come from the `[arm]` table of `config/obot1_so101.toml`, the same numbers
obot-rtd and the teleoperation use; `test_arm.py` checks them against the MuJoCo model
(within 1 cm over the workspace).

## The simulation

`ml/impedance/sim.py` builds r1 and its arm from `ml/lego/scene.py` (no pieces), with the
servos as torque motors driven by a model of the chain above: obot-rtd's goal shift with
the configured stiffness; the bus every 4 to 7 ms with 1 to 6 ms latency; and each
servo as measured on r1 (next section), give or take a quarter to a half. The gripper
carries 0 to 30 g more, and now and then there is a
2 N push on the wrist. All drawn per episode.

So are the things the policy cannot see: each joint's zero (2 degrees either way, what
r1's are known to), where each link sits on the one before (2 mm, 1 % and half a degree),
the links' masses (20 %), the servos' torque limit (0.7 to 1.1 times), backlash and gearbox inertia, and the floor: 5 mm up or down, 1 degree of tilt,
friction 0.15 to 1.0, from hard floor to gym mat. Where the hand is in the plane is judged
by the kinematics the robot has, since without a camera it cannot know better; contact
with the floor is judged by the truth. All of this is `DomainRandom` in sim.py.

**First task, "touch"**: bring the finger tips to a goal and, in half the episodes, press
the floor there with a given force (0.5 to 3 N) and hold it. There is no force sensor: the
policy has the servo currents and how far each joint is from its goal. A stiff position
controller cannot do this (it either stops short or pushes to the torque limit), so it
tests the thing we want before the harder Lego tasks.

**Second task, "sweep"** (`--task sweep`, Lee's idea): both jaw tips go down on the floor
around a point and slide along it, staying on it, while the gripper closes at a given
pace, each tip pressing with a given force (0.3 to 1.5 N). It is how a hand gets a flat
plate off a floor. The moving jaw swings on an arc, so the hand has to lean back (pitch
-1.87 with the gripper 0.9 rad open) and come upright as it closes (-1.53 at 0). The
gripper's target and stiffness are two more actions (10 in all), and the policy sees how
far each tip should be above the floor, which can be a centimetre off, so it has to feel
the floor. The wrist roll stays at 0: the jaws open in the arm's plane, away from the robot,
with the point 0.17 to 0.23 m from the pan axis. Next: other roll angles, and a piece
between the jaws.

**Then, toward the Lego pick** (the project's goal): (1) descend onto a piece and stop at
first contact with a light force, from the positions `pick.py` plans; (2) close on a piece
in a pile, pressing into it gently; (3) the whole pick with the scene's pieces (convex
hulls, 1 ms steps, much slower: this is where GPU simulation earns its keep).

## Training

```
docker/learn/run.sh python train.py --space joint --steps 5e6 --out /data/impedance/joint1
docker/learn/run.sh python train.py --space task  --steps 5e6 --out /data/impedance/task1
```

PPO (`train.py`), the simulation on the CPU in one process per core, the network on the
GPU if there is one. About 3500 steps a second on this PC's WSL with 11 processes. It
writes `policy.onnx` (with the observation normalisation inside) and `log.csv`.
`evaluate.py DIR` runs the ONNX file as the robot would, in simulation, next to a stiff
task-space position controller, and prints success rates, distances and force errors.

**Machines.** This PC (WSL, RTX A4000) and the Linux PC with the RTX 5080 (24 cores) run
the same container (`docker/learn/Dockerfile`, the repository mounted at `/obot`, data at
`/data` = `~/obot-data`). For the GPU in the container the host needs the NVIDIA Container
Toolkit; WSL has it, the 5080 PC does not yet (installing it needs sudo there).

**Isaac Lab** (`ml/impedance/isaac/`, Isaac Lab 3.0.0 in NVIDIA's container): the same sweep
for thousands of arms on the GPU, on MuJoCo Warp or PhysX (`--engine`), with the same
controller, servo and bus model (`batch.py`, held to the numpy originals by
`test_batch.py`), observations, reward and network. So a policy trained in any of the three
simulators runs in the others and on the robot, and how it does in one it was not trained
in says something about how it will do on the real arm. On the 5080 with 4096 arms, beside
a CPU training run: 41000 steps a second on MuJoCo Warp, 27000 on PhysX.

```
docker/learn/run.sh python isaac/make_asset.py /data/impedance/so101_isaac       # the arm, once
export ACCEPT_EULA=Y        # NVIDIA's license for Isaac Sim, see run.sh
ml/impedance/isaac/run.sh convert /data/impedance/so101_isaac                    # to USD, once
ml/impedance/isaac/run.sh check.py --engine isaacsim_physx                       # is it the same arm?
ml/impedance/isaac/run.sh train.py --space task --engine newton_mjwarp --out /data/impedance/NAME
ml/impedance/isaac/run.sh train.py --space task --engine isaacsim_physx --play /data/impedance/NAME
```

On this PC (WSL), where Isaac Sim's container is not supported, `isaac/run_wsl.sh` runs the
same programs in Isaac Lab without Isaac Sim, on MuJoCo Warp or standalone PhysX
(`--engine ovphysx`), from a checkout in `~/isaaclab`. The RTX A4000 does 13000 steps a
second there on PhysX, so it is for trying things and for looking; training is for the 5080.

What it leaves out against `sim.py`: links' lengths and angles are as configured (the joints'
zeros still vary), and friction, masses and armature are drawn once for each arm, not per
episode.

## r1's servos, measured (2026-12-17)

`servo_id.py` moved one joint at a time in the air for six and a half minutes (slow ramps,
sines, small steps at three poses) and `servo_fit.py` found the numbers with which the
simulated servo follows the recorded goals as the real one did, to within 2 mrad rms (the
shoulder lift 6). In the simulation, K_SERVO and what follows it in sim.py:

| | stiffness, N m/rad | damping, N m s/rad | friction, N m | behind the goal at 1 Hz |
|---|---|---|---|---|
| shoulder pan | 19 | 0.8 | 0.05 | 85 ms |
| shoulder lift | 28 | 0.9 | 0.40 | 120 ms |
| elbow | 34 | 1.6 | 0.30 | 90 ms |
| wrist flex | 28 | 1.4 | 0.13 | 95 ms |
| wrist roll | 50 | 2.2 | 0.06 | 65 ms |
| gripper | 10 | 0.5 | 0.03 | not looked at |

Of that lag 10 to 30 ms is plain delay, the rest the servo's damping against its stiffness.
The current a servo reports is what it takes from the supply: without a sign and about as
the torque squared, 0.1 A at 1 N m and next to nothing below 0.3 N m, so a light touch does
not show in it; how far a joint stays from its goal shows more. The friction at the
shoulder lift is 1.6 N at the finger tips at 25 cm: forces on the floor below that are hard
to hold.

The guesses before this were a stiffness of 100 N m/rad, hardly any damping, and no delay
in the servo. The best policy trained on those (PhysX, task space: both tips down 70 % of
the closing) keeps them down 1 % of it with the measured servos. All results below are
from before, and say nothing about r1.

## Results with the guessed servos (2026-12-17, simulation only)

The sweep in task space: how much of the closing both tips were on the floor, and in
brackets how many sweeps succeeded (90 % of the closing, the middle within 1.5 cm, the
gripper within 0.1 rad). 300 sweeps in sim.py, 2048 in the others.

| trained in (steps) | sim.py | MuJoCo Warp | PhysX |
|---|---|---|---|
| sim.py (2e7) | 64 % (6 %) | 26 % (2 %) | 36 % (4 %) |
| MuJoCo Warp (1e8) | 64 % (5 %) | 94 % (56 %) | 69 % (4 %) |
| PhysX (6e7) | 70 % (2 %) | 91 % (30 %) | 78 % (6 %) |

Joint space did better than task space in sim.py: the sweep 82 % against 64 %, the touch
task 61 % of episodes succeeding against 50 %.

The same in joint space:

| trained in (steps) | sim.py | MuJoCo Warp | PhysX |
|---|---|---|---|
| sim.py (2e7) | 82 % (10 %) | 47 % (4 %) | 58 % (6 %) |
| MuJoCo Warp (1e8) | 62 % (1 %) | 95 % (40 %) | 69 % (2 %) |
| PhysX (1e8) | 75 % (0 %) | 76 % (0 %) | 87 % (0 %) |

The last one closes 8 to 11 cm from the point it should: it learned to slide without going
there, so its contact figures do not compare. The reward for the middle is too weak next to
the one for contact. One run each: differences of a few percent mean nothing.

## With the measured servos (2026-12-18)

The sweep retrained on the measured servos, with contact paid for only near the point: the
middle is now 1 to 7 mm off, but a policy kept both tips down only in the simulator it was
trained in (MuJoCo Warp, joint space: 84 % at home, 19 % in PhysX, 3 % in sim.py).

Two reasons found so far, both in the floor. In sim.py the jaws' contacts had priority over
the floor's (scene.py makes them so for Lego pieces), so the jaws slid on every floor with a
friction of 0.1 and its hardness never varied; put right, the same policy does 57 % there
with nothing drawn at random, 24 % with everything. And it depends on a soft floor: 76 % on
one with a contact time constant of 20 ms, 17 % at 2 ms. Isaac Lab's floor is soft and
always the same (Newton's default shape stiffness is 2500 N/m): its hardness has to be
drawn there too before a policy from it can be trusted.

**Hand space** (`--space hand`, arm.HandSpace): task space along the gripper's own axes:
along the hand, the way the jaws open, and across them, wherever the arm is turned and
however the hand leans. Moves that would take a joint over its speed are now slowed as a
whole, so the hand keeps its direction (before, each joint was clipped by itself).

**The sweep works on r1 (2026-12-18, afternoon).** sweep_joint_physx_9 (PhysX, joint space, with
the damping right, gravity compensation, 1.5 to 4 N a tip, and shutting rewarded) did three
sweeps out of three: both tips 1 to 5 mm below the height of first touch all through the
closing, the hand 20 degrees more upright at the end, the jaws shut, the middle within 10 mm.
In simulation it succeeds in 38 % (PhysX), 49 % (MuJoCo Warp) and 41 % (sim.py). The hand
space policy of the same batch keeps both tips down half the time and was not tried.
`trial.py` first finds the floor: it presses down until the shoulder falls behind (-0.2426
there). Pressed on, the printed jaws bend by some millimetres.

**Real plates (r1, 2026-12-19): 7 picks of 7.** The light 2 x 2 tile 4 times, an orange 2 x 6 plate
(16 x 48 mm, with studs) 3 times in another place; all but the first aimed by aim.py alone, run
by batch.py. Each was held 6 cm up for 2 s and put back, which moves it about 1 cm outward.
Not tried: more than 20 degrees off square, nearer than 17 cm to the pan axis, wider than 18 mm.

**The first real piece (r1, 2026-12-19).** A light 2 x 2 tile (16 mm, 3 mm thick) on bare floor,
turned 19 degrees from the arm: one sweep of sweep_joint_physx_9, aimed from the picture
(aim.goal_for), picked it up at the first try, held it 6 cm up and put it back (`trial.py
--grasp`). The corners were read off the picture by hand: aim.py saw the tile 3 mm too
narrow and refused it. One try says little about how often it works.

**A thin plate between the jaws (2026-12-18, simulation).** `--task pick`: a 3.2 mm plate of 12 to
32 mm a side, turned up to 0.3 rad and 4 mm off, then a lift that is the same for every
policy. sweep_joint_physx_9, which never saw a plate, picks up 40 % of 300. Going on
training with the plate did nothing (39 % after 2e7 steps, its return falling all the way).
What helps is aim: with the plate where the hand really goes, to 3 mm, and turned by less
than 0.1 rad, the same policy gets 58 of 100; blind, the joints' errors put the jaws beside
it about a quarter of the time.

**Found later (2026-12-18):** on MuJoCo Warp the servos' damping was missing altogether, from
the day the measured servos went in: that, more than the floor, is why policies from there
failed elsewhere (sweep_joint_mjwarp_7: 96 % of the closing there, 41 % in PhysX, 54 % in
sim.py; with the damping in, 60 % there too). Results from MuJoCo Warp with run numbers 3 to
7 are with undamped joints. check.py now reads friction and damping back from the engine.
The tips are also asked for 1.5 to 4 N now, more than the shoulder's friction (1.6 N at the
tips), instead of 0.3 to 1.5.

## On r1 (2026-12-17 and 18)

`trial.py`: five sweeps at one spot, no faults. The policy from sim.py (sweep_hand_cpu_5)
came down, rested on the floor and slid the tips together within 8 mm of the point. The one
from MuJoCo Warp (sweep_hand_mjwarp_4) stopped 8 to 9 mm above the floor and closed there:
so soft that friction held it up. The floor there is at z -0.243 by the joints, 5 mm lower
than told. Both left the tips 2 cm apart, as trained (0 rad; the jaws meet at -0.2). Since
then: shut at -0.2, a least stiffness, gravity compensation, and the floor's hardness drawn
on MuJoCo Warp.

## Before it runs on r1

1. Measure the servos: done, see above.
2. Set `servo_stiffness` in `config/obot1_so101.toml` (and `kp_max`, `kd_max`: Impedance
   gains are clamped to them, and they default to four times `kp`, which is 0 here), build
   and deploy obot-rtd. Redeploying and restarting obot-rtd on r1 goes through the
   coordinator.
3. `run_policy.py --dry-run` on the robot first (reads, runs the network, prints what it
   would send), then the arm Active, over the floor with nothing around, short runs.

## Open questions

- Whether the goal shift gives usable compliance with the STS3215's dead band, or PWM mode
  is needed from the start: measured in step 1.
- Gravity: every command now carries the torques that hold the arm up (`Arm.gravity`, from the
  model's masses), so a soft spring does not sag (0.4 mm in a second instead of 3 in the
  simulation). On r1 the shoulder's sag at three poses has the model's proportions; the
  size is not checked separately from the servos' stiffness. It does not cure hovering:
  friction holds the hand up with or without it.
- How hard the floor is hit on landing, and whether the servo currents are clean enough on
  r1 to feel 0.5 N at the tips: the simulation's current noise (0.03 A) is a guess.
