# Picking up Lego with the SO-101 on r1

Goal: the arm on r1 picks Lego pieces off the floor (lying apart and in piles), says what
each one is (colour, kind, part number) and drops it in a bin. Few libraries: MuJoCo
(physics and pictures, one package), NumPy, Pillow, and PyTorch for training. Not LeRobot,
not Isaac.

## The plan

Simulation first, with a teacher that cheats:

1. **Scene** (`scene.py`, done): r1 and the arm from `description/obot3_so101`, servos as
   position actuators with the STS3215's torque, pieces from the LDraw library
   (`ldraw.py`) dropped in the arm's reach, the robot's cameras.
2. **Teacher** (`expert.py`, working): reads where every piece is from the simulator,
   picks a top-down grasp that the arm reaches without touching the robot or the
   neighbours, and carries the piece away. Its runs are the demonstrations, so no leader
   arm is needed; its success rate is the bar.
3. **Part classifier**: a small network trained on LDraw parts drawn in thousands of
   poses, colours and lights; it says part number and colour from a crop of the camera.
4. **Camera policy**: learns the teacher's moves from the robot's own camera pictures and
   joint angles (behaviour cloning, chunks of moves at 10-30 Hz, the servos at 200 Hz in
   obot-rtd). Corrected where it goes wrong by asking the teacher what it would have done
   there (DAgger), which the simulator makes free.
5. **Orchestrator** (slow, one decision per pick): which piece next, which bin, when to
   drive closer; keeps the inventory.
6. **Real arm**: the same policy on r1, checked piece by piece, with real pictures added.

## Running it

```
uv venv -p 3.12 ~/venvs/obot-sim && VIRTUAL_ENV=~/venvs/obot-sim uv pip install mujoco numpy pillow
mkdir -p ~/obot-data/ldraw && cd ~/obot-data/ldraw && curl -O https://library.ldraw.org/library/updates/complete.zip && unzip -q complete.zip
cd ml/lego
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python scene.py OUT_DIR       # pictures from each camera
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python expert.py "" SEED       # the teacher on 10 pieces
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python expert.py OUT_DIR SEED  # ... with a GIF
```

The LDraw library (CC BY 4.0) is 620 MB unpacked; `LDRAW=...` points elsewhere. On this
PC MuJoCo draws on the CPU (llvmpipe, about 10 ms a 640 x 480 picture); the WSL GPU path
(`GALLIUM_DRIVER=d3d12`) was 70 times slower. Without pictures the simulation runs about
30 times faster than real time.

## What the simulation says so far (2026-12-15)

- **Reach**: pointing straight down, the gripper reaches the floor 10-24 cm from the
  shoulder axis, from the deck edge to about 34 cm ahead. Pieces under the deck front are
  out of reach: the robot has to back up.
- **Cameras**: the D435, 14 cm up and level, sees nothing nearer than about 50 cm, so none
  of the pick area. The wide CSI camera's place and lens are guesses in `scene.py`.
- **Teacher**: 72 % of reachable pieces picked over 8 scenes with the jaw tips 0.5 mm off
  the floor and the gripper at a quarter of stall torque (deeper and gentler both helped).
  By part over 36 scenes: 2 x 4 and 2 x 2 bricks 43/43, long bricks and plates 80-90 %,
  1 x 1 plates, tiles, 2 x 3 plates and the round 1 x 1 brick 20-30 %: the stock jaws are
  rounded at the tips, so a flat piece touches only their last 3 mm and squeezes out.
- **Servos**: soft servos (20 N m/rad) sagged 12 mm at the floor; the model now uses
  100 N m/rad. Both numbers are guesses until step responses are read off the real arm.

## Next

- The wide camera's place and lens, then its pictures in the scene.
- Grasps for flat pieces: tilted approaches, sliding a jaw under, or Lego fingertips.
- Piles: pieces on top of each other, picked from the top.
- Bins on the deck, the inventory, the part classifier.
