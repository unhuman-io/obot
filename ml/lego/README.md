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
2. **Teacher** (`expert.py`, working, piles and bins too): reads where every piece is from the simulator,
   picks a top-down grasp that the arm reaches without touching the robot or the
   neighbours, and carries the piece away. Its runs are the demonstrations, so no leader
   arm is needed; its success rate is the bar.
3. **Part classifier** (`crops.py`, `parts_net.py`, `see.py`, first version): a small network trained on LDraw parts drawn in thousands of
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
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python expert.py "" SEED [PILE]       # the teacher sorts 12 pieces (PILE of them heaped)
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python expert.py OUT_DIR SEED [PILE]  # ... with a GIF and inventory.json
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python crops.py ~/obot-data/lego/crops_train.npz 60000 1   # classifier pictures
~/venvs/obot-ml/bin/python parts_net.py train TRAIN.npz VAL.npz ~/obot-data/lego/parts1        # train (GPU)
MUJOCO_GL=egl ~/venvs/obot-sim/bin/python see.py ~/obot-data/lego/scenes_val.npz 40           # whole-scene crops
~/venvs/obot-ml/bin/python parts_net.py eval ~/obot-data/lego/parts1/parts_net.pt ~/obot-data/lego/scenes_val.npz
~/venvs/obot-sim/bin/python camera_mount.py OUT_DIR   # the wide camera's mount, STL (needs manifold3d)
# the detector, and sorting from the picture alone (obot-ml also needs mujoco and manifold3d)
WORKERS=8 MUJOCO_GL=egl ~/venvs/obot-sim/bin/python detect_data.py ~/obot-data/lego/detect_train 6000 200000
~/venvs/obot-ml/bin/python detect_net.py train ~/obot-data/lego/detect_train ~/obot-data/lego/detect_val ~/obot-data/lego/detect1 25
MUJOCO_GL=egl ~/venvs/obot-ml/bin/python detect_net.py eval ~/obot-data/lego/detect1/detect_net.pt ~/obot-data/lego/detect_val
MUJOCO_GL=egl ~/venvs/obot-ml/bin/python calibrate.py DETECT_NET.pt 10 0,1,2      # camera + joint offsets from the arm
MUJOCO_GL=egl ~/venvs/obot-ml/bin/python seeing.py DETECT_NET.pt PARTS_NET.pt 10 0,1,2 --modes=armcal,truth > OUT.jsonl
WORKERS=4 MUJOCO_GL=egl ~/venvs/obot-sim/bin/python held.py ~/obot-data/lego/held_train.npz 20000 1 ~/obot-data/lego/detect_train/img  # pieces held to the D435
# train folders and sets are comma-separated, e.g. parts_net.py train A.npz,B.npz,C.npz VAL.npz OUT_DIR 40
```

## The wide camera's mount (`camera_mount.py`)

A wedge that holds the IMX219 board 50 deg down and 45 deg right, lens 1 cm past the
deck's front edge, in place of the old printed block left of the D435. It screws into
that block's two M3-tapped deck holes (12 mm apart, 25.5 mm behind the front edge, 69 and
81 mm left of the middle), with channels above them for a long driver; the board goes on
four M2 self-tapping screws the same way up as before. Board, block and holes are from the
2021 freebot assembly robot2c (obot3_claude docs/r1_wide_camera): check them on r1 first.
`camera_mount.stl` is in print position (foot on the bed); print with supports under the
camera face, PLA or PETG, 4 walls. Nothing of it is in the camera's view. `scene.py` puts
the simulated camera where this mount holds it.

## What the simulation says so far (2026-12-15)

- **Reach**: pointing straight down, the gripper reaches the floor 10-24 cm from the
  shoulder axis, from the deck edge to about 34 cm ahead. Pieces under the deck front are
  out of reach: the robot has to back up.
- **Cameras**: the D435, 14 cm up and level, sees nothing nearer than about 50 cm. The
  wide CSI camera (an IMX sensor left of the D435, 1280 x 720) measured from 3434 features
  matched against the D435 in December's pictures: about 79 x 52 deg with barrel
  distortion, aimed level (5 deg up), so it too sees no floor nearer than about 40 cm.
  Re-aimed 45-50 deg down and 45 deg to the right it sees about 90 % of the pick area (an
  8 mm piece is 25-40 px across); on a post 15 cm higher, 60 deg down, all of it.
  `scene.py` has it re-aimed (`front_pitch`, `front_yaw`); distortion is not modelled.
- **Contacts**: a 1 g piece squeezed by the gripper sank 3 mm into the jaws with MuJoCo's
  usual soft contacts, which made grasps succeed by wedging. Pieces and jaws now use
  near-rigid impedance (0.999-0.9999). Every number before that change was wrong.
- **Teacher**: 94 % of reachable pieces picked over 36 scenes (bricks 96 %, flat and
  small pieces 90 %) with the bare jaws (PLA on ABS, friction 0.35), the tips 0.5 mm off
  the floor and the gripper at a quarter of stall torque.
- **Rubber on the jaws** (modelled as a contact layer over the last 3 cm of the jaw faces,
  not under the tips). Measured again after the fixes below (1 ms step, touch-down) and
  with the bare tips' own friction on the mat (the model had given them rubber's 1.0,
  which held the moving jaw on the mat half shut): on scenes of thin pieces only (plates,
  tiles; true positions, 6 scenes) 0.5 mm firm rubber put 64 of 72 in the right bin, bare
  jaws 56: pieces slipping out on the lift went from 10 to 1. 1 mm: 63. On the mixed
  scenes it is even (108 and 107 of 120) and squeezed-out and slipped pieces go from 7 to
  0. So: thin firm rubber on the inner faces only, the tips bare. (Before these fixes
  rubber looked worse; those numbers were wrong.)
- **Sorting**: the teacher clears the floor highest piece first (the top of a pile first)
  into four bins on the floor right of the robot (bricks, plates, tiles, the rest) and
  writes the inventory (part number, name, colour, bin). Over 24 scenes of 12 pieces each:
  87 % binned scattered, 88 % with half in a heap, 87 % all in one heap; 1-2 pieces in
  the wrong bin (knocked in by a neighbour); about 9 s a piece. Most of the rest are out
  of reach from where the robot stands.
- **Kinematic errors**: with hidden calibration offsets on the arm's joints (random, typical
  size 1, 2, 3 deg; the planner doesn't know them) the blind teacher binned 64 %, 18 % of
  pieces (90 % without). With `feel` (`pick(..., feel=True)`): the camera centres the jaws
  over the piece from 6 and 1.5 cm up (here the simulator's true jaw position with 1 mm of
  noise, standing in for finding the jaws in the picture), and the jaws are lowered until
  the elbow or wrist load jumps (0.04 N m in a 0.5 mm step; the floor gives 0.12-0.14),
  then the planned grasp is shifted by the height error that measured: 83 %, 86 %, 81 %,
  70 % at 0, 1, 2, 3 deg, about 13-17 s a piece instead of 9. 10 scenes of 12 each.
- **Part classifier** (21 parts, 20 colours, 0.9 M parameters, 64 x 64 crops plus the
  crop's width in metres): trained only on lone pieces drawn from all sides it scored 85 %
  on more of the same but 12 % on crops cut from whole scenes through the re-aimed wide
  camera (darker, framed tighter, no clutter). Trained on 75 k crops from 5000 randomized
  scenes (floor, light, camera pose a few mm and degrees off, loose boxes, noise) plus 60 k
  lone pieces: 85.5 % part, 92 % colour, 80 % both, on 607 crops from 40 unseen scenes.
  Its confidence sorts the doubtful ones out: above 0.7, two thirds of the pieces are
  decided from the floor and 96.5 % of those are right; the other third would be held up
  to the D435 (18 cm away, 2-3 x the pixels; reachable, tested in simulation) or put down
  turned and grasped again. The worst mix-ups are the near twins: tile and plate (studs
  or not), slope and brick seen from behind.
- **Detector** (`detect_net.py`, 3 M parameters, one pass over the wide camera's picture
  shrunk to 640 x 360): finds each piece's top middle, its top's height, which way to grip
  it and how wide it is, and the point between the jaw tips. Trained on 24 k pictures of
  6000 randomized scenes (four each: the arm folded, and hovering just over the pieces as
  when picking; `detect_data.py`); it learned the training scenes by heart after 11
  epochs, so more scenes are next. On 1192 pictures of 300 unseen scenes: 84 % of the
  pieces showing 40 px or more found, 1.5 false finds a picture; on the floor 1.1 mm off
  (90 % within 3.9 mm) with the camera's true pose, 11 mm with the pose the mount should
  give (it is off by a few mm and degrees); top height 0.6 mm, grip direction 3 deg, width
  0.3 mm; the jaws 2 px (0.7 mm) off, missed in 11 % of pictures, and in 1 % mistaken for
  something else. Retrained on 72 k pictures (18000 scenes, best after 11 of 15
  epochs): 87 % found (93 % of pieces showing 1000 px or more, 80 % at 300-1000, 24 % at
  100-300), 1.7 false finds a picture, 0.7 mm off on the floor (90 % within 3.3 mm), top
  0.35 mm, grip direction 2.6 deg, width 0.2 mm; the jaws 1.5 px off, missed in 6.5 % of
  pictures, 99 % within 37 px (124 before).
- **The camera's view and the jaws**: aimed 50 deg down, the top of the picture is 1.5 cm
  over the floor at the far edge of the pick area, so the jaws are seen low down: they are
  centred at 1.5 cm over the piece (twice). Seen on its ray at the height the arm thinks it
  is at, the jaws' position is moved along the ray once the floor touch says how far off
  that height was. The jaws are looked for only near where the arm thinks they are
  (25 px once calibrated): searched over the whole picture, the detector's wrong finds
  sent 23 % of the grasps more than 6 mm astray.
- **Calibration with the arm** (`calibrate.py`, no marker): the jaws go to up to 30 spots
  in view pointing down, the detector finds them each time, and at 6 of them the jaws touch
  the floor; one least-squares fit (with the mount's tolerance and the servos' as priors)
  gives the camera's pose and the offsets of shoulder lift, elbow and wrist flex. The pan
  offset can't be told from turning the camera and is left to the camera. About 100 s of
  arm time. Over 30 scenes (mount 8 mm and 2 deg off, joint offsets 0-2 deg): jaws sent to
  a point seen on the floor land 11-15 mm from it before, 1.1 mm after (worst 3.8 mm).
- **Sorting from the picture alone** (`seeing.py`: look, grip the highest piece seen that
  can be gripped, bin it by what the classifier calls it, look again; the simulator only
  scores), 12 pieces a scene, 10 scenes each, in the right bin: with the arm calibrated
  first 68 %, 62 %, 67 % at joint offsets 0, 1, 2 deg; with the camera's pose known to
  0.3 deg but the arm not calibrated 59 %, 57 %, 42 %; the teacher reading the simulator
  86 %, 88 %, 80 %. Calibrated, a grasp lifts its piece about as often as the teacher's
  (65 % against 71 %); what is lost is pieces the camera never sees (20 of 33 left over
  were outside the picture, where the teacher still reaches them) and the classifier: 84 %
  of pieces named right, so 10 % land in the wrong bin.
- **Doubtful pieces held up to the D435** (`seeing.py` mode `+d435`): a piece the
  classifier calls with less than 0.9 is lifted, held 16-22 cm in front of the D435 and
  looked at from both sides (wrist turned half a turn), and the views' and the floor's
  log-probabilities are added. The classifier trained on floor crops only read these
  close views 19 % right; with 20 k rendered views of pieces held in the jaws
  (`held.py`, over random backgrounds) added to its training, 77 % right from one view
  (colour 81 %), with no loss on the floor crops (84 %, colour 94 %). The worst left is
  1 x 2 brick against 1 x 2 Technic brick, whose hole only shows from the long side.
  Sorting with the retrained detector, calibrated, at joint offsets 0 and 1 deg (10 scenes
  each): 55 %, 60 % in the right bin without the look, 61 %, 62 % with it, at a 2 ms step
  (before the fixes below). The same scene run twice differs by up to 3 of 12 pieces (the
  contacts are chaotic), so ten scenes resolve about 5 %.
- **Why grasps failed** (`expert.py`, `scene.py`): replaying each pick and sorting the
  failures found five causes. (1) At a 2 ms step a piece squeezed at an angle was thrown up
  to metres and grips that should hold came apart; at 1 ms none of 45 replayed squeeze-outs
  went faster than 1 m/s and twice as many held. (2) Touch-down waited a fixed number of
  steps, so its timing changed with the step; it now waits 20 ms per 0.5 mm. (3) A load
  still swinging from the last move looked like a touch, and the jaws closed 11 mm over the
  piece; it now waits for the loads to settle. (4) A joint setting off flips its friction
  (0.03 N m each way), which alone passed the touch threshold; the first 2 mm are not
  checked. (5) The load jumps a step after the jaw meets the floor, so the contact is taken
  a step higher: a step too low, the moving jaw (whose tip swings 2 mm below the fixed one)
  dragged on the mat and stalled half shut. And (6) the detector's grip direction for
  square pieces was a median 14 deg off, because modulo 180 deg their two sides average to
  nothing; it now also learns the direction modulo 90 deg (`detect_net.py`, `P_ANG4`;
  fine-tuned from the last one as detect3): 3.7 deg. With true positions 109 of 120 pieces
  now go in the right bin (103 before), 92 % of grasps lift. From the camera, at offsets 0
  and 1 deg: 66 %, 70 % without the look, 68 %, 72 % with it, 14-17 s a piece; 87 % of
  grasps lift (62 % before). Of 240 pieces, 34 were never tried (outside the picture), 10-13
  tried and left, and 33 went in a wrong bin (26 with the look): what is left is seeing
  more of the floor and naming pieces.
- **The IMX219's 4:3 mode** (`LEGO_CAMERA_H=960`, taken as the same lens and width with 240
  more rows, 66 deg high instead of 52: r1's stills in each mode will say if that is so):
  at the mount's aim the picture covers 97 % of where pieces land instead of 90 %. The
  detector trained on 16:9 finds 88.8 % in 4:3 pictures as long as they are padded below as
  in training (without, it saw pieces all along the bottom edge). Sorting, same 10 scenes:
  72 %, 77 % without the look, 78 %, 81 % with it (16:9: 66-72 %); pieces never tried
  because they were outside the picture 12 of 480 (40 in 16:9).
- **Servos**: soft servos (20 N m/rad) sagged 12 mm at the floor; the model now uses
  100 N m/rad. Both numbers are guesses until step responses are read off the real arm.

## One brick with the real arm (`brick_test.py`, `arm_run.py`)

Prepared 2026-12-16, not yet run on r1. `real.py` has r1's real camera (fisheye, fitted to the
floor tiles) and where the real finger tips are. `pick.py` chooses a piece by itself:

```
~/venvs/obot-ml/bin/python pick.py "FRONT*.jpg" OUT_DIR BINS.json        # plan.json, plan.jpg, found.jpg
```

`find.py` puts r1's picture into the form the detector learned on: the simulator's plain lens, and
the real lens's colour shading taken out. That was all it took: trained on simulated pictures only,
the detector found nearly all the real Lego in r1's first picture of it and nothing on the speckled
floor. Each piece then gets a box fitted to its outline, and is taken only if the box fits and both
fingers come down on free floor. Not yet: pieces in a pile (no outline of their own), and their
names (the classifier has not been tried on real pictures). The bins are marked once, as the pixels
of their two front corners on the floor (1280 x 960).

By hand, for one piece, with the corners of its top:

```
~/venvs/obot-sim/bin/python brick_test.py FRONT.jpg OUT_DIR --brick "x,y x,y x,y x,y" --bins "x,y x,y; x,y x,y" --to 0
```

It writes `plan.json` and `plan.jpg` (brick, bins and finger tips drawn in). On the robot, one stage
at a time, looking at a picture in between:

1. A person enables r1 and brings the arm to its starting position (hold LB + A), then lets go.
2. `arm_run.py plan.json STAGE` for hover, down, feel, grip, lift, carry, lower, let_go, leave.
3. The person folds the arm home (LB + A) and disables.

`arm_run.py` never enables the robot. It stops, and the arm holds, when a joint is held back, a
servo is over 58 C, somebody else commands the robot, or its connection goes away. Keep 5 cm
round the brick free; the planner only knows the robot, the camera and the marked bins, and
assumes that nothing else on the floor is higher than 4.5 cm.

Checked: 24 places and turns of a 2 x 4 brick planned into the nearest bin; all stages and stops on
obot-rtd with simulated servos; floor and brick contact only on a pretend arm (`test_arm_run.py`).

## Picking by itself, over and over (`sort_loop.py`, `arm_goto.py`)

First run on r1 on 2026-12-16: about 8 loose pieces off the floor into the nearest bin in a quarter
of an hour, nobody at the controller.

```
~/venvs/obot-ml/bin/python sort_loop.py BINS.json OUT_DIR        # on the PC; stop it with SIGTERM
```

It runs on the PC (the detector is here) and drives r1 over ssh: the arm folds away, six pictures,
`pick.py` plans, `arm_run.py` on r1 does the stages, again. It enables the robot itself, clears a
latched fault, and rests the arm disabled when a servo passes 52 C. Every look is kept in OUT_DIR.
What the real arm taught:

- r1's gripper shuts to -0.23 rad, the model's to -0.175, so for small pieces the grip stage
  could not shut far enough past the piece to feel it and said it had met nothing while the piece
  was in the jaws. The loop lets it shut to -0.22 and goes to the bin whatever the grip stage says;
  whether the piece went is seen at the next look (still there: left alone for 15 min).
- Folded straight ahead, the arm's shadow lies over the pieces and `find.py` takes shadow and
  pieces for one big thing. It looks with the arm folded and turned 0.9 rad to the right. From
  1.2 rad the folded arm leans on the right wheel; turned left it meets the robot at -0.45.
- Odd shapes (a cone, a hollow piece) fit a box worse than bricks: `LEGO_FITS=0.68` for the loop.

Not yet: pieces in a pile, sorting (all goes in the nearest bin it reaches), plates gripped deeper
than 1 mm (the fingers stop 2 mm over the floor), the detector on the Jetson.

## Next

- The wide camera re-aimed on r1 and calibrated with the arm (`calibrate.py`), and its
  distortion in the simulated pictures.
- 0.5 mm firm rubber on the real jaws' inner faces, and a carrying test (shaking) in the simulation.
- Where the bins go on the real robot (on the deck, to carry them, or on the floor).
- More parts in the classifier (hundreds of common ones).
- r1 in the 4:3 mode, if its stills show the taller view; the detector retrained on 4:3.
- The elbow at its torque limit in far poses (a few grasps there still fail).
- Doubtful pieces turned and grasped again (the 1 x 2 brick's hole).
- Turning the base to see and reach the rest of the floor.
- The camera policy, learned from the teacher.
