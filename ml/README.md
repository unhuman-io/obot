# A network trained on what this robot sees

The segmentation network on the robot (docs/host.md, "What things are") was trained on
pictures of bedrooms and offices. In a garage it finds the floor and gets the rest wrong.
This folder is the way to one trained on the garage, from the robot's own pictures:

1. **Drive and keep pictures** (on the robot). `obot collect start garage` tells the page
   server to write the cameras' pictures to a folder each time the base has moved 15 cm or
   turned 10 degrees, with where the base and each camera were; `obot collect stop` ends
   it. Drive it about by hand, or let it map by itself. A quarter of an hour is about 2000
   moments and 1 GB. The run is `~/.local/state/obot/datasets/<time>-garage` there.
2. **Fetch the run** to a computer with a GPU:
   `rsync -a r1:.local/state/obot/datasets/ ~/obot-data/datasets/`
3. **Label** it: `python ml/label.py ~/obot-data/datasets/<run>`. A large network trained
   on ADE20K (the teacher) says what every pixel of every colour picture is; its 150
   classes are folded into the few in `classes.py`. Look at `labels/preview/` before going
   on: the small network can only become as good as these.
4. **Train**: `python ml/train.py ~/obot-data/datasets/<run>... --out ~/obot-data/train/garage1`.
   The same small network the robot runs now (FCN-ResNet18), taught to say what the
   teacher said. A tenth of each drive is kept back to measure on.
5. **Export**: `python ml/export.py ~/obot-data/train/garage1/model.pt` writes
   `~/obot-data/models/garage1/` (ONNX, class names, colours) as the robot reads it.
6. **Check on the rig**: `python ml/rig_check.py ~/obot-data/models/garage1 PICTURE...` has
   the Jetson's TensorRT build it and compares what it says there with here.
7. **Put it on the robot**: copy the folder to `/var/lib/obot/models/` there, point
   `[segmentation] model` at its `fcn_resnet18.onnx`, restart `obot-ui` (the first start
   builds it for the GPU, minutes).

The environment (not the robot's: PyTorch does not belong there):

```sh
uv venv --python 3.12 ~/venvs/obot-ml
uv pip install -p ~/venvs/obot-ml torch torchvision transformers onnx onnxruntime opencv-python-headless pillow numpy
```

Other tools here:

- `drive.py URL --radius R` has the robot map by itself while a run is kept, and ends both.
- `review.py RUN` finds the pictures where the teacher's labels are likely wrong, by the
  depth camera and by what the other pictures call the same place; `--fix` writes
  `labels_fixed/`, which `train.py --labels labels_fixed --leave-out 0.3` uses.
- `floor_check.py RUN MODEL...` says how right networks are about the floor, by the depth
  camera: the one measure that does not rest on the teacher.
- `pilot.py URL look | forward M | turn DEG | goto X Y | begin | keep | end` drives the robot a
  step at a time for whoever decides by looking at pictures (`look` makes one of the
  cameras and the map), and keeps pictures taken standing, so sharp.
- `tour.py URL` (after `pilot.py URL begin NAME`) has the robot stand at one place after
  another on its map, a metre apart, and take pictures all round at each: the sharp
  pictures of `pilot.py` without anybody choosing the places. It picks places with room
  to turn; where one turns out tighter, seen from close by, it does not turn there.

## What this is, and is not yet

- The labels are a teacher's opinion, not the truth. The numbers `train.py` prints say how
  well the small network learnt the teacher. To know how right either is, a few dozen
  pictures have to be labelled by a person and never trained on. That set does not exist.
- The small network answers once for every 32 x 32 pixels (16 x 13 for a picture). That is
  what the Jetson Nano's program expects today, and it is coarse: 15 cm at 2 m. obot-segd
  takes the grid from the network, so a finer one is a change here and a measurement of
  what the Nano's GPU has time for, not a change on the robot.
- Nothing drives by the classes yet. What the pictures also hold for that, and nothing
  here uses so far: every colour picture comes with a depth picture and the camera's place
  on the map, so "floor the robot could drive on" and "something stands here" can be
  labelled by geometry alone, without a teacher, for the network to learn from colour:
  for what the depth camera does not see (closer than its nearest, glass, thin and black
  things, farther than 3.5 m).
