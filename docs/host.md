# Host software

What runs on the robot's computer, without ROS.

```
   policy / script        operator web page          obot record        any other client
        |                    (obot ui)                    |                    |
        +---------------------+---------------------------+--------------------+
                              |   python/  (obot.client.Robot)
                 commands     v     states
        +-----------------------------------------------+
        |  shared memory  /dev/shm/obot                 |   lock-free; the daemon never waits
        |  command mailbox  <-      -> state ring       |   for a client
        +-----------------------------------------------+
                              ^
                              |   rt/   obot-rtd: one SCHED_FIFO thread on an isolated CPU
                              |   cycle: commands -> limits -> motor commands out -> statuses in -> state
        +---------------------+---------------------+
        |  motor-realtime library: Motor / MotorManager |   all motor communication
        +-----------------------------------------------+
        |  CAN FD (MotorCAN)  |  USB (usb_rt)  |  simulated motors
        +---------------------+----------------+
```

- **`rt/`** is the only code that touches actuators. `obot-rtd` reads a robot description
  (`config/*.toml`), runs the control cycle at a fixed period and owns the robot's mode
  (init, idle, active, fault, estop), the watchdogs and the limits.
- **`python/`** is everything else: the client library, the `obot` command, teleoperation,
  the operator web page, recording.
- **`os/`** builds the robot's operating system image.
- **`config/`** holds one file per robot: `obot3.toml` (Orin, CAN) and `obot1.toml`
  (Jetson Nano, USB), plus `bench_wheel.toml`, a single wheel board on USB for checking
  the daemon against real hardware, and `tv.toml`, the test rig: a Jetson Nano with
  cameras and no motor boards, run with simulated actuators.

## Try it without a robot

```sh
sudo apt install cmake ninja-build g++ python3-venv
git submodule update --init --recursive
cd rt && cmake --preset release && cmake --build --preset release && ctest --preset release
B=$PWD/build/release

$B/obot-rtd --config ../config/obot3.toml --sim --no-rt &        # simulated actuators

cd ../python && python3 -m venv .venv && .venv/bin/pip install -e '.[ui,log,dev]'
.venv/bin/obot --config ../config/obot3.toml status
.venv/bin/obot --config ../config/obot3.toml ui --test-camera     # then open http://localhost:8080/
.venv/bin/pytest
```

The same daemon over real CAN sockets, against simulated actuators on virtual CAN:

```sh
sudo modprobe vcan
for i in 0 1 2; do sudo ip link add vcan$i type vcan; sudo ip link set vcan$i mtu 72 up; done
M="--bus arm_a=vcan0 --bus arm_b=vcan1 --bus base=vcan2"
$B/obot-sim-node --config ../config/obot3.toml $M &
$B/obot-rtd --config ../config/obot3.toml $M
```

## The daemon

| | |
|---|---|
| `obot-rtd --config FILE` | run |
| `--check` | validate the configuration and print each CAN bus's load |
| `--sim` | every bus on built-in simulated actuators |
| `--bus NAME=IFACE` | move a bus to another interface |
| `--cpu N`, `--no-rt` | override the control CPU; run without realtime setup |
| `--stats-json FILE`, `--duration SEC` | timing statistics on exit; run for a fixed time |
| `obot-rt-latency --cpu 5 --duration 60` | wake-up latency of a realtime thread on this machine |
| `obot-navd` | keeps the map of the surroundings for the operator page (started by `obot ui`, not by hand) |
| `obot-sim-node --config FILE` | simulated actuators on CAN interfaces (vcan): the firmware's side of the protocol, for testing against the library's CAN code |

### Modes

`init` until every actuator has reported, then `idle`. `enable` moves to `active`; a fault
latches `fault` (drives idle) until `clear`. `stop` (emergency stop) latches `estop` from
any mode and is never displaced by another request.

### What the daemon guarantees

- A command is followed only while it is fresh (`command_timeout_ms`). When the client
  goes quiet, position joints brake to a stop and hold, velocity joints ramp to zero,
  torque joints go to damping. This is a warning (`command_stale`), not a fault.
- Position targets are clamped to the joint range and reach the drive through a velocity
  and acceleration limited filter, so a policy at 30 Hz or a typed number cannot step the
  joint. Tracking a target moving at `v` lags by about `v^2 / (2 qdd_max)`.
- Faults: no status from an actuator for `comm_timeout_cycles` cycles, a drive fault, a
  joint beyond its range by `limit_margin`, velocity above 1.5 x `qd_max`, temperature
  above `temperature_max`, a CAN controller error.
- Commands with non-finite numbers, unknown modes or a timestamp in the future are refused
  as a whole, except that a stop or disable request they carry is still taken.
- One daemon per shared memory name: a second `obot-rtd` refuses to start.
- On SIGTERM the drives receive idle commands before the process exits. obot-controller
  drives also fault by themselves when the host stops talking (their host timeout).

### Actuators

Every actuator but the SO-101 arm's servos runs the obot-controller firmware and is reached
through the [motor-realtime](https://github.com/unhuman-io/motor-realtime) library, which is
built into `obot-rtd` from the submodule `rt/third_party/motor-realtime`. For those the
daemon contains no protocol code of its own: it fills in the firmware's `MotorCommand`, hands it to the
library's `Motor` for that actuator, and takes the `MotorStatus` the library read. A
change of transport or wire format is made in motor-realtime, followed by moving the
submodule to that commit.

| bus `interface` | library class | found by |
|---|---|---|
| a CAN FD interface, e.g. `can0` | `MotorCAN` | the joint's `id` on that interface |
| `usbrt` | `Motor` on the `usb_rt` kernel driver | the board's name (`usb_name`, default: the joint's name) |
| `sim` | a simulated `Motor` inside the daemon | - |
| `feetech:<serial port>` | `FeetechMotor` inside the daemon (`obot/actuator/feetech.h`) | the servo's `id` on that line |

**Feetech servos (the SO-101 arm).** The STS3215 servos share one half-duplex serial line at
1 Mbit/s (`bitrate`), too slow for an exchange every cycle, so the daemon owns the line in a
thread of its own: about every 5 ms it sends all goal positions in one SYNC WRITE and reads
all positions back with SYNC READ (or one READ per servo if they do not answer it). Each
joint's `FeetechMotor` only swaps numbers with that thread, so the realtime loop never waits
on the line; it hands out a status as fresh every cycle while the newest is younger than 50
ms, and none after that (the communication watchdog then faults). Such joints take
`driver = "feetech"` and `position_controller = "drive"`: the servo runs its own position
loop, and `kp`, `kd` and velocity and torque modes are not available (asking for them
faults the joint). Idle turns the torque off; the arm goes limp. `torque_limit` (of the
stall torque) is written into each servo at start, and the thread turns a servo's torque
off and latches a fault when the daemon's commands stop for 200 ms or the servo reports an
overload, overheating or overcurrent. Positions are radians from step 2048, the middle of
the travel set with `python/src/obot/so101.py range`. `config/obot1_so101.toml` is r1 with
the arm; the servos are set up (ids, offsets, limits) with `so101.py`, not by the daemon.

What the daemon adds is the joint's view: position and impedance use the firmware's STATE
controller with gains converted to motor units, velocity uses VELOCITY, torque uses
CURRENT, idle is DAMPED (or OPEN).

The realtime loop itself is the library's `MotorThread`, in its fault tolerant mode: each
period it reads every motor's status (waiting until all have answered, at most the receive
deadline), calls the daemon's control cycle, and writes the commands, over CAN as "command,
reply with your status". The daemon configures it for SCHED_FIFO on the isolated CPU. A
motor that is late or gone does not stop the loop; the control cycle sees that its status
is not fresh and faults the robot after `comm_timeout_cycles`. Things to know:

- All motors have to be there when the daemon starts; it exits with a message naming the
  missing one, and systemd starts it again.
- A board that restarts or is unplugged while the daemon runs is a new device to the OS.
  After a second of errors on it the daemon exits, and the restart opens it again.
- USB boards need the `usb_rt` kernel driver 0.8.0 or newer. In 0.7.1, a board that loses
  power while in use leaves the reading thread deadlocked in the kernel, and the daemon
  can then not be stopped without a reboot. `deploy.sh` checks the version.
- The submodule currently points at the branch of
  [motor-realtime #277](https://github.com/unhuman-io/motor-realtime/pull/277); move it to
  `develop` once that is merged.

### How many joints fit on a CAN bus

Each cycle carries one command and one status per joint, and the daemon refuses to start
if a bus would be more than `max_bus_load` busy in the worst case:

| frames per joint | worst case on the wire | joints per bus at 1 kHz (70 %) |
|---|---|---|
| 48 + 64 bytes CAN FD at 1 / 5 Mbit/s | 307 us | 2 |

So the 1 kHz configuration in `obot3.toml` uses three buses for six joints. The
alternatives are a 2 ms period, a higher data bit rate, or a firmware change that puts
several joints' commands in one frame.

## The shared memory interface

`rt/include/obot/ipc/layout.h` is the definition; `python/src/obot/layout.py` mirrors it
and a test compares the two. A client maps `/dev/shm/<name>`, checks the header, then:

- reads `RobotState` records from the ring (one per control cycle, the last 4096 kept);
- writes `RobotCommand` to the mailbox under `flock()` on the file.

Anything that can map a file can be a client, including a container started with
`--ipc=host`. Bump `kLayoutVersion` when the structs change; clients refuse a region with
another version.

## Operating the robot

```sh
obot ui                     # cameras, state and gamepad driving at http://<robot>:8080/
obot ui --joystick          # the same, and also accept a controller plugged into the robot
obot teleop                 # only a controller on the robot, no web page
obot status | watch | enable | disable | clear | stop
obot record run.mcap        # every state record; opens in Foxglove, PlotJuggler, Rerun
obot viz                    # live plots of every joint and the control loop in the Rerun viewer
obot map-test               # on the robot: it turns and drives by itself, and its map is checked
obot cpu-test               # on the robot: what the software costs in processor time
obot services               # on the robot: which services run; start, stop, restart or logs, and a name (see below)
obot mcp                    # the robot as tools for an AI assistant, over ssh (see below)
obot oled                   # the robot's state on a small display on the computer's header (see below)
obot collect start | stop   # on the robot: keep the cameras' pictures, to train networks on
obot voice                  # on the robot: spoken commands, and what happens said aloud
```

Controller layout (Xbox or any controller the browser reports with the standard mapping):

| | |
|---|---|
| hold **LB** | deadman: nothing moves unless it is held |
| left stick, **RT** | drive and turn; the trigger goes from the configured speed up to the base's limit |
| right stick, D-pad | jog the four arm joints of the selected group; **RB** selects the next group |
| **A**, held | the arm goes home (the poses of `home` in `[arm]`): the hand straight up, then in, then folded where it can be switched off. Held on for another second there, the arm goes out to where work begins (`start`: on r1 in the robot's middle, pointing down); pressed at home it goes there at once, and from there home. Letting go of it or of LB stops the arm; pressed again it goes on. The gripper stays as it is. "Arm home" on the page, held down, does the same |
| **Start** / **B** | enable / disable |
| **Back** / **Y** | clear faults / emergency stop |

| **X** | switch to Cartesian mode and back: right stick moves the tool forward / back and rolls the wrist, the D-pad raises / lowers and pitches it. Needs `[arm]` in the configuration; moves that would leave the joint limits or the reach are not made. With `turn` and `gripper` named there (the SO-101), the right stick moves the hand along the robot's X (forward / back) and Y (left / right, along the wheels' axis), the wrist keeping the fingers' direction, and the D-pad left / right closes / opens the gripper; **RB** changes left / right to roll and pitch. |

How fast full stick is without the trigger is set in the configuration, as a part of the
base's limits (`v_max` and `omega_max` in `[base]`, which the daemon holds every command
to):

```toml
[teleop]
base_speed = 0.6            # of v_max, and of omega_max
# base_turn_speed = 0.6     # of omega_max, where turning is to differ
```

The wheels' speed is changed no faster than their `qdd_max`, so a higher speed takes
longer to reach and to stop from. `accel_time` in `[base]` (seconds) bounds that time: a
wheel that is asked for, or has, a speed which would take longer gets as much more
acceleration as it needs, and slower driving stays as it is.

Without a controller the page takes the keyboard: hold Shift as the deadman, W A S D to
drive, arrow keys for the arm, Space to disable.

One operator has control at a time and keeps it until they have let go of everything for
a second; the page then stops writing commands, so it does not override a policy or
script, and the daemon holds the arm where it is. Taking over again starts from what the
daemon is holding. Stop, disable, enable and clear-faults buttons work from any page or
controller, whoever is driving. If the operator's connection drops, the daemon's command
timeout stops the robot.

A controller that drops out without disconnecting (a wireless one out of range or out of
battery) keeps reporting its last state until the operating system notices, which can take
seconds. Input that has not changed at all for `controller_timeout_s` (5 s, in `[teleop]`)
while something is held is therefore treated as released; a wired controller or the Xbox
wireless adapter, which report a loss at once, are the better choice. This is a
convenience stop, not a safety function: the robot needs a hardware emergency stop.

A Bluetooth controller is paired with the robot once, with `sudo bluetoothctl` there:
`scan on`, and when the controller (in its pairing mode) shows up with its address,
`scan off`, `pair ADDRESS`, `trust ADDRESS`, `connect ADDRESS`. It then connects by itself
when it is switched on, and `obot ui --joystick` takes it within a second. Two things to
know:

- An Xbox controller keeps connecting and dropping on older kernels (the Jetson Nano's
  4.9) until ERTM is off: `echo 1 | sudo tee /sys/module/bluetooth/parameters/disable_ertm`,
  which lasts until the next boot.
- The same controller numbers its buttons and axes differently over Bluetooth than on a
  cable. The layout is made of what the kernel calls each control, which covers Xbox
  controllers both ways; with any other controller, run `obot teleop --show` and press
  each control before driving with it, the deadman first.
  An Xbox controller's View button (clear faults) is the Back key of a keyboard to such a
  kernel. It is read from the controller's event device, which the `input` group may read
  (the operator page's service is in it).
- Over Bluetooth an Xbox controller also sends its buttons in one of two orders, and
  which changes from one connection to the next: as the kernel names them (LB is button
  6, Menu 11), or one after another (LB is button 4, which the kernel names Y, the
  emergency stop; Menu 7). Seen on one controller: the first when it had just been
  paired, the second whenever it connected by itself. Which it is shows in the buttons
  that are pressed (some numbers are a button only one way; Menu settles it either way),
  is remembered for each controller (`~/.local/state/obot/controllers.json`), and is
  assumed the next time it connects. A controller never seen is believed its names: if
  holding LB stops the robot (emergency stop), press View, then Menu, and it is known
  from then on. The page server's log says which way it took a controller. B disables
  either way.

Whoever can reach the port can drive the robot. On a network you do not control use
`obot ui --token SECRET` and open `http://<robot>:8080/?token=SECRET`.

The page runs in any browser, on Windows, macOS or Linux; only the robot side needs
Linux. With `[model] urdf = "..."` in the configuration it draws the robot in 3D from its
URDF, posed with the measured joint angles.

Cameras are listed in the robot configuration:

```toml
[[camera]]
name = "front"
source = "v4l2:/dev/video0"     # or "gst:<pipeline ending in a JPEG encoder>", or "test"
width = 640
height = 480
fps = 15
```

A depth camera (Intel RealSense D435) is two entries, `realsense:color` and
`realsense:depth`. They read it through `pyrealsense2` where that is installed. Where it
is not (there is none for the Jetson Nano's Ubuntu 18.04) they use the video devices the
kernel makes of the camera, which needs nothing from Intel, only `v4l2-ctl`
(`sudo apt install v4l-utils`). Depth is shown in false colour, near = warm.

### Plots

The **Plots** section draws any of the robot's signals against time: per joint position,
velocity and torque with their commands, temperature, bus voltage and status age, and for
the robot base speed, odometry and the control loop's own timing. Choose up to eight under
*Signals*; signals with the same unit share a panel, and pointing at a plot reads off all
of them at that instant. The samples come from the daemon's state history, one per control
cycle, at the chosen rate (up to the loop's 1 kHz), not from the page's slower status
updates.

### The 3D view: the robot and what it has seen

With a depth camera the page also draws a map of the surroundings around the robot: every
depth picture is turned into points, placed in the room using the wheel odometry (and the
joint angles, for a camera on the arm), and kept in a grid of 3 cm cells. Cells stay after
the camera has turned away, which is the history; a cell the camera later sees *through*
(the thing was picked up) is taken out again. The orange line is the way the robot drove.

For that the configuration has to say where each camera is:

```toml
[[camera]]
name = "d435"
source = "realsense:color"
xyz = [0.116, 0.0325, 0.143]    # m, in the base: x forward, y left, z up from the floor
rpy = [0.0, 0.0, 0.0]           # rad; rpy[1] > 0 looks down (this one is level)

[[camera]]
name = "d435_depth"
source = "realsense:depth"
xyz = [0.116, 0.0175, 0.143]
rpy = [0.0, 0.0, 0.0]
color = "d435"                  # the camera whose picture colours the points
# link = "wrist_camera_link"    # for a camera on the arm: a link of the robot model
# hfov = 79.6                   # horizontal field of view, degrees (default: D435, 4:3)

[world]                         # optional; these are the defaults
voxel = 0.03
range = 3.5
max_voxels = 250000
correct_odometry = false        # experimental: the cameras correct the wheel odometry, see below
```

**Move by marker**, in the page's view of the arm, puts a marker on the hand that can be dragged, as
in RViz: arrows move it, rings turn it, the ball moves it across the view. An orange arm shows how
the arm would stand there (red: out of reach, or the floor or the robot itself is in the way), and
**Move the arm there** goes; with *follow while dragging* the arm goes along. An arm of five joints
reaches a place but not every turn of the hand there: the marker jumps to the nearest it can do when
let go of. The robot has to be enabled. Touching the controller, Stop, or closing the page ends the
move, and it does not begin while a program moves the robot. What else stands around (bins, things
on the floor) is not looked at.

**Move by sliding**, in the list of joints, makes the arm's ranges sliders, the gripper's too, and the
arm follows while one is slid. It stays where it is when the floor or the robot itself is in the way;
the same things end it. The wheels' sliders are speeds, up to what a controller's stick does without
boost, with the other wheel going along, against it, or not at all. Let go of, they go back to 0, and
the robot stops the wheels by itself when it hears no more from the page.

**Level to floor** on the page measures height and tilt of a base camera from the floor in
its picture and shows the `xyz` and `rpy` to put in the configuration. Things to know:

- The fields of view are the D435's nominal ones, not the calibration stored in the
  camera, so sizes can be off by a few percent.
- `obot ui --sim-cameras` (with `obot-rtd --sim`) shows all of this without a camera: the
  server draws depth and colour pictures of a small made-up room (`scene:depth`,
  `scene:color`).

### Who keeps the map: obot-navd

The map is kept by `obot-navd`, a C++ program that the page server starts and hands every
depth picture to, with the pose it was taken from. It builds the 3D map, notes where the
floor has been seen to be free and how far ahead the nearest thing is, and answers the
pages (map updates, the map from above) and the navigation (what stands where). It is our
own code, no library: a hash table of voxels and a grid, on the processor. The amount of
data is small (some 19 000 points per picture) and a graphics processor would spend longer
fetching it than computing with it.

The same is implemented in Python (`obot.world`, `obot.ui.worldview`), which is what runs
when `obot-navd` is not installed, and what it is tested against: the same pictures and
poses go to both, and the maps have to come out the same. Planning a way and following it
are still Python (`obot.ui.navigate`); they are the next to move.

### Driving to a place on the map

**Drive to a click**, then a click on the floor in the 3D view or on the **map from
above** under it: the base drives there by itself. The map from above shows what stands
on the floor (dark), the floor seen to be free (light), the margin around things in which
the middle of the base cannot be (shaded), and the robot's footprint to scale. **Look
around** turns it on the spot until the camera has seen all round (one way as far as the
tail has room, then the other way). **Stop**, or touching a controller, ends it at once.

**Map by itself** sends the robot off to map its surroundings without being told where
to go: it looks around, drives to the nearest edge of what it has seen, looks around
there, and so on, until there is no such edge left that it can reach. It stays within the
distance given next to the button (4 m) of where it started, and stops by itself after a
quarter of an hour at the latest. Set the distance so that an open door, the garage door
or the top of a staircase is outside it: the robot does not know that it should not go
there. Edges that are not worth a visit are left out: the unseen inside a thing or right
behind one.

On the map from above, the wheel (or two fingers) zooms about where the pointer is, a drag
moves the map, and a double click shows all of it again.

How it decides:

- It only drives where it has *seen the floor to be free*, and keeps the middle of the
  wheel axis 0.30 m from everything in the map and 0.32 m from floor it has not seen. The
  base is 0.45 m wide at the wheels, so that is 7 cm either side, less a few for how well
  it follows the plan. **A gap has to be about 0.65 m wide to be driven through.** That is
  more than the base needs going straight; it is what it needs where
  it turns on the spot, with the corners of its wheels 0.26 m from the middle, and a plan
  does not yet keep its turns out of narrow places. The map starts empty, and the camera
  looks forward only, so at first what it knows is a wedge in front of the robot.
- What is low and far is not taken for a thing. A floor is not flat, and the base does not
  stand level on it, to the 5 cm that tell a thing from the floor: seen from a camera 14 cm
  above it, two degrees of either are 9 cm at 2.5 m (measured in a garage: the floor's
  slope as the camera sees it varies by that much with where the base stands and which
  way it looks). So a reading has to be 5 cm above the floor within 0.75 m of the camera
  and 4 cm more for every metre beyond to count as something standing there. What is
  higher than floor and lower than that is not known to be either: the base keeps off it
  as off any floor it has not seen, and finds out from closer. In the 3D map, cells lower
  than 16 cm count as in the way only where the floor plan has seen something from close
  enough. Before this, on a recorded drive through that garage, a quarter of the floor
  seen beyond 2 m counted as things, each with its margin around it.
- The base is not round: behind the wheels a narrow tail carries the caster, and swings
  out 0.375 m when the base turns on the spot. A plan treats the base as a disc of half
  its width, which is right for driving straight through a gap, and prefers places with
  room to turn. Before every move the base's whole outline is checked against the map for
  the next half second of it: a turn that the tail has no room for is not made. In a
  passage too narrow to turn round in, the robot says "no room to turn here" (on a drive
  to a place it does not go backwards, because the camera looks forwards).
- To a place it has not seen a way to, it plans as if the unseen were free, drives the
  part of that way it has seen, and plans again from there with what the camera saw on
  the way. If there is nothing to drive, it looks around once; then it gives up and says
  why under the view.
- It only ever drives forwards, because that is where the camera looks, and turns on the
  spot. Speeds are 0.25 m/s and 0.7 rad/s at most.
- Backwards it goes only when told to (`{"type": "nav", "action": "back", "distance":
  0.1}` on the websocket; "robot back ten centimeters" by voice): straight, at 0.1 m/s,
  half a metre at most. All it knows of what is behind it is what the map has there from
  when it came that way or looked; where the map has something in the way of its outline
  on any of the stretch it does not set out ("no room behind"). What came to stand there
  since, it does not know of. It is how to get it out of a place it cannot turn in.
- Whatever the plan says, it does not drive on when the depth camera sees something less
  than 0.22 m in front of the base, when the middle of the depth picture has no readings
  (a depth camera cannot see what is right in front of it), or when no pictures arrive.

What it does not do: it does not see what is lower than 5 cm, glass, or what is above the
camera's view close by (a table top at 30 cm). Its tail swings through 0.375 m when it
turns on the spot, and nothing looks there: only what the map already has is avoided. Keep a hand near a controller.

### What the map remembers, and for how long

There are two maps, and they forget differently.

- The **3D map** (the points in the 3D view) is the detailed one, and the short memory: a
  point goes when the camera has looked through its place a few times, and when the map is
  full (250 000 cells) what has not been looked at for longest goes.
- The **floor plan** (the map from above, also laid on the floor of the 3D view) is the
  simple one, and the long memory. For every 6 cm square of 30 m by 30 m it keeps whether
  the floor has been seen to be free there, and how sure it is that something stands
  there. That goes up quickly with every picture that shows something there and down
  slowly with every picture that shows floor instead: something seen for a few seconds
  takes about 8 seconds of seeing floor in its place to be forgotten, and what is not
  looked at is not forgotten at all. Where the floor plan remembers something that the 3D
  map no longer has, the map from above shows it lighter. Driving keeps clear of both.

Both are saved every two minutes and when the page server stops (`~/.local/state/obot/`),
together with where on the map the robot is and how its wheels stand, which is written
whenever it changes.

When the robot is started again, its odometry starts at zero, and the map is in the
odometry it was made with. What happens then:

- **The wheels stand as they did**: the robot has not driven anywhere, so it is where it
  was, and the map is taken up from there. This is the case after a deploy, after
  `obot-rtd` or the page server were restarted, and after the robot was switched off and
  on without being moved. The map is then checked against what the camera sees: if the
  pictures show things where the map has none (the robot was carried somewhere else), the
  map is put aside and a new one started.
- **The wheels have turned** (the robot was pushed while off): where it is on the old map
  is not known. A new map is started; the old one is kept once, as `...previous`.

The line under the 3D view says which it was. What is not there yet: finding the robot's
place on an old map from what it sees (after it was moved), and joining maps made on
different days.

### The cameras correct the odometry (experimental, off)

`correct_odometry = true` under `[world]` makes the page server lay each depth picture
over a floor plan of what it has seen before and correct the wheels' pose by the
difference. In simulation, with wheels that misreport by 6 % and 12 %, it holds the pose to
a centimetre. **On the one real robot it was tried on, it did worse than the wheels
alone**, which is why it is off: turning on the spot and driving a few metres on a garage
floor, the wheels came back to within 2 mm and 0.1 degree of where they started, while the
correction wandered off by up to 35 cm in between. What made the map smear on that robot
was a wrong `track_width`, not slip. Before trusting it, record a drive and compare.

Two things from those recordings that matter either way:

- `track_width` and `wheel_radius` under `[base]` decide how good the odometry is. Turn
  the robot on the spot: if walls come apart in the map as it turns, `track_width` is off.
- A depth picture reaches the page server about 50 ms after it was taken (Jetson Nano,
  D435 over V4L2), and not always by the same. Where the kernel says when a picture was
  taken (depth over V4L2), that time is used; the picture is still some 27 ms older than
  that. `latency` on a camera overrides either.

### Closing loops (`close_loops = true`)

`close_loops = true` under `[world]` keeps a keyframe every 15 cm or 10 degrees of the base:
where the wheels had it, and what the depth camera saw of upright surfaces from above. When
the base comes back near a keyframe from long before, the two are laid over each other, and
that says how far the wheels have drifted since. All of it goes into a pose graph
(`obot.posegraph`, nodes every 0.3 m or 15 degrees), whose solution corrects the odometry
(`correction`); a match that disagrees with the rest counts for little. Once the base has
stood still for 10 s with no drive on (building it takes the map away for some seconds), the map is built again from the keyframes where they now are, so walls
seen twice become one. It is `obot.loops`, on a thread of its own, and needs obot-navd. The map is
built beside the one in use, which is used until the new one takes its place.

The keyframes are kept with the map (`map-<robot>.loops/` next to it: graph.npz, and the
pictures of each keyframe in a file of its own), saved with it and every 50 keyframes. When
the map is taken up again, so are they: where they were solved to be, and fixed there. This
run's keyframes are tied to them by where the map has the base at the start, and by every
loop found with them; only this run's are solved for. Where keyframes pile up over runs,
only the newest within 10 cm and 8 degrees is taken up. A map that is not taken up (the robot
was carried away, ...) takes its keyframes with it. Building the map again keeps only what
the keyframes saw: a map from before loops were closed loses what no keyframe saw at the
first build.

On r1 (2026-12-11), 25 minutes of exploring the garage: the wheels alone drifted 0.5 m and
7 degrees; with the loops, the last pictures lay on the map of the first minutes to 4 cm and
1 degree. The old per-picture correction above is something else, and stays off.

### Testing the map on the robot: `obot map-test`

A test to start by hand, on the robot, with the page server running and the robot standing
where it has room to turn and things around it to see (walls, furniture):

```
obot map-test            # asks before it moves the robot; --yes does not
obot map-test --help     # the limits, --no-drive, --turns, --out
```

A map is good if a thing is in the same place in it every time the robot looks. So the
robot makes a map of what is around it four times, each from nothing and by turning once on
the spot, and the maps are laid over each other: how far does one have to be turned and
moved to lie on the other?

| maps | what the robot did between | what it gives |
|---|---|---|
| B on A | three more turns to the left | The base turns more, or less, than the odometry says: `track_width`. The test prints the factor to put it right. |
| C on B | C is made turning right, B turning left | The pictures are older, or newer, than they are taken for: everything is then drawn ahead of where it is, or behind. The camera's `latency`. |
| D on B | a drive to a free place about a metre away, and back | What driving adds: how far the map has moved and turned. |

It also checks that the depth camera delivers and says when its pictures were taken, that
the robot got where it was sent, and how long a map update took. It takes about three
minutes, leaves the robot disabled where it started, and the map it has then is only that
of the last turn. The exit status is 0 (passed), 1 (failed) or 2 (could not be made: no
room to turn, too little to see, a fault). A report and a picture of the four maps over
each other go to `~/.local/state/obot/map-test-<time>/`.

On r1 in a garage, as configured: the base turns 0.01 %, 0.09 % and 0.08 % more than the
odometry says (three runs), the pictures are less than a millisecond off, and after the
drive the map had moved 1 cm and turned 0.2 and 0.7 degrees. With the track width from the
CAD model and the kernel's time taken as it is, which is how it was before this test:
0.87 %, which is 12.6 degrees after four turns, and 23 ms. Both fail. The limits (0.3 %, 15 ms, 12 cm and 3 degrees after the drive)
are from that one robot; the turn of one map against another is good to about 0.15
degrees, which is 0.01 % over four turns and 3 ms.

The same test runs in CI against the simulated robot (`test_navigate.py`), once as it is
and once told that the pictures are 60 ms older than they are, which it has to find.

### While the arm works, the map pauses

With an `[arm]` that has a `home`, the map and the segmentation network pause while the arm is
at work: away from home (any of its joints by more than 0.4 rad, but for the wrist's roll and
the gripper) with the base standing still. The arm is then most of what the depth camera sees,
and what gets past the filter that leaves it out would stay in the map. They go on 2 s after the
arm is back home, and at once when the base moves (2 cm, or 2 degrees) or a drive is on: what
stops the base in front of something comes from the same pictures, and the arm is then left out
of them by its shapes, as before. Nothing has to say that it begins to manipulate: it shows in
the joints, whoever moves them. The page's line under the 3D view, `obot mcp`'s status and
`/api/labels` say when it is paused. The cameras' pictures themselves go on. `pause_for_arm =
false` in `[world]` turns it off.

On r1 (Jetson Nano) with the Lego sorter running, before this: the map's thread took 40 % of a
processor while the arm moved (most of it leaving the arm out) and obot-navd 6 %; the network
had the GPU busy 11 % of the time.

### What things are: a network on the GPU

```
deploy/deploy.sh --gpu ...     # once per robot: TensorRT, obot-segd, the network (see below)
```

With `[segmentation]` in the configuration and a Jetson's GPU, a segmentation network looks
at the colour camera's picture a few times a second and says what is in it. The page lays
that over the camera's picture, one translucent square for each part the network speaks of,
and names the most common classes under it. The depth picture of the same moment says where
each part of the colour picture is in the room, so every square of the map from above
collects votes for the classes of what stands in it; once a square has a few, it is drawn
in the colour of the class with the most. `/api/labels` has both. **Nothing drives by it
yet**: it is what is known about a square.

| | |
|---|---|
| the network | FCN-ResNet18 trained on SUN RGB-D, from the jetson-inference project (MIT): 21 classes of things in rooms (floor, wall, chair, table, clothes, person, ...) |
| what it looks at, what it says | a 512 x 400 picture; one class for each 32 x 32 pixels of it, 16 x 13 in all |
| on a Jetson Nano | 39 ms a picture on the GPU. At 3 pictures a second: the GPU is busy a tenth of the time (its load read 200 times over 10 s; tegrastats' single readings say anything from 0 to 45 %), obot-segd uses 1.5 % of a processor and the page server 3 % more. Memory: 285 MB on the GPU, which is the same 4 GB, and 870 MB resident when it has just loaded, 215 MB once the unused part has been swapped out |
| making it ready | 3.5 minutes, once per robot (TensorRT builds the network for that GPU); 10 s to load after that |

How good it is: on four pictures from r1's cameras in a garage, it finds the floor, and gets
the rest wrong in the way a network trained on bedrooms and offices would: a truck is
"wall" and "chair", a concrete footing "table" and "bed". 16 x 13 parts is also coarse: a
part is 15 cm across at 2 m. It tells a chair from a wall in a room; it does not find a sock.
So what is here is the way from a picture to the map, measured and tested, and a network
that is a placeholder for one trained on what this robot sees.

The parts:

- `obot-segd` (`rt/gpu/`) runs the network with TensorRT and is asked like obot-navd is.
  It is built on the robot, not with the rest: it needs NVIDIA's libraries as they are
  installed there (on L4T R32: TensorRT 7.1, CUDA 10.2, a C++14 compiler), and NVIDIA's
  Python bindings there are for the OS's Python 3.6, not ours.
- `deploy.sh --gpu` installs those libraries (3.8 GB from NVIDIA's repository for the
  robot's release), and every deployment after that builds obot-segd if its source
  changed. `--gpu` also fetches the network (checked against its sum) to
  `/var/lib/obot/models` and makes it ready.
- A robot without any of it goes without: the page server says so once in its log.
- In tests, `tests/fake/obot-segd` stands in for it: no GPU there.

### Pictures to train on: `obot collect`

```
obot collect start garage    # on the robot, with the page server running; then drive it about
obot collect status
obot collect stop
```

While it is on, the page server writes the newest picture of every camera to a folder each
time the base has moved 15 cm or turned 10 degrees since it last did (and every 20 s while
it stands; not while it turns faster than 1 rad/s, when pictures are blurred): colour as
JPEG, depth as 16 bit PNG in millimetres. `frames.jsonl` there has a line for each such
moment with where the base was, on the map and by the wheels alone, and for each picture
the pose of its camera when it was taken; `run.json` says what the cameras are. What the
segmentation network said at that moment is kept too, if one runs. A run is
`~/.local/state/obot/datasets/<time>-garage`; a quarter of an hour of driving is about
1 GB. It never writes with less than 2 GB left on the disk, and ends the run there.

What is done with the pictures, on a computer with a GPU of its own, is in `ml/README.md`:
a large network labels them, and the small one the robot runs is trained on that.

### Talking to it: `obot voice`

```
deploy/deploy.sh --voice ...   # once per robot: the synthesiser, the recogniser's model, the service
```

With a microphone and a loudspeaker on the robot (a USB speakerphone does both, and takes
its own voice out of what its microphone hears), the robot does what it is told and says
what happens to it:

| Say | It does |
|---|---|
| "stop" | stops and disables. No name needed, and done while the word is still being said |
| "emergency stop" | emergency stop. No name needed |
| "robot enable", "robot disable" | |
| "robot reset" | clears faults and an emergency stop |
| "robot forward", "robot forward two meters", "robot forward thirty centimeters" | drives ahead: half a metre if no distance is said, 10 cm to 3 m. Also in millimeters, feet, inches and yards |
| "robot back", "robot move back ten centimeters", "robot reverse a foot" | straight backwards, slowly: 20 cm if no distance is said, 2 cm to half a metre. By the map only: the camera looks the other way |
| "robot turn left", "robot turn right forty five degrees", "robot turn around", "robot look around" | turns on the spot: a quarter turn if no angle is said, 5 degrees at least |
| "robot explore" | maps by itself (`[voice] explore_radius` metres around) |
| "robot clear map" | forgets the map and begins a new one (the page's "clear") |
| "robot go home" | drives to where the map began |
| "robot cancel" | gives up the drive, stays enabled |
| "robot status", "robot battery" or "robot voltage", "robot what do you see" | answers (the last from the segmentation network) |
| "robot quiet", "robot speak" | stops and starts saying what happens; answers, and what is urgent, are always said |

Everything but stopping begins with the robot's name (`[voice] name`: "robot" unless it
is given another; letters and digits are said as such, so "r1" is "r one status"), so that
talk in the room is not taken for commands. A robot with a name of its own answers to
"robot" as well (`[voice] also_called`, `[]` for its own name only), so that one need not
know which it is; with two robots in earshot, "robot" speaks to both. Spoken to and not
understood, it says "sorry?".

The name counts at the start of a sentence only ("robot status", "hey robot, status"): not in
"stay away from the robot", and not in "R1 is going to turn left", which is about it.
The name alone it answers with "yes?", and what is said in the next seven seconds needs no
name. Numbers can have a point ("forward point five meters", "one point two five"). A
number that is none ("one seven meters": misheard) it asks about, and an amount it
does not do (ten metres, one degree) it says, and does not move: it does not make three
metres of ten.

A short name is hard on the recogniser. "r one" came out as "one", "are", or "around"
about as often as whole, on the robot it was tried on. So a part of the name counts as the
name at the start of a sentence that is a command, and so do the words in `[voice]
heard_as` (there: `["around"]`).

"Enabled" means what it means on the page: the robot will do what it is told. The wheels'
motors get current when something drives them (a spoken move, a held deadman), not
before: an enabled robot nobody drives stands with its motors off, and can be pushed.

What it says by itself: "enabled", "disabled", "emergency stop", "fault: ..." with what
the fault is, "faults cleared"; how a drive ends ("arrived", "I can't: no room to turn
here", "mapped all it can reach") and "something in the way" while it waits; "battery
low: 33 volts" below `[voice] battery_low` (for more than 5 s, again every two minutes);
a camera that stops working; and when the control program or the page server goes away.

It is one more operator of the page server, like a browser: `obot voice` reads the states
the page server sends and asks for what the page's buttons ask for. A spoken "forward one
meter" is the page's drive to a point on the map, with its plan, its margins and its
stopping for what is in the way, and a move asked for while the robot is stopped is
refused with the reason. Nothing in it writes to the motors.

The parts: `arecord` for the microphone, two recognisers (both offline), and a synthesiser.

- [Vosk](https://alphacephei.com/vosk/) (a 40 MB model for English, told only the words
  the commands are made of) listens all the time and costs little. It is what stops the
  robot, while the word is still being said, and what says when a sentence is over. But it
  is often wrong: of 50 commands kept from one robot's microphone (`--keep-sound`, below)
  it had 26 right. "Ten" came out as "turn", "r one" as "around", "what", or not at all.
- [Whisper](https://github.com/openai/whisper), the smallest English model, run by
  CTranslate2 (`obot/voice/whisper.py`), is then given the sentence's sound, and what it
  makes of it goes: with it, 42 of those 50 were right. It takes one to two seconds for a
  sentence on a Jetson Nano, which is the pause before the robot answers. It is told to
  expect commands in the robot's name (without that, "R1 status" is "our one status"),
  and therefore makes commands of other talk and of noise: of a compressor it made "R1
  turn left" while Vosk made "half", and a robot enabled itself and tried to turn. So
  what puts power on the motors, cannot be taken back, or would go unnoticed (a move,
  enable, reset, clearing the map, quiet) is only done if Vosk heard the command's words
  too (two of them, or the one there is; or one, and something of the name, or Whisper is
  sure), or the same kind of command; "stop" is taken from Whisper alone only where
  there is something to stop. And Vosk alone does none of those unless it heard the whole
  name before the command, and never after "robot" or another name of one word: knowing only
  the commands' words, it makes that of much that is said ("grab it"). For the same reason
  "yes?" is said to "robot" only if Whisper heard just that too, and "sorry?" only where
  Vosk heard the whole of a name like "r one". On what r1 heard on 2026-12-16 with people
  talking around it, that took the answers nobody had asked for from 58 to 10. Without Whisper (`[voice] whisper`: no such folder, or CTranslate2
  not installed) Vosk decides alone.

Larger and other recognisers were tried on the same sentences and were no better or too
slow: Vosk's larger model 23 of 49, Moonshine base 17, Whisper tiny without being told
what to expect 6, Whisper base told 43 at twice the time.

To speak:

[Piper](https://github.com/OHF-Voice/piper1-gpl) (a neural network on the processor, GPL;
the voice is `[voice] piper`, en_US-lessac-medium as installed) through `aplay`. On a
Jetson Nano Piper needs two thirds of the time a sentence takes to say, so what it has
made it keeps (`~/.cache/obot/voice`), and what the robot says of itself, a short list, is
made when the service starts: those come at once. `espeak-ng` says what Piper cannot yet
(while its voice is read in, 7 s) or at all (not installed, a failure), and sounds like a
machine. Listening takes an eighth of one core; the service holds 375 MB.

- Other voices: any of [Piper's](https://huggingface.co/rhasspy/piper-voices) (`python -m
  piper_tts.download_voices NAME` fetches one; point `[voice] piper` at its `.onnx`).
- It listens while it speaks, so "stop" is heard over its own voice: a speakerphone takes
  the loudspeaker's sound out of the microphone's. What comes through all the same is not
  taken for a command (a sentence made only of words it has just said is its own). With a
  plain microphone next to a loudspeaker, set `[voice] mute_while_speaking = true`.
- `obot voice --say "hello"` says that and ends: is the loudspeaker heard? Its loudness
  is the sound card's (`amixer -c USB sset PCM 70%`, or the buttons on a speakerphone).
- `obot voice --hear FILE.wav` takes a recording for the microphone, does what it says,
  and ends: the whole way without anybody speaking. (Stop the service first: two of them
  talk over each other.)
- `journalctl -u obot-voice -f` shows what it heard, what it made of that, and what it said.
- `obot voice --keep-sound FOLDER` (for the service: `OBOT_VOICE_ARGS` in
  `/etc/default/obot-voice`) keeps what the microphone hears there, 2 MB a minute and
  300 MB at most, with what was heard and said and how fast the base moved at each
  moment: to find out afterwards why something was not understood.
- Vosk's library needs a newer C++ runtime than Ubuntu 18.04 has (a Jetson Nano's L4T
  R32). `deploy.sh --voice` fetches one (conda-forge's libstdc++ for aarch64, checked
  against its sum) to `/var/lib/obot/voice/lib`, and `obot voice` starts itself with that
  one ahead of the system's. Nothing else on the robot uses it.
- arecord, aplay and espeak-ng each start a PulseAudio server on a robot nobody is logged
  in to, and that server then holds the sound card they were about to open ("device or
  resource busy"). `obot voice` runs them pointed at no server.

Over the motors it hears less, and how much less was measured on one robot (a speakerphone
on its top, two and a half hours of `--keep-sound` with a person talking to it):

| | sound at the microphone | commands right | "stop" heard |
|---|---|---|---|
| motors off | 25 (of 32768, rms) | 34 of 47 | |
| enabled and standing: a hum, tones at 200 to 600 Hz | 600 to 900 | 23 of 26 | all 5 |
| driving itself, wheels at 1 to 4 rad/s | 1000 to 2300 | 50 of 80 (46 with the stop spotter on) | 27 of 42 |
| driven by hand, fast (8 rad/s) | 8000 to 10000 | 4 of 80 | 3 of 42 |

(The last two rows are that person's own sentences and "stop"s, said while the robot
stood, with its kept driving sound added at the loudness it had. A person speaking at
arm's length is 1000 to 5000.)

- Taking the noise out before the recognisers does not help. A filter that follows what
  is steady in each frequency and takes it away, a small network made for it (GTCRN) and
  plain high-pass filters were each put in front. The first and the last made nothing
  right more often, and the first made the stop spotter hear "stop" in the noise of fast
  driving. The network had commands over slow driving right 49 times of 82 against 38,
  for 43 % of one core of a Jetson Nano; the next point does more for nothing, and with
  it the network adds nothing (54 with, 55 without). Both recognisers were trained on
  noisy speech. What the first filter is good for: Vosk makes a quarter as many
  "sentences" of noise behind it (15 against 57 in those hours), each of which costs
  Whisper a second.
- What helped was what Whisper is given. Over noise Vosk ends a sentence in the middle or
  begins it late, and Whisper got that piece: 38 of 82 over the sound of slow driving.
  Given the sentence exactly it has 62. It now gets the last six seconds, less what has
  already been answered: 53 (50 of 80 since, with the rules above for what Whisper
  is believed). On the kept hours themselves: 60 of 76, from 56. (With
  "back", "clear map" and numbers with a point, said in those hours and not known then,
  and Whisper told to expect them: 66 of 78.)
- "Stop" over the robot's own driving: a second Vosk that knows no other word hears it 27
  times of 42 where the first hears 20. It hears "stop" in "status" as well, and now and
  then in the noise of fast driving (where neither hears a real one): so it only listens
  while the robot drives by itself, not while it speaks, and the word has to stand for
  0.4 s. Said to a robot on a drive of its own, "status" may therefore stop it.
- Over fast driving by hand, speech is a sixth as loud as the noise and nothing here
  hears it: the deadman is what stops the robot then. What would help is at the source
  (the motors' hum, and what the speakerphone picks up through the robot's frame).

### An AI assistant as the operator: `obot mcp`

`obot mcp` is the robot as tools for an AI assistant, by the Model Context Protocol, on its
standard input and output. The assistant's program starts it over ssh, so there is no port
and no service, and ssh is the lock:

```sh
claude mcp add r1 -- ssh r1 /home/lee/obot-venv/bin/obot mcp    # Claude Code, on the PC; then /mcp shows it
obot mcp --tools                                                # on the robot: the tools, to read
```

| tool | |
|---|---|
| `status` | mode, faults, every joint, the base, who is driving, the cameras, the drive in progress, where the base is on the map |
| `enable`, `disable`, `stop`, `clear_faults` | as `obot enable` and the page's buttons; `stop` is the emergency stop |
| `picture` | what a camera sees now |
| `map` | the map from above as a picture, with the base and a drive's goal and path, and its extent in metres |
| `forward`, `back`, `turn`, `go_to`, `explore`, `cancel` | the page's drives on the map, with the limits the voice has (forward 0.1 to 3 m, back 2 to 50 cm, a turn 5 degrees at least) |
| `move_joints` | arm joints to positions, at a speed (0.3 rad/s unless said) |
| `say` | says a sentence through the robot's loudspeaker (the voice has to be running) |
| `logs`, `system` | a service's last lines; uptime, load, memory, disk, temperature, services |

It asks for what an operator can ask for, by the same ways. The state and the four requests go
to obot-rtd's shared memory and work without the page server. Pictures, the map and driving
go through the page server, like a browser or the voice: a move is the page's drive to a
point on the map, with its plan and its stopping for what is in the way, and nothing in
`obot mcp` sets a wheel's speed. `move_joints` sends positions to obot-rtd a little at a
time, as the page's controller mapping does, and obot-rtd holds the arm when they stop
coming.

What it does differently from the voice, on purpose:

- **A move does not enable the robot.** Said to the voice, "forward one meter" enables and
  drives. Here `enable` is a tool of its own, and every move is refused until it has been
  called: the assistant's program asks the person before a tool is used, tool by tool, so
  the person can let it look (`status`, `picture`, `map` are marked as reading only) and
  still be asked before power goes on the motors.
- **A move answers when it is over**, with how it ended and where the base is; `wait_s`
  (60 s unless said, 120 at most) is how long it waits. A drive that takes longer goes on,
  and `status` and `cancel` are there for it. A failed drive is an error with the page's
  reason ("no room to turn here").
- **A drive does not outlive the assistant.** A call the program gives up cancels its drive,
  and when the connection ends a drive begun through it is cancelled.
- Somebody at the controls (a controller, a page) comes first: a move is refused while an
  operator drives, and `move_joints` while anything else sends commands.

**Asked by voice.** Where the robot has a voice (`obot voice`), a sentence that begins with its
name and "ask Claude" is for the assistant: "r1, ask Claude to count the boxes in this room". The
robot says "asking Claude", the assistant gets the sentence, uses the robot as it sees fit, and
answers with the tool `say`, which the robot speaks.

    microphone -> obot voice: both recognisers hear "<name> ask"; the sentence once more as plain speech
               -> page server -> obot mcp -> the assistant's program (a channel event)
    loudspeaker <- obot voice <- page server <- obot mcp (the tool say) <- the assistant

- It needs an assistant's program that lets a server tell it things unasked. In Claude Code that is
  a *channel*, a research preview: the session is started with
  `claude --dangerously-load-development-channels server:r1` (the server as named in `claude mcp
  add`), and only that session gets what is asked; it has to be open. With no assistant's program
  connected at all the robot says "Claude is not listening".
- Nobody is at the keyboard to approve a tool while the person is with the robot: what the
  assistant may do when asked by voice is what that session is allowed without asking (its
  permission rules for the server's tools). `enable` is still a tool of its own.
- "ask" is taken as carefully as a move: both recognisers have to hear it, or the first one the
  whole name and "ask claude" in a row (the second, which expects commands, tends to write "as
  Claude"). What the robot says itself is not taken for a request. A sentence with "stop" in it
  stops the robot, whatever else it says: that rule comes first.
- The first recogniser gives a long sentence in pieces. The request is taken when the speaker
  has finished (nothing heard for 1.2 s), as the whole sound from the name on (16 s at most),
  and the pieces that follow are not looked at again.
- The words are those of the small recogniser on the robot (Whisper tiny, heard once more
  without its list of commands), so they may be a little wrong; the assistant is told so. What
  the word-list recogniser made of the first piece comes along as `heard`.

Each call runs in a thread of its own, so `stop` is not kept waiting by a drive. A rig that
is not a robot of this kind makes its own server of the same parts (`obot.mcp.Rig`, to which
`ml/pong/mcp.py` adds the game's state and takes the driving away).

### A small display on the computer: `obot oled`

A robot whose computer has a small OLED on its header (an SSD1306 on I2C, 128 x 32 or 128 x 64,
as sold for the Jetson Nano and the Raspberry Pi) shows there what it is doing, drawn like the
status screen of the power board and its remote (obot-controller, `obot3/power/common/screen.cppm`):
the same 5 x 7 letters, the state large, and white on black when it is not good.

    RUN        40.1V          obot-rtd's mode, and the lowest voltage the motor boards measure
    MOTORS 2   38C            or what is wrong: RIGHT W: COMM TIMEOUT
    R2 192.168.0.90           the computer's name and address

The state is obot-rtd's: `START` while it starts, `IDLE`, `RUN`, `FAULT`, and `STOP` for the
emergency stop. With obot-rtd not running it shows `FAULT` and the last thing the daemon's log
says (`NO BOARD NAMED WL`). A point in the bottom right corner blinks while the program is
alive; the display goes dark when it ends, so an old picture is never taken for the state.

```sh
deploy/deploy.sh --oled ... user@robot config/obot1_base.toml    # installs and starts the service obot-oled
obot oled --png now.png                                          # on the robot: the picture, as a file
```

```toml
[oled]              # only what differs from this needs saying
bus = 1             # /dev/i2c-1: pins 3 and 5 of a Jetson Nano's header
address = 0x3c
height = 32         # or 64
flip = false        # true: the display is mounted the other way up
contrast = 0x60     # 0 to 255
```

It writes to `/dev/i2c-N` itself and needs no package; the service runs as the login user with
the group `i2c`. What it shows is what the computer knows without a power board: when that
board is on the robot, its state (battery current, motor bus, remote) belongs here too.

### What runs on the robot: `obot services`

```sh
obot services                  # what runs, for how long, and the robot's mode
obot services restart ui       # rtd (the control program), ui, voice, oled, or all
obot services stop voice
obot services logs rtd -f      # what it writes, as it writes it (-n 100: more of what it wrote)
```

`obot sv` is the same. `rtd` is not stopped or restarted while the robot is enabled (an arm
would fall and the wheels turn freely): `obot disable` first, or `--force`.

### What it costs in processor time: `obot cpu-test`

```
obot cpu-test                       # on the robot, page server running; moves nothing
deploy/deploy.sh --cpu-test ...     # the same after a deployment's checks; over a limit fails it
```

It measures how much of one processor the page server, obot-navd, the programs that read
the cameras, and obot-rtd use: for 15 s with nobody on the page, and for 15 s with a page
open as a browser has it (state and four plots over the websocket, every camera's stream,
the 3D map's changes, the map from above), without the browser. Exit status 0, 1 (over a
limit) or 2 (could not be made). `--help` has the limits; the defaults are for a Jetson
Nano with r1's three cameras and are loose, a robot of its own can be held to less
(`--idle-pct 25 --page-pct 70`).

A computer with no cameras can stand in for a robot: `obot ui --replay-cameras room` feeds
the configured cameras (their names, sizes and mounts) with pictures of a made-up room as
they would see it turning on the spot, and `--replay-cameras FILE.npz` with depth pictures
recorded on a robot (`frames`: N x height x width, uint16, millimetres). With obot-rtd on
simulated actuators (`deploy.sh --sim`) and `OBOT_UI_ARGS=--replay-cameras room` in
`/etc/default/obot-ui`, that is a test rig for this: a Jetson Nano set up so gives

| | page server | obot-navd | obot-rtd |
|---|---|---|---|
| nobody on the page | 5 % | 10 % | 2 % |
| a page open, three camera streams | 24 % | 9 % | 2 % |

(With the segmentation network running as well: 8 % and 28 % for the page server, 1.5 % for
obot-segd.)

Where the page server's time goes with a page open: making JPEGs of the camera pictures
(OpenCV, not Python), writing them and the websocket to the network, and the 50 Hz loop
that passes the operator's controller on (6 %). Two things keep it there:

- Pictures are only made into JPEGs while somebody asks for them. Before that was so, the
  first row read 50 %: three cameras' pictures encoded 15 times a second for nobody.
- A depth camera's picture goes to the page grey (nearest brightest) and at most 320
  pixels wide, and the page paints it. Colouring a 640 x 480 picture on the robot cost
  5.5 ms and its JPEG 5.1 ms; grey and half the size it is 1.5 ms in all. Before, the
  second row read 45 %. `/camera/<name>.jpg` and `.mjpg` of a depth camera are therefore
  grey; `depth_colours` in `/api/info` are the colours.

The hardware JPEG encoder of a Jetson (`nvjpegenc`) takes 0.6 ms of processor for a
640 x 480 picture where OpenCV takes 5; fed from Python through a pipe that advantage is
mostly gone (measured: 3 to 5 ms in all). It pays where the camera feeds it without the
picture passing through Python, as the `gst:` source of the CSI camera does.

### The test rig in CI

The `rig` job of the CI workflow runs on such a computer (tv, a Jetson Nano): it takes the
aarch64 programs that the same run built, starts obot-rtd on simulated actuators and the
page server with replayed cameras as the runner's own user, next to whatever is deployed
there, and runs `obot cpu-test` on them with limits (`deploy/rig/cpu-test.sh`; it can be
run by hand the same way). It takes two minutes.

A runner of our own executes what a workflow tells it to, on our network, and this
repository is public. What stands between that and the rig, set up by
`deploy/rig/setup-runner.sh` (run on the rig as root, with a registration token on its
input) and by two settings of the repository:

| | |
|---|---|
| who can start a job there | The runner checks every job before its first step, on the rig and not in the repository: only pushes and manual or scheduled runs of `unhuman-io/obot`'s own workflows. A pull request's job is refused there whatever anybody approved. Its only label is `obot-rig`: `runs-on: self-hosted` does not match it. |
| in the repository's settings | Workflows of all outside contributors wait for approval. The default token is read-only. |
| what a job can reach | The runner's user (`ghrunner`) has no sudo and no login. A firewall rule for that user rejects everything on the local network (other robots and their operator pages, your computers); the internet and the rig itself remain. The service cannot see `/home`, cannot write outside its own directory, and cannot gain privileges. It is in the group `video`, for the GPU. |
| what is left | Whoever can push to the repository can run code on the rig as `ghrunner`. A job can use the rig's processor, GPU, disk space and internet connection, and reach what the rig itself serves on localhost (its simulated robot's page). |

The runner's OS (Ubuntu 18.04) is too old for the Node that `actions/checkout` and other
JavaScript actions need; the job's steps are shell only.

## Bringing up a real robot

1. Fill in everything marked `VERIFY` in the robot's configuration: ids, zero offsets,
   torque constants. Joint signs are not set there: every joint has direction 1, and which
   way is positive is settled in the motor controller's firmware (phase order and encoder
   direction).
2. `obot-rtd --check --config FILE`.
3. Start with the arm unpowered or supported and low gains. `obot status` must show every
   joint reporting and plausible angles before `obot enable`.
4. Measure the control loop on the target under load:
   `obot-rt-latency --cpu <isolated cpu> --duration 600` while running `stress-ng`.
   The `obot-rtd` log prints the same statistics on exit.

Not done yet: a homing procedure that sets `zero_offset` (the arm has hard stops that
could serve), a gripper joint, gravity compensation.
