# Pong

A motor on CAN moves the left paddle of a pong game on a display; a webcam looks at the
display; a network decides from the pictures where the paddle goes. On an AGX Orin with the
image of `os/`, a Kvaser U100 and a Logitech C922.

    webcam -> play.py: court.py finds the court, the network says a height
           -> shared memory -> obot-rtd (config/pong.toml), 500 Hz -> CAN -> node 3 -> display

**Use:** open http://RIG:8081/ and press Enable; Disable or Stop ends it. The service `pong`
(`ml/pong/pong.sh serve`) starts with the rig and never enables the joint itself. Without the
page: stop the service, then `pong.sh [net|track] [SECONDS] [RECORDING]`.
`ml/pong/deploy.sh [HOST] [KVASER_USB.KO]` installs it all from the PC that built the image;
`install.sh --remove` in `~/pong` on the rig undoes it.

**Another rig** differs in `~/pong/rig.env`, which `deploy.sh` writes from its environment:
`CAN=m2can0` for the motor on the M.2 CAN FD card (its bit timing is set to suit),
`EXPOSURE=39`, `CAMERA=1920x1080` and `FOCUS=16` for the webcam. The second Orin runs that way with a
LifeCam Studio, which gives 30 pictures a second at either size and has no gain control: at
the C922's exposure it shows the display washed out. The player takes the first USB webcam.
Its display is shinier and shows reflections, and a cat likes to sit in front of it: the networks
have been trained with pictures from there as well (`~/obot-data/pong/rig2`, `rig2play`).

## Things to know

- **Page:** `page.py`, fed by the player through `/dev/shm/pong`. The page keeps two
  requests under way, each answered with the next new picture. If it shows far fewer than the 30 a second the
  rig sends, look at the browser: a Chrome whose main process was busy with other tabs showed 3 to 8, whether the
  pictures were pushed over a websocket or asked for, while a fresh Chrome beside it showed 30. Points are read off the
  display (`score.py`), and counted only while playing; after a digit was out of view, not for what it missed.
- **For an AI assistant:** `claude mcp add pong -- ssh root@RIG pong/mcp.sh` gives it the rig as tools
  (`mcp.py`, of the parts of `obot mcp`, docs/host.md): the motor's state, Enable, Disable and Stop, the
  player's picture, the score, the logs. Nothing listens for it: it runs while the assistant's ssh does.
- **Lost points on video:** while playing, `clips.py` keeps the last 8 s of pictures; when the
  machine's score goes up it writes `~/pong/lost/DATE-TIME.webm` (6 s before the score changed,
  1.5 s after; the camera's picture above the straightened court, our target in green, the
  paddle in yellow), 15 pictures a second, in a thread of lowest priority: with a noisy picture about 10 s of one
  CPU and several MB each. The
  newest 300 are kept. http://RIG:8081/lost shows them.
- **Long rallies:** the network ends most points after two returns. So every 5th point `rally.py` (`EVERY`,
  `RETURNS`) first gives the ball back 20 times towards the middle of the machine's end, flat enough for the
  machine's paddle to follow, and then the network plays on to win; about 50 s in all, as the ball gains 19 px/s with
  each hit, up to about 600. Points are counted by the ball, which waits in the middle before each, not by the score:
  a cat can hide that for minutes. The page shows how far it is. In the simulator, with the ball's top speed added,
  9 in 10 rallies reach 20 (136 of 150, and four of those points were lost); most others end early because a ball that
  arrives right at a wall cannot be sent back flat.
- **Frame rate:** the player answers to every picture and looks back in steps of 1/30 s, so it can take
  60 a second. It asks for 60 (1280 x 720), and the C922 agrees, but sends 30 whatever its exposure, gain
  and other settings; the same on two computers. A camera that does send 60 has not been tried.
- **Camera position:** `court.py` finds the court, with a small network (`corners.onnx`,
  `training/corners.py`) and the court's lines. On recorded pictures turned and tilted at random by
  computer: found in about 84 % (87-91 % up to 30 degrees, 72 % from 90 to 180), more than 8 px off
  in 2 %. The place is kept in `court.npy` for the next start. Something may stand in front of one end
  of the court (a cat does): the shape it had is then only moved and bent as far as the lines and letters still
  in view ask for, and a push of up to some 70 pixels is followed. From nothing, with no place known,
  the whole court should be in view: with the cat there it is found in some pictures only, and a hidden corner
  may be 50 pixels off.
- **Focus:** a webcam's lens drifts (the LifeCam's sharpest step went from 16 to 20 in an hour), and automatic
  focus goes for whatever is nearest. The player tries a step either way every few seconds, also while it
  plays, and keeps the one that shows the title sharpest. `PONG_FOCUS` is where it starts; 0 leaves the lens alone.
- **Kvaser U100:** Linux 6.8's own `kvaser_usb`, which the image did not have (the recipe
  `kvaser-usb` adds it now). `install.sh` names it `kvaser0`: as `can2` the robot's own daemon would take it for the base.
- **8 Mbit/s** reaches the board only with the data sample point at 0.6 or earlier (0.7: nothing), with this adapter and with a PCAN-USB FD.
  `start.sh` sets 0.5. `motor_util -f kvaser0` works.
- **Firmware** (`obot3_tmotor_driver`): no STATE controller, so `position_controller = "drive"`;
  its velocity is raw encoder steps, so `velocity_filter_hz`. It has no command timeout: if the
  daemon is killed (not stopped), the motor keeps its last position target. After each power-up
  it needs a phase lock, which `start.sh` does: the motor may twitch then.
- **Limits:** 1.5 rad/s, 8 rad/s^2, 1.5 A, because the motor is not mounted.

## The network

The machine's paddle follows the ball's height at no more than about 180 px/s (the court is
640 x 360), and the ball can climb at 300. So it is beaten by taking the ball away from the
paddle's middle. Outgoing vertical speed is about 1.07 x incoming + 7.4 x offset, up to 300.

`training/` (paths are those of the PC it was made on; recordings in `~/obot-data/pong`):
`sim.py` is the game as fitted to recordings, with a planner that chooses the offset;
`render.py` draws it as the webcam sees it. `eye.py` trains a small convolutional network to
say where ball and paddles are, on rendered pictures only. `head.py` trains the player, on
the eye's last 12 answers and the joint's position, to do as the planner does in games it
plays itself. `export.py` joins the two into one ONNX file; `xeye.py` writes a new eye alone into `net/`.

| on the real display | points | time |
|---|---|---|
| `track`, hand-written: the paddle's middle to where the ball will be | 15 : 3 | 375 s |
| network, on the CPU | 11 : 0 | 120 s |
| network, its eye on the GPU | 11 : 0 | 120 s |
| the same on the Orin | 13 : 0 | 125 s |
| the same, looking back by time | 14 : 0 | 122 s |
| second Orin, LifeCam, a cat in front of the lower right corner | 7 : 1 | 61 s |

In a second minute there the cat covered the right half, the machine's digit with it, so the score was not counted to
its end: the display showed 6 for the player, and the ball was seen to pass it once.
The one point lost in the first was under way when the motor was enabled. The same rig lost nearly every point before
two things were changed: the eye took the cat's nose for the ball (it saw 17 pixels round a place, now 49, and is
trained with pieces of the room in front of the court), and what it said of the machine's paddle behind the cat was
noise, which spoiled the aim. When that paddle is not in view the player now works out where it is, from the ball and
the machine's rule (`Net.follow`). The cat's ear was still taken for that paddle now and then, and a ball that
came out from behind the cat left the player 0.4 s of noise to aim by: so the eye is believed only near where the rule
has the paddle, or after ten pictures on end, and the ball's way is put in afterwards (`Net.mend`). Played again
from the videos of points lost before that, with a paddle that follows the new aim, it would have missed none of 51
balls, instead of 30.

In a dark room the eye took the M of MACHINE, then the brightest thing there, for the ball now and then (0.98 to 0.02 in
one picture), and a match was lost 4 : 9. So of all places that look like the ball the player takes the one where the
ball goes on from where it was, and none that stays in one place, except the middle before a point (`Net.find`). In the
videos of two of the points lost that way the ball was more than 60 px off its way in 6 % of the pictures before, and
in 1 to 3 % now.

With the cat in front of the machine's side the eye also saw that paddle in its fur, in one place for seconds on end,
and the network then aimed up to 50 px beside the ball. Now such a paddle is believed only if it moved, and
the network's aim is held within 23 px of where the ball arrives (`REACH`; the paddle reaches 30). With a false paddle
put into recorded games 4 of 96 balls would be missed, instead of 70, and in the simulator it wins as fast as before.

The network's score is read off the display's digits. The first three were on a Jetson Nano, where this began.

## On the GPU

`net/` is the network in two parts (`training/gpu.py`): `eye.bin` runs in `pong-eye` (`gpu/`, TensorRT 10),
`player.npz` in numpy. If the GPU cannot be used the player says so and runs `eye.onnx` on the CPU. On the
Orin: 8 ms a picture with decoding and all, under half a core for everything, the page included.
