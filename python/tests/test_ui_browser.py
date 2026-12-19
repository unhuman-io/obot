"""The operator page in a real browser. Needs `pip install playwright` and
`playwright install chromium`; skipped otherwise."""

import os

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("cv2")
playwright_api = pytest.importorskip("playwright.async_api")

from aiohttp.test_utils import TestServer  # noqa: E402
from test_ui import make_server  # noqa: E402

from obot import RobotMode  # noqa: E402
from obot.config import CameraConfig  # noqa: E402


async def test_page_shows_the_robot_and_drives_it(robot, daemon):
    ui = make_server(daemon)
    ui.config.cameras += [
        CameraConfig(name=f"{where} {mode}", source=f"sim:{link}:{mode}")
        for where, link in (("base", "base_camera_link"), ("gripper", "wrist_camera_link"))
        for mode in ("color", "depth")
    ]
    from test_world import scene_config

    ui.config.cameras += scene_config().cameras       # real depth and colour pictures of a made-up room
    server = TestServer(ui.app())
    await server.start_server()
    errors = []
    async with playwright_api.async_playwright() as p:
        try:
            browser = await p.chromium.launch()
        except Exception as e:
            await server.close()
            pytest.skip(f"chromium cannot start: {str(e).splitlines()[0]}")
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        await page.goto(str(server.make_url("/")))

        # State arrives: the mode, one row per joint, the camera picture.
        await page.wait_for_function("document.getElementById('mode').textContent === 'idle'", timeout=10000)
        assert await page.text_content("#robot") == "obot3"
        assert await page.locator("#joints tbody tr").count() == 6
        assert "shoulder_pitch_joint" in await page.text_content("#joint-0")
        await page.wait_for_function(
            "(() => { const i = document.querySelector('#cameras img'); return i && i.naturalWidth > 0; })()",
            timeout=10000,
        )

        # A depth camera's picture comes grey from the server and is painted here: near red, far blue.
        depth_picture = page.locator("#cameras img[alt='room depth camera']")
        await page.wait_for_function(
            "(() => { const i = document.querySelector(\"#cameras img[alt='room depth camera']\");"
            " return i && i.naturalWidth > 0 && i.style.filter.includes('depth-colours'); })()", timeout=10000)
        import io

        import numpy as np
        from PIL import Image

        shown = np.asarray(Image.open(io.BytesIO(await depth_picture.screenshot())).convert("RGB")).astype(int)
        coloured = np.abs(shown[..., 0] - shown[..., 2]) > 60
        assert coloured.mean() > 0.3, coloured.mean()                 # (a grey picture has none)

        # The robot is drawn from its URDF and follows the joints.
        await page.wait_for_function("window.obotModel && window.obotModel.links > 5", timeout=15000)
        assert await page.locator("#model canvas").count() == 1
        # Simulated base and gripper cameras, colour and depth, drawn from the same model.
        assert await page.evaluate("window.obotModel.views") == 4
        assert await page.locator(".simcam canvas").count() == 4
        assert "shoulder_pitch_joint" in await page.evaluate("window.obotModel.joints")

        # What the depth camera has seen is drawn around the robot: the floor, and the red
        # shirt lying on it where the room has one.
        await page.wait_for_function("window.obotModel.world && window.obotModel.world.count > 500", timeout=15000)
        await page.wait_for_function("window.obotModel.world.near(0.9, 0.25, 0.09, 0.07) !== null", timeout=5000)
        shirt = await page.evaluate("window.obotModel.world.near(0.9, 0.25, 0.09, 0.07)")
        assert shirt[3:] == [201, 79, 79]
        await page.wait_for_function("document.getElementById('world-note').textContent.includes('map cells')")
        await page.click("#world-colour")
        assert await page.text_content("#world-colour") == "Colour: height"
        await page.click("#world-colour")
        assert await page.evaluate("window.obotModel.world.failed") == 0

        # Buttons are requests.
        await page.click("button[data-request=enable]")
        await page.wait_for_function("document.getElementById('mode').textContent === 'active'", timeout=5000)
        assert robot.state()["mode"] == RobotMode.ACTIVE

        # Keyboard driving: W alone does nothing, Shift (deadman) + W drives forward.
        await page.keyboard.down("KeyW")
        await page.wait_for_timeout(500)
        assert abs(robot.state()["base_v"]) < 0.01
        await page.keyboard.down("ShiftLeft")
        await page.wait_for_function("document.getElementById('operator').textContent.includes('moving')", timeout=5000)
        await page.wait_for_timeout(1200)
        assert robot.state()["base_v"] > 0.2
        assert await page.text_content("#pad") == "Keyboard"
        shot = os.environ.get("OBOT_UI_SCREENSHOT")
        if shot:
            await page.screenshot(path=shot, full_page=True)

        # The way driven is drawn, and the map has grown with it.
        await page.wait_for_function("window.obotModel.world.trail > 3", timeout=5000)

        # Plots: chosen signals arrive at the loop's rate and are drawn one panel per unit.
        await page.wait_for_function("window.obotPlots && document.querySelectorAll('.plot-picker input').length > 20")
        await page.evaluate("['qd/4', 'qd_cmd/4', 'base_v'].forEach((id) => window.obotPlots.select(id))")
        await page.wait_for_function("window.obotPlots.samples('qd/4') > 50", timeout=5000)
        assert await page.evaluate("window.obotPlots.panels") == 2            # rad/s and m/s
        assert await page.locator(".plot-canvas").count() == 2
        assert await page.evaluate("window.obotPlots.last('base_v')") > 0.2   # it is driving
        assert "left_wheel_joint velocity" in await page.text_content(".plot-legend")
        # Pointing at a plot reads off every line at that instant.
        await page.locator(".plot-canvas").first.scroll_into_view_if_needed()
        box = await page.locator(".plot-canvas").first.bounding_box()
        await page.mouse.move(box["x"] + box["width"] * 0.8, box["y"] + 60)
        await page.wait_for_function("getComputedStyle(document.querySelector('.plot-tip')).display === 'block'")
        assert "left_wheel_joint velocity" in await page.text_content(".plot-tip")
        await page.mouse.move(5, 5)
        await page.evaluate("window.obotPlots.select('base_v', false)")
        assert await page.evaluate("window.obotPlots.panels") == 1

        # Letting go stops the robot.
        await page.keyboard.up("ShiftLeft")
        await page.keyboard.up("KeyW")
        await page.wait_for_timeout(1200)
        assert abs(robot.state()["base_v"]) < 0.03

        # STOP is an emergency stop.
        await page.click("button[data-request=estop]")
        await page.wait_for_function("document.getElementById('mode').textContent === 'estop'", timeout=5000)
        assert "estop" in await page.text_content("#faults")
        await browser.close()
    await server.close()
    assert errors == []


@pytest.mark.slow
async def test_map_from_above_and_driving_to_a_click(robot, daemon):
    ui = make_server(daemon)
    ui.config.cameras.append(CameraConfig(name="low depth", source="scene:depth", width=320, height=240, fps=15,
                                          xyz=(0.116, 0.0175, 0.143), rpy=(0.0, 0.0, 0.0)))
    ui.config.world.stride = 2
    server = TestServer(ui.app())
    await server.start_server()
    errors = []
    async with playwright_api.async_playwright() as p:
        try:
            browser = await p.chromium.launch()
        except Exception as e:
            await server.close()
            pytest.skip(f"chromium cannot start: {str(e).splitlines()[0]}")
        page = await browser.new_page(viewport={"width": 1280, "height": 1400})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        await page.goto(str(server.make_url("/")))

        # The map from above appears and is drawn: free floor, things, and the robot on it.
        await page.wait_for_function("window.obotPlan && window.obotPlan.grid && window.obotPlan.grid.width > 20 "
                                     "&& window.obotPlan.pose && window.obotPlan.view", timeout=20000)
        drawn = await page.evaluate("""() => {
            const c = document.getElementById('plan');
            const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
            return n / (d.length / 4); }""")
        assert drawn > 0.02
        # the robot on it is its own model from above, drawn again when an arm joint moves
        await page.wait_for_function("window.obotModel && window.obotModel.top && window.obotModel.top.ready "
                                     "&& window.obotPlan.model !== undefined", timeout=20000)
        covered = await page.evaluate("""() => {
            const c = window.obotModel.top.canvas, d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
            return n / (d.length / 4); }""")
        assert 0.03 < covered < 0.6, covered                                            # a robot, not the floor
        draws = await page.evaluate("window.obotModel.setJoints(['shoulder_pitch_joint'], [0.7], null), "
                                    "window.obotModel.top.draws")
        await page.wait_for_function(f"window.obotModel.top.draws > {draws}")
        # ... and it lies on the floor of the 3D view too
        await page.wait_for_function("window.obotModel && window.obotModel.world && window.obotModel.world.floorPlan")

        # Without "Drive to a click" a click on the map does nothing.
        on_page = """([x, y]) => {
            const p = window.obotPlan, g = p.grid, v = p.view;
            const box = document.getElementById('plan').getBoundingClientRect();
            return [box.left + (v.left + (x / g.cell - g.i0) * v.scale) / v.ratio,
                    box.top + (v.top + (g.height - (y / g.cell - g.j0)) * v.scale) / v.ratio]; }"""
        await page.locator("#plan").scroll_into_view_if_needed()
        where = await page.evaluate(on_page, [0.3, -0.5])
        await page.mouse.click(*where)
        await page.wait_for_timeout(500)
        assert ui.nav.state == "idle" and robot.state()["mode"] == RobotMode.IDLE

        # The wheel zooms in about where the pointer is (the robot stays under it), a drag
        # moves the map, and neither sends the robot anywhere.
        await page.click("#nav-goto")
        robot_at = await page.evaluate(on_page, [0.0, 0.0])
        await page.mouse.move(*robot_at)
        await page.mouse.wheel(0, -500)
        await page.wait_for_function("window.obotPlan.zoom > 1.8")
        after = await page.evaluate(on_page, [0.0, 0.0])
        assert abs(after[0] - robot_at[0]) < 2 and abs(after[1] - robot_at[1]) < 2
        far = await page.evaluate(on_page, [1.0, 0.0])
        assert far[0] - after[0] > 1.8 * (where[0] - robot_at[0]) / 0.3               # a metre is twice as long
        await page.mouse.down()
        await page.mouse.move(after[0] - 40, after[1] + 25, steps=4)
        await page.mouse.up()
        moved = await page.evaluate(on_page, [0.0, 0.0])
        assert abs(moved[0] - (after[0] - 40)) < 3 and abs(moved[1] - (after[1] + 25)) < 3
        await page.wait_for_timeout(300)
        assert ui.nav.state == "idle"                                                  # the drag was not a click

        # A click now: the robot is enabled and drives to where the click was.
        where = await page.evaluate(on_page, [0.3, -0.5])
        await page.mouse.click(*where)
        await page.wait_for_function("document.getElementById('world-note').textContent.includes('arrived')",
                                     timeout=60000)
        at = robot.state()
        assert ((at["odom_x"] - 0.3) ** 2 + (at["odom_y"] + 0.5) ** 2) ** 0.5 < 0.12
        await page.dblclick("#plan")                                                    # the whole map again
        assert await page.evaluate("window.obotPlan.zoom") == 1

        # "Map by itself": the robot looks around and goes on from there until told to stop.
        await page.fill("#nav-radius", "1.5")
        await page.click("#nav-explore")
        await page.wait_for_function("document.getElementById('world-note').textContent.includes('mapping by itself')",
                                     timeout=10000)
        assert ui.nav.describe()["exploring"] and ui.nav._explore["radius"] == 1.5
        await page.wait_for_timeout(1500)
        assert abs(robot.state()["base_omega"]) > 0.2                                   # looking around
        await page.click("#nav-stop")
        await page.wait_for_function("!document.getElementById('world-note').textContent.includes('mapping by itself')")
        assert not ui.nav.active
        shot = os.environ.get("OBOT_UI_SCREENSHOT_MAP")
        if shot:
            await page.wait_for_timeout(1500)
            await page.locator("#plan-section").screenshot(path=shot)
        await browser.close()
    await server.close()
    assert not errors, errors


async def test_a_mesh_that_does_not_come_is_asked_for_again(robot, daemon):
    server = TestServer(make_server(daemon).app())
    await server.start_server()
    async with playwright_api.async_playwright() as p:
        try:
            browser = await p.chromium.launch()
        except Exception as e:
            await server.close()
            pytest.skip(f"chromium cannot start: {str(e).splitlines()[0]}")
        page = await browser.new_page()
        asked, missing = {}, []

        async def first_time_fails(route):
            asked[route.request.url] = asked.get(route.request.url, 0) + 1
            await (route.abort() if asked[route.request.url] == 1 else route.continue_())

        await page.route("**/model/**", first_time_fails)
        page.on("console", lambda m: missing.append(m.text) if "no mesh" in m.text else None)
        await page.goto(str(server.make_url("/")))
        await page.wait_for_function("window.obotModel && window.obotModel.links > 5", timeout=15000)
        await page.wait_for_timeout(4000)   # (asked again after 1.5 s)
        assert asked and all(times == 2 for times in asked.values()), asked
        assert not missing
        await browser.close()
    await server.close()


@pytest.mark.parametrize("config", ["obot3.toml", "obot3 with an SO-101"])
async def test_the_hand_is_moved_by_dragging_a_marker(shm_name, tmp_path, config):
    from conftest import REPO, start_daemon, stop_daemon

    from obot import Robot
    from obot.config import load
    from obot.ui.server import UiServer

    if config == "obot3.toml":
        file = REPO / "config" / config
    else:    # the bench configuration of that arm, with the model of the robot that carries it
        text = (REPO / "config/obot1_so101.toml").read_text()
        file = tmp_path / "robot.toml"
        file.write_text(text)
    tools = load(str(file))
    tools.shm_name, tools.cameras = shm_name, []
    if config != "obot3.toml":
        tools.urdf = str(REPO / "description/obot3_so101/obot3_so101.urdf")
    daemon = start_daemon(shm_name, "--sim", config=file)
    server = TestServer(UiServer(tools, cameras=False).app())
    await server.start_server()
    errors = []
    try:
        async with playwright_api.async_playwright() as p:
            try:
                browser = await p.chromium.launch()
            except Exception as e:
                pytest.skip(f"chromium cannot start: {str(e).splitlines()[0]}")
            page = await browser.new_page(viewport={"width": 1280, "height": 1000})
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(str(server.make_url("/")))
            await page.wait_for_function("window.obotArm && armState", timeout=15000)

            # The sums agree with the drawing, and angles found for a place do bring the hand there.
            worst = await page.evaluate("""() => {
              const arm = window.obotArm.solver, names = arm.joints;
              let off = 0, askew = 0, n = 0;
              for (let k = 0; k < 60; k++) {
                const part = (i) => {
                  const v = Math.sin(12.9898 * (k + 1) + 78.233 * (i + 1)) * 43758.5453;
                  return v - Math.floor(v);
                };
                const q = {}, near = {};
                names.forEach((name, i) => {
                  const [lo, hi] = arm.limits[name];
                  q[name] = lo + (0.15 + 0.7 * part(i)) * (hi - lo);
                  near[name] = q[name] + 0.5 * (part(i + 10) - 0.5);
                });
                const hand = arm.hand(q), e = hand.elements;
                const at = { x: e[12], y: e[13], z: e[14] };
                const V = window.obotArm.vector, Q = window.obotArm.quaternion;
                const found = arm.reach(V(at.x, at.y, at.z), Q(hand), near);
                off = Math.max(off, found.off); askew = Math.max(askew, found.askew); n++;
              }
              return [off, askew, n];
            }""")
            assert worst[0] < 0.003 and worst[1] < 0.05, worst

            await page.click("#marker-on")
            assert await page.locator("#marker-go").is_disabled()          # (not enabled yet)
            assert "enable" in await page.text_content("#marker-note")
            await page.click("button[data-request=enable]")
            await page.wait_for_function("armState.mode === 'active'")
            # From somewhere in the open.
            start = [-0.3, 0.1, -0.5, 0.0] if config == "obot3.toml" else [0.0, 0.0, 0.3, 0.9, 0.0]
            names = await page.evaluate("window.obotArm.solver.joints")
            await page.evaluate("(q) => send({type: 'arm', action: 'goto', q, speed: 1.5})",
                                dict(zip(names, start, strict=True)))
            await page.wait_for_function("(armState.status.arm || '').startsWith('there')", timeout=15000)
            await page.click("#marker-reset")

            async def drag(kind, axis, dx, dy):
                await page.locator("#arm-view").scroll_into_view_if_needed()
                x, y = await page.evaluate("([k, a]) => window.obotArm.marker.handleAt(k, a)", [kind, axis])
                await page.mouse.move(x, y)
                await page.mouse.down()
                assert await page.evaluate("window.obotArm.marker.dragging") == kind, axis
                await page.mouse.move(x + dx / 2, y + dy / 2)
                await page.mouse.move(x + dx, y + dy)
                await page.mouse.up()

            place = "window.obotArm.marker.place"
            before = await page.evaluate(place)
            with Robot(shm_name) as robot:
                stood = robot.state()["q"].copy()
                await drag("move", 2, 0, -25)                                  # up, and nothing else
                after = await page.evaluate(place)
                assert after[2] - before[2] > 0.02, (before, after)
                assert abs(after[0] - before[0]) < 0.004 and abs(after[1] - before[1]) < 0.004, (before, after)
                await page.wait_for_timeout(300)
                assert abs(robot.state()["q"] - stood)[list(robot.info.arm_joints)].max() < 0.02   # only shown yet
                if os.environ.get("OBOT_SHOTS"):
                    await page.locator("#arm-section").screenshot(
                        path=f"{os.environ['OBOT_SHOTS']}/marker_{len(names)}.png")
                assert not await page.evaluate("window.obotArm.marker.goal.problem")
                await page.click("#marker-go")
                await page.wait_for_function("armState.status.arm.startsWith('on its way')")
                await page.wait_for_function("armState.status.arm.startsWith('there')", timeout=10000)
                hand = await page.evaluate("""() => { const q = {};
                  info.joints.forEach((n, i) => { q[n] = armState.q_cmd[i] ?? armState.q[i]; });
                  return window.obotArm.solver.hand(q).elements.slice(12, 15); }""")
                assert max(abs(a - b) for a, b in zip(hand, after, strict=True)) < 0.012, (hand, after)

                # A ring turns the hand where it is.
                was, turned = await page.evaluate(place), await page.evaluate("window.obotArm.marker.turn")
                for axis in range(3):                                          # (round the middle, 45 degrees or so)
                    (x, y), (mx, my) = await page.evaluate(
                        "(a) => [['turn', a], ['plane', 0]].map((h) => window.obotArm.marker.handleAt(...h))", axis)
                    await drag("turn", axis, -(y - my) * 0.8, (x - mx) * 0.8)
                now = await page.evaluate("window.obotArm.marker.turn")
                assert abs(sum(a * b for a, b in zip(turned, now, strict=True))) < 0.999
                assert max(abs(a - b) for a, b in zip(was, await page.evaluate(place), strict=True)) < 0.01

                # Into the floor: shown, and not gone to.
                await page.click("#marker-reset")
                await page.evaluate("window.obotArm.marker.goal")
                for _ in range(12):
                    if await page.evaluate("window.obotArm.marker.goal.problem"):
                        break
                    await drag("move", 2, 0, 45)
                assert await page.evaluate("window.obotArm.marker.goal.problem")
                assert "cannot go there" in await page.text_content("#marker-note")
                assert await page.locator("#marker-go").is_disabled()

                # Followed while it is dragged.
                await page.click("#marker-reset")
                await page.check("#marker-follow")
                stood = robot.state()["q"].copy()
                await drag("move", 2, 0, -15)
                await page.wait_for_timeout(1500)
                assert abs(robot.state()["q"] - stood)[list(robot.info.arm_joints)].max() > 0.02
            await browser.close()
    finally:
        await server.close()
        stop_daemon(daemon)
    assert not errors


async def test_the_joints_are_moved_by_sliding_them(shm_name):
    from conftest import REPO, start_daemon, stop_daemon

    from obot import Robot
    from obot.config import load
    from obot.ui.server import UiServer

    file = REPO / "config/obot1_so101.toml"
    tools = load(str(file))
    tools.shm_name, tools.cameras = shm_name, []
    daemon = start_daemon(shm_name, "--sim", config=file)
    server = TestServer(UiServer(tools, cameras=False).app())
    await server.start_server()
    errors = []
    try:
        async with playwright_api.async_playwright() as p:
            try:
                browser = await p.chromium.launch()
            except Exception as e:
                pytest.skip(f"chromium cannot start: {str(e).splitlines()[0]}")
            page = await browser.new_page(viewport={"width": 1280, "height": 1000})
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(str(server.make_url("/")))
            await page.wait_for_function("window.obotArm && armState", timeout=15000)
            with Robot(shm_name) as robot:
                index = {name: robot.info.index(name) for name in robot.info.joint_names}

                def told(name):
                    return float(robot.state()["q_cmd"][index[name]])

                async def slide(name, part, let_go=True):
                    bar = page.locator(f"#joint-{index[name]} .range.slide")
                    await bar.scroll_into_view_if_needed()
                    box = await bar.bounding_box()
                    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                    await page.mouse.move(x, y)
                    await page.mouse.down()
                    await page.mouse.move(x + part * box["width"] / 2, y)
                    await page.mouse.move(x + part * box["width"], y)
                    if let_go:
                        await page.mouse.up()

                await page.click("#slide-on")
                assert await page.locator(".range.slide b:visible").count() == 8       # gripper and wheels too
                await slide("wrist_roll", 0.1)                                         # (not enabled: nothing)
                assert await page.evaluate("Object.keys(slideWanted).length") == 0
                await page.click("button[data-request=enable]")
                await page.wait_for_function("armState.mode === 'active'")
                start = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.3, "wrist_flex": 0.9}
                await page.evaluate("(q) => send({type: 'arm', action: 'goto', q, speed: 1.5})", start)
                await page.wait_for_function("(armState.status.arm || '').startsWith('there')", timeout=15000)

                # Taking hold of a bar moves nothing, wherever it is; sliding does, by as much, and only that joint.
                before = {name: told(name) for name in index}
                await slide("wrist_roll", 0)
                await page.wait_for_timeout(300)
                assert abs(told("wrist_roll") - before["wrist_roll"]) < 0.01
                await page.evaluate("""() => {               // (what is said may be gone before a slow browser looks)
                  window.said = [];
                  const show = showSliders;
                  showSliders = (s) => { said.push(s.status.arm); show(s); }; }""")
                await page.select_option("#slide-speed", "0.25")
                await slide("wrist_roll", 0.1)
                await slide("gripper", 0.15)                 # (while the other is still on its way)
                await page.wait_for_function("said.includes('on its way')", timeout=5000)
                if os.environ.get("OBOT_SHOTS"):
                    await page.locator("#joints").locator("..").screenshot(
                        path=f"{os.environ['OBOT_SHOTS']}/sliders.png")
                await page.wait_for_function("armState.status.arm.startsWith('there')", timeout=10000)
                for name, part in (("wrist_roll", 0.1), ("gripper", 0.15)):
                    i = index[name]
                    span = float(robot.info.q_max[i] - robot.info.q_min[i])
                    assert abs(told(name) - before[name] - part * span) < 0.03 * span, name
                for name in start:
                    assert abs(told(name) - before[name]) < 0.01, name

                # The wheels' are speeds: both go while one is held, and stop when it is let go of.
                def turning():
                    state = robot.state()
                    return [float(state["qd"][index[n]]) for n in ("left_wheel_joint", "right_wheel_joint")]

                for how, sign in (("1", 1), ("-1", -1)):
                    await page.select_option("#wheels-how", how)
                    await slide("left_wheel_joint", 0.2, let_go=False)
                    await page.wait_for_timeout(1500)
                    left, right = turning()
                    assert left > 0.3 and right * sign > 0.3, (left, right)
                    assert "m/s" in await page.text_content("#slide-note")
                    ticks = await page.evaluate(
                        "[...document.querySelectorAll('.wheel i')].map((e) => parseFloat(e.style.left))")
                    assert 60 < ticks[0] < 80 and 60 < 50 + sign * (ticks[1] - 50) < 80, ticks   # as fast as it is
                    if os.environ.get("OBOT_SHOTS") and sign > 0:
                        await page.locator("#joints").locator("..").screenshot(
                            path=f"{os.environ['OBOT_SHOTS']}/wheels.png")
                    await page.mouse.up()
                    await page.wait_for_timeout(1200)
                    assert max(map(abs, turning())) < 0.05
                    assert await page.evaluate(
                        f"document.querySelector('#joint-{index['left_wheel_joint']} .wheel b').style.left") == "50%"

                # Into the floor or the robot: it stays, says so, and the slider goes back.
                stood = told("shoulder_lift")
                await slide("shoulder_lift", 0.45, let_go=False)
                await page.wait_for_function("slideBlocked !== ''")
                assert "in the way" in await page.text_content("#slide-note")
                await page.mouse.up()
                assert "shoulder_lift" not in await page.evaluate("slideWanted")
                await page.click("#slide-stop", force=True)
                assert told("shoulder_lift") - stood < 0.45 * 3.5

                # Stop holds it on the way.
                await page.wait_for_timeout(600)
                await page.select_option("#slide-speed", "0.25")
                await slide("shoulder_pan", 0.2)
                await page.wait_for_function("armState.status.arm.startsWith('on its way')")
                await page.dispatch_event("#slide-stop", "click")   # (click() can take seconds here)
                await page.wait_for_function("armState.status.arm === 'stopped'")
                await page.wait_for_timeout(300)
                held = told("shoulder_pan")
                await page.wait_for_timeout(300)
                assert abs(told("shoulder_pan") - held) < 0.005 and held < 0.2 * 3.84 - 0.05
            await browser.close()
    finally:
        await server.close()
        stop_daemon(daemon)
    assert not errors
