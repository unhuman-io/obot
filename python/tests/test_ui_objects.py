import pytest

aiohttp = pytest.importorskip("aiohttp")
pytest.importorskip("cv2")

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from test_ui import make_server  # noqa: E402


async def test_found_things_are_kept_by_source_and_checked(robot, daemon):
    async with TestClient(TestServer(make_server(daemon).app())) as client:
        assert await (await client.get("/api/objects")).json() == {}
        piece = {"at": [0.3, 0.05, 0.0096], "size": [0.016, 0.032, 0.0096], "yaw": 0.4,
                 "colour": [0.8, 0.1, 0.1], "label": "red 2x4 brick", "chosen": True, "why": "TAKE"}
        said = await client.post("/api/objects", json={"source": "lego", "objects": [piece], "note": "taking it"})
        assert said.status == 200
        kept = (await (await client.get("/api/objects")).json())["lego"]
        assert kept["note"] == "taking it" and kept["age"] < 5
        (o,) = kept["objects"]
        assert o["at"] == piece["at"] and o["label"] == "red 2x4 brick" and o["chosen"]
        assert "why" not in o                                   # (only what is drawn is kept)
        assert kept["paths"] == []

        way = [{"name": "down", "points": [[0.3, 0.05, 0.1], [0.3, 0.05, 0.01]]},
               {"name": "carry", "points": [[0.2, 0, 0.1]]}]
        said = await client.post("/api/objects", json={"source": "lego", "objects": [piece], "paths": way})
        assert said.status == 200
        assert (await (await client.get("/api/objects")).json())["lego"]["paths"] == way
        for bad in ([{"points": []}], [{"points": [[0, 0]]}], [{"name": "x"}], "x"):
            assert (await client.post("/api/objects", json={"objects": [], "paths": bad})).status == 400

        await client.post("/api/objects", json={"source": "lego", "objects": []})   # sees nothing now
        assert (await (await client.get("/api/objects")).json())["lego"]["objects"] == []

        for bad in ({"objects": [{"at": [0, 0]}]}, {"objects": [{"at": [0, 0, float("nan")]}]},
                    {"objects": "x"}, {"objects": [{"size": [1, 1, 1]}]}):
            assert (await client.post("/api/objects", json=bad)).status == 400
        assert (await client.post("/api/objects", data=b"not json")).status == 400

        odd = await client.post("/api/objects", json={"objects": [{"at": [0, 0, 0], "size": [9, 0, 0.01],
                                                                   "colour": [2, -1, 0.5]}]})
        assert odd.status == 200
        (o,) = (await (await client.get("/api/objects")).json())["objects"]["objects"]
        assert o["size"] == [2.0, 0.002, 0.01] and o["colour"] == [1.0, 0.0, 0.5]


async def test_found_things_are_drawn_in_the_arm_view(robot, daemon):
    playwright_api = pytest.importorskip("playwright.async_api")
    import os

    ui = make_server(daemon)
    server = TestServer(ui.app())
    await server.start_server()
    errors = []
    pieces = [{"at": [0.30, 0.03 * k - 0.05, 0.0096], "size": [0.016, 0.032, 0.0096], "yaw": 0.3 * k,
               "colour": c, "label": f"{k} {name} 2x4 brick", "chosen": k == 0}
              for k, (name, c) in enumerate([("red", [0.8, 0.1, 0.1]), ("blue", [0.1, 0.3, 0.8]),
                                             ("yellow", [0.9, 0.8, 0.1])])]
    async with playwright_api.async_playwright() as p:
        try:
            browser = await p.chromium.launch()
        except Exception as e:
            await server.close()
            pytest.skip(f"chromium cannot start: {str(e).splitlines()[0]}")
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "404" not in m.text else None)
        await page.goto(str(server.make_url("/")))
        await page.wait_for_function("window.obotArm !== undefined", timeout=15000)
        assert await page.evaluate("window.obotArm.objects") == 0
        async with aiohttp.ClientSession() as client:
            await client.post(str(server.make_url("/api/objects")),
                              json={"source": "lego", "objects": pieces, "note": "taking 0"})
        await page.wait_for_function("window.obotArm.objects === 3", timeout=5000)
        assert "lego: 0 red 2x4 brick, 1 blue 2x4 brick, 2 yellow 2x4 brick" in await page.text_content("#objects-note")
        way = [{"name": "down", "points": [[0.3, -0.05, 0.1], [0.3, -0.05, 0.01]]},
               {"name": "carry", "points": [[0.2, 0, 0.1]]}]
        async with aiohttp.ClientSession() as client:
            await client.post(str(server.make_url("/api/objects")),
                              json={"source": "lego", "objects": pieces, "note": "taking 0", "paths": way})
        await page.wait_for_function("window.obotArm.objects === 5", timeout=5000)
        assert "Planned way of the hand" in await page.text_content("#objects-note")
        if os.environ.get("OBOT_SHOT"):            # (a picture to look at; OBOT_FOUND: a found.json of pick.py's)
            if os.environ.get("OBOT_FOUND"):
                import json

                with open(os.environ["OBOT_FOUND"]) as f:
                    found = json.load(f)
                async with aiohttp.ClientSession() as client:
                    await client.post(str(server.make_url("/api/objects")), json={"source": "lego", **found})
            await page.wait_for_timeout(1500)
            await page.locator("#arm-section").screenshot(path=os.environ["OBOT_SHOT"])
        await browser.close()
    await server.close()
    assert not errors, errors
