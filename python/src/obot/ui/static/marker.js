// A marker on the arm's hand that can be dragged, as in RViz: arrows move it, rings turn it, the
// ball in the middle moves it in the plane of the view. Where the arm would go for it is worked
// out here, from the same URDF that is drawn, and shown before anything moves.
import * as THREE from "three";

const PLACE_OK = 0.003;                          // m: nearer than this is there
const TURN_OK = 0.03;                            // rad
const TOOLS = [/gripper_frame/, /^tool0$/, /tcp/, /flange/];   // links that say where the hand works, best first

function originMatrix(o) {
  return new THREE.Matrix4().compose(new THREE.Vector3(...o.xyz),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(o.rpy[0], o.rpy[1], o.rpy[2], "ZYX")), new THREE.Vector3(1, 1, 1));
}

// --- a little linear algebra, for matrices as arrays of rows ------------------------------------
function solve(A, b) {                           // A x = b, A square and (damped) invertible
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let best = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[best][c])) best = r;
    [M[c], M[best]] = [M[best], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let k = r + 1; k < n; k++) sum -= M[r][k] * x[k];
    x[r] = sum / M[r][r];
  }
  return x;
}
const times = (A, x) => A.map((row) => row.reduce((sum, a, i) => sum + a * x[i], 0));
function damped(J, e, damping) {                 // least squares x for J x = e
  const JJt = J.map((a, i) => J.map((b, j) => a.reduce((sum, v, k) => sum + v * b[k], 0) + (i === j ? damping * damping : 0)));
  const y = solve(JJt, e);
  return J[0].map((_, k) => J.reduce((sum, row, i) => sum + row[k] * y[i], 0));
}

// The arm as numbers: where its hand is for given joint angles, and the angles for a place.
export class ArmModel {
  // `limits`: {joint: [lowest, highest]}, for those that have any
  constructor(model, armJoints, limits) {
    this.parent = {};
    for (const joint of model.joints) this.parent[joint.child] = { ...joint, matrix: originMatrix(joint), turn: new THREE.Vector3(...joint.axis).normalize() };
    const arm = new Set(armJoints);
    const above = (link) => { const way = []; for (let j = this.parent[link]; j; j = this.parent[j.parent]) way.unshift(j); return way; };
    this.links = Object.keys(model.links);
    this.ways = Object.fromEntries(this.links.map((link) => [link, above(link)]));
    const turned = (link) => this.ways[link].filter((j) => arm.has(j.name));
    const onArm = this.links.filter((link) => turned(link).length);
    const most = Math.max(...onArm.map((link) => turned(link).length));
    this.tool = TOOLS.map((name) => onArm.find((link) => name.test(link))).find(Boolean)
      || onArm.find((link) => turned(link).length === most);
    this.joints = this.tool ? turned(this.tool).map((j) => j.name) : [];
    this.limits = limits;
    this._findShapes(model.collisions || {}, new Set(onArm), turned);
  }

  // Link frames (Matrix4, from the robot's root) for {joint: angle}; only those asked for.
  frames(q, links = this.links) {
    const known = {};
    const of = (link) => {
      if (known[link]) return known[link];
      const joint = this.parent[link];
      if (!joint) return (known[link] = new THREE.Matrix4());
      const m = of(joint.parent).clone().multiply(joint.matrix);
      const angle = joint.type === "fixed" ? 0 : q[joint.name] || 0;
      if (angle) m.multiply(new THREE.Matrix4().makeRotationAxis(joint.turn, angle));
      return (known[link] = m);
    };
    links.forEach(of);
    return known;
  }

  hand(q) { return this.frames(q, [this.tool])[this.tool]; }

  // Angles that bring the hand to `place` (Vector3), turned as near to `turn` (Quaternion) as that
  // allows: an arm of five joints gets to a place, but not turned in every way there. From the angles
  // of `from` on, whose other joints are kept. {q, off (m), askew (rad)}
  reach(place, turn, from) {
    let best = null;
    const middle = { ...from };
    for (const name of this.joints) if (this.limits[name]) middle[name] = 0.5 * (this.limits[name][0] + this.limits[name][1]);
    for (const start of [from, middle]) {
      const found = this._reach(place, turn, start);
      if (!best || found.off < best.off - 1e-4) best = found;
      if (best.off < PLACE_OK) break;
    }
    return best;
  }

  _reach(place, turn, from) {
    const q = { ...from }, names = this.joints;
    const clamp = (name, v) => (this.limits[name] ? Math.min(this.limits[name][1], Math.max(this.limits[name][0], v)) : v);
    for (const name of names) q[name] = clamp(name, q[name] || 0);
    const at = new THREE.Vector3(), is = new THREE.Quaternion(), p = new THREE.Vector3(), one = new THREE.Vector3();
    const way = this.ways[this.tool].filter((j) => names.includes(j.name));
    const errors = () => {
      const frames = this.frames(q, [this.tool]);
      frames[this.tool].decompose(at, is, one);
      const d = turn.clone().multiply(is.clone().invert());
      if (d.w < 0) d.set(-d.x, -d.y, -d.z, -d.w);
      const s = Math.hypot(d.x, d.y, d.z), angle = 2 * Math.atan2(s, d.w);
      return { frames, away: place.clone().sub(at), askew: s < 1e-9 ? new THREE.Vector3() : new THREE.Vector3(d.x, d.y, d.z).multiplyScalar(angle / s) };
    };
    let e = errors();
    for (let round = 0; round < 120; round++) {
      const columns = way.map((joint) => {
        const frame = e.frames[joint.child];
        const axis = joint.turn.clone().transformDirection(frame);
        return { axis, push: axis.clone().cross(at.clone().sub(p.setFromMatrixPosition(frame))) };
      });
      const ep = e.away.clone().clampLength(0, 0.05).toArray(), eo = e.askew.clone().clampLength(0, 0.3).toArray();
      let free = way.map((_, i) => i);
      const step = new Array(way.length).fill(0);
      // Joints that would go past their limits are left there, and the others do without them.
      while (free.length) {
        const Jp = [0, 1, 2].map((r) => free.map((i) => columns[i].push.getComponent(r)));
        const Jo = [0, 1, 2].map((r) => free.map((i) => columns[i].axis.getComponent(r)));
        // The place first; the turn with what freedom that leaves.
        const first = damped(Jp, ep, 0.005);
        const left = free.map((_, k) => {         // the unit moves, without what they do to the place
          const unit = free.map((__, m) => (m === k ? 1 : 0));
          const undo = damped(Jp, times(Jp, unit), 0.005);
          return unit.map((v, m) => v - undo[m]);
        });
        const N = free.map((_, r) => left.map((column) => column[r]));
        const JoN = Jo.map((row) => left.map((column) => row.reduce((sum, v, m) => sum + v * column[m], 0)));
        const rest = times(Jo, first).map((v, r) => eo[r] - v);
        const second = times(N, damped(JoN, rest, 0.05));
        const moves = first.map((v, k) => Math.min(0.3, Math.max(-0.3, v + second[k])));
        const stuck = free.filter((i, k) => {
          const now = q[names[i]], to = now + moves[k];
          return Math.abs(clamp(names[i], to) - to) > 1e-9 && Math.abs(clamp(names[i], to) - now) < 1e-9;
        });
        if (!stuck.length) { free.forEach((i, k) => { step[i] = moves[k]; }); break; }
        free = free.filter((i) => !stuck.includes(i));
      }
      names.forEach((name, i) => { q[name] = clamp(name, q[name] + step[i]); });
      e = errors();
      if (Math.max(...step.map(Math.abs)) < 1e-5) break;
    }
    return { q, off: e.away.length(), askew: e.askew.length() };
  }

  // --- what is in the way: the robot itself and the floor -----------------------------------------
  _findShapes(collisions, onArm, turned) {
    this.body = [];                               // solids that the arm does not move
    this.skin = [];                               // the arm's: points all over them, by link
    for (const [link, shapes] of Object.entries(collisions)) {
      for (const shape of shapes) {
        const matrix = originMatrix(shape);
        const half = shape.shape === "box" ? shape.size.map((v) => v / 2)
          : shape.shape === "cylinder" ? [shape.radius, shape.radius, shape.length / 2] : [shape.radius, shape.radius, shape.radius];
        if (!onArm.has(link)) { this.body.push({ link, kind: shape.shape, half, matrix }); continue; }
        const steps = half.map((h) => Math.max(1, Math.ceil(h / 0.0125)));
        const points = [];
        for (let i = -steps[0]; i <= steps[0]; i++) for (let j = -steps[1]; j <= steps[1]; j++) for (let k = -steps[2]; k <= steps[2]; k++) {
          if (Math.abs(i) !== steps[0] && Math.abs(j) !== steps[1] && Math.abs(k) !== steps[2]) continue;   // inside
          const point = new THREE.Vector3(i / steps[0] * half[0], j / steps[1] * half[1], k / steps[2] * half[2]);
          if (shape.shape === "cylinder" && Math.hypot(point.x, point.y) > half[0]) point.multiply(new THREE.Vector3(Math.SQRT1_2, Math.SQRT1_2, 1));
          if (shape.shape === "sphere") point.setLength(half[0]);
          points.push(point.applyMatrix4(matrix));
        }
        // The first link turns in the one that carries it: those two always touch.
        this.skin.push({ link, points, beside: turned(link).length === 1 ? turned(link)[0].parent : null });
      }
    }
  }

  // How deep the arm is in the floor and in the robot: {floor: m, "base_link": m, ...}
  depths(q) {
    const frames = this.frames(q), deep = { floor: 0 };
    const solids = this.body.map((b) => ({ ...b, inverse: frames[b.link].clone().multiply(b.matrix).invert() }));
    const p = new THREE.Vector3(), l = new THREE.Vector3();
    for (const { link, points, beside } of this.skin) {
      for (const point of points) {
        p.copy(point).applyMatrix4(frames[link]);
        deep.floor = Math.max(deep.floor, -p.z);
        for (const solid of solids) {
          if (solid.link === beside) continue;
          l.copy(p).applyMatrix4(solid.inverse);
          const [a, b, c] = solid.half;
          const inside = solid.kind === "box" ? Math.min(a - Math.abs(l.x), b - Math.abs(l.y), c - Math.abs(l.z))
            : solid.kind === "cylinder" ? Math.min(a - Math.hypot(l.x, l.y), c - Math.abs(l.z)) : a - l.length();
          if (inside > 0) deep[solid.link] = Math.max(deep[solid.link] || 0, inside);
        }
      }
    }
    return deep;
  }

  // What the arm would run into on its way (all joints arriving together), or "". Where it touches
  // already (folded on its stops), only deeper counts.
  inTheWay(from, to) {
    const before = this.depths(from);
    const farthest = Math.max(0, ...this.joints.map((name) => Math.abs(to[name] - from[name])));
    const steps = Math.max(1, Math.ceil(farthest / 0.06));
    for (let k = 1; k <= steps; k++) {
      const q = { ...from };
      for (const name of this.joints) q[name] = from[name] + (to[name] - from[name]) * k / steps;
      for (const [what, deep] of Object.entries(this.depths(q))) {
        // (The hand's box is a little longer than its fingers, which do pick things up from the floor.)
        if (deep > Math.max(what === "floor" ? 0.008 : 0.003, (before[what] || 0) + 0.003)) return what === "floor" ? "the floor" : "the robot itself";
      }
    }
    return "";
  }
}

// --- the marker that is drawn ---------------------------------------------------------------------
const COLOURS = [0xe03131, 0x2f9e44, 0x1c7ed6];  // x, y, z
const AXES = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
const RING = 0.065, ARROW = 0.1;                 // m

function buildHandles() {
  const arrows = new THREE.Group(), rings = new THREE.Group(), ball = new THREE.Group();
  const up = new THREE.Vector3(0, 1, 0), forward = new THREE.Vector3(0, 0, 1);
  const handle = (group, kind, axis, colour, shapes, pickers) => {
    const material = new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.75, depthTest: false });
    const part = new THREE.Group();
    for (const shape of shapes) { const mesh = new THREE.Mesh(shape, material); mesh.renderOrder = 5; part.add(mesh); }
    for (const shape of pickers) {               // (fatter than what is drawn: a finger has to hit it)
      const mesh = new THREE.Mesh(shape, new THREE.MeshBasicMaterial({ visible: false, side: THREE.DoubleSide }));
      mesh.userData = { kind, axis, material };
      part.add(mesh);
    }
    group.add(part);
    return part;
  };
  AXES.forEach((direction, axis) => {
    const moved = (shape, y) => shape.translate(0, y, 0);
    const shapes = [], pickers = [];
    for (const side of [1, -1]) {
      const head = moved(new THREE.ConeGeometry(0.007, 0.02, 16), ARROW - 0.01);
      const shaft = moved(new THREE.CylinderGeometry(0.002, 0.002, ARROW - RING - 0.022, 8), (ARROW + RING) / 2 - 0.009);
      const grip = moved(new THREE.CylinderGeometry(0.012, 0.012, ARROW - RING + 0.002, 8), (ARROW + RING) / 2 + 0.006);
      for (const shape of [head, shaft, grip]) if (side < 0) shape.rotateX(Math.PI);
      shapes.push(head, shaft);
      pickers.push(grip);
    }
    handle(arrows, "move", axis, COLOURS[axis], shapes, pickers).quaternion.setFromUnitVectors(up, direction);
    handle(rings, "turn", axis, COLOURS[axis], [new THREE.TorusGeometry(RING, 0.0016, 8, 64)],
           [new THREE.TorusGeometry(RING, 0.007, 6, 48)]).quaternion.setFromUnitVectors(forward, direction);
  });
  handle(ball, "plane", 0, 0xf08c00, [new THREE.SphereGeometry(0.007, 16, 12)], [new THREE.SphereGeometry(0.014, 12, 8)]);
  return { arrows, rings, ball };
}

// Add a marker to a view of the arm. `ghost`: a copy of the robot (buildRobot) that shows where the arm
// would go, painted with `paint`; `current()`: {joint: angle} as the arm is told to be now, or as it is.
// `look(place)`: turn the view to a place that is not in it.
export function addMarker({ scene, camera, canvas, container, arm, ghost, paint, current, redraw, look }) {
  const { arrows, rings, ball } = buildHandles();
  const marker = new THREE.Group();
  marker.add(arrows, rings, ball);
  marker.visible = ghost.root.visible = false;
  scene.add(marker, ghost.root);
  const place = marker.position, turn = new THREE.Quaternion(), scale = new THREE.Vector3();
  let alongHand = false, goal = null, changed = () => {}, held = null, lit = null;

  function pose() {
    rings.quaternion.copy(turn);
    if (alongHand) arrows.quaternion.copy(turn); else arrows.quaternion.identity();
    redraw();
  }
  function work() {
    const now = current();
    const found = arm.reach(place, turn, { ...now, ...(goal ? Object.fromEntries(arm.joints.map((n) => [n, goal.q[n]])) : {}) });
    const reached = found.off < PLACE_OK;
    const way = reached ? arm.inTheWay(now, found.q) : "";
    const problem = !reached ? "out of reach by " + (found.off * 1000).toFixed(0) + " mm"
      : way ? way + " is in the way" : "";
    goal = { ...found, problem };
    for (const [name, joint] of Object.entries(ghost.moving)) joint.group.setRotationFromAxisAngle(joint.axis, goal.q[name] || 0);
    paint.color.set(problem ? 0xe03131 : 0xf08c00);
    redraw();
    changed(held !== null);
  }
  // The marker to where the arm gets for it: let go of, it stands for what the arm would do.
  function settle() {
    arm.hand(goal.q).decompose(place, turn, scale);
    pose();
  }
  function reset() {
    goal = { q: { ...current() }, off: 0, askew: 0, problem: "" };
    settle();
    work();
    camera.updateMatrixWorld();
    const seen = place.clone().project(camera);
    if (Math.abs(seen.x) > 0.75 || Math.abs(seen.y) > 0.65 || seen.z > 1) look(place);
  }

  const ray = new THREE.Raycaster(), pointer = new THREE.Vector2();
  function aim(e) {
    const box = canvas.getBoundingClientRect();
    pointer.set((e.clientX - box.left) / box.width * 2 - 1, -((e.clientY - box.top) / box.height) * 2 + 1);
    ray.setFromCamera(pointer, camera);
    return ray.ray;
  }
  function under(e) {
    aim(e);
    marker.updateMatrixWorld(true);
    const hits = ray.intersectObject(marker, true).filter((h) => h.object.userData.kind);
    // The ball is in the middle of the rings: in front of it or behind, it is what is meant.
    return (hits.find((h) => h.object.userData.kind === "plane") || hits[0]) ?? null;
  }
  function light(handle) {
    if (handle === lit) return;
    if (lit) lit.material.opacity = 0.75;
    lit = handle;
    if (lit) lit.material.opacity = 1;
    canvas.style.cursor = lit ? "grab" : "";
    redraw();
  }
  // How far along a line the pointer is (the point of the line nearest to its ray).
  function along(line, from, direction) {
    const b = line.direction.dot(direction), w = line.origin.clone().sub(from);
    const bottom = 1 - b * b;
    return bottom < 0.01 ? null : (w.dot(direction) - b * w.dot(line.direction)) / bottom;
  }

  container.addEventListener("pointerdown", (e) => {
    if (!marker.visible || held || e.button !== 0) return;
    const hit = under(e);
    if (!hit) return;
    e.stopPropagation();                         // (the view is not to turn with it)
    e.preventDefault();
    const { kind, axis } = hit.object.userData;
    light(hit.object.userData);
    const line = aim(e);
    const direction = AXES[axis].clone().applyQuaternion(kind === "turn" || alongHand ? turn : new THREE.Quaternion());
    held = { id: e.pointerId, kind, direction, place: place.clone(), turn: turn.clone() };
    if (kind === "turn") {
      // By the ring's tangent where it was taken hold of: that works seen from the side as well.
      held.grip = hit.point.clone().sub(place).projectOnPlane(direction).setLength(RING).add(place);
      held.tangent = direction.clone().cross(held.grip.clone().sub(place)).normalize();
      held.flat = Math.abs(line.direction.dot(direction)) > 0.3;
    } else if (kind === "plane") {
      held.plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), place);
      held.start = line.intersectPlane(held.plane, new THREE.Vector3());
    } else {
      held.start = along(line, held.place, direction);
    }
    try { canvas.setPointerCapture(e.pointerId); } catch { /* (gone again already) */ }
  }, true);
  container.addEventListener("pointermove", (e) => {
    if (!held) { if (marker.visible && e.buttons === 0) light(under(e)?.object.userData ?? null); return; }
    if (e.pointerId !== held.id) return;
    e.stopPropagation();
    const line = aim(e);
    if (held.kind === "move") {
      const now = along(line, held.place, held.direction);
      if (now === null || held.start === null) return;
      place.copy(held.place).addScaledVector(held.direction, now - held.start);
    } else if (held.kind === "plane") {
      const now = line.intersectPlane(held.plane, new THREE.Vector3());
      if (!now || !held.start) return;
      place.copy(held.place).add(now).sub(held.start);
    } else {
      let angle = null;
      if (held.flat) {
        const now = line.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(held.direction, place), new THREE.Vector3());
        if (now) {
          const a = held.grip.clone().sub(place), b = now.sub(place);
          angle = Math.atan2(a.clone().cross(b).dot(held.direction), a.dot(b));
        }
      } else {
        const now = along(line, held.grip, held.tangent);
        if (now !== null) angle = now / RING;
      }
      if (angle === null) return;
      turn.copy(new THREE.Quaternion().setFromAxisAngle(held.direction, angle)).multiply(held.turn);
    }
    pose();
    work();
  }, true);
  for (const over of ["pointerup", "pointercancel"]) container.addEventListener(over, (e) => {
    if (!held || e.pointerId !== held.id) return;
    e.stopPropagation();
    held = null;
    light(null);
    settle();
    work();
  }, true);

  return {
    get on() { return marker.visible; },
    set on(on) {
      marker.visible = ghost.root.visible = on;
      held = null;
      light(null);
      if (on) reset(); else redraw();
    },
    get dragging() { return held !== null && held.kind; },   // "move", "turn", "plane" or false
    get alongHand() { return alongHand; },
    set alongHand(on) { alongHand = on; pose(); },
    get place() { return place.toArray(); },
    get turn() { return turn.toArray(); },
    reset,
    // Look again whether the way is free: the arm may be elsewhere than when the marker was last moved.
    check() { if (marker.visible && !held) work(); return this.goal; },
    // {q: {joint: rad}, problem: "" or why the arm is not to go there}
    get goal() { return goal && { q: Object.fromEntries(arm.joints.map((n) => [n, goal.q[n]])), problem: goal.problem, off: goal.off, askew: goal.askew }; },
    get turns() { return !goal || goal.askew < TURN_OK; },
    onChange(callback) { changed = callback; },
    // Where a handle can be taken hold of on the page ("move" | "turn" | "plane", 0 to 2), for tests.
    handleAt(kind, axis) {
      const frame = kind === "turn" || alongHand ? turn : new THREE.Quaternion();
      const points = kind === "plane" ? [new THREE.Vector3()]
        : kind === "move" ? [1, -1].map((side) => AXES[axis].clone().multiplyScalar(side * (ARROW - 0.01)))
        : Array.from({ length: 24 }, (_, i) => AXES[(axis + 1) % 3].clone().applyAxisAngle(AXES[axis], i * Math.PI / 12).multiplyScalar(RING));
      const box = canvas.getBoundingClientRect();
      for (const point of points) {
        point.applyQuaternion(frame).add(place).project(camera);
        const at = [box.left + (point.x + 1) / 2 * box.width, box.top + (1 - point.y) / 2 * box.height];
        const hit = under({ clientX: at[0], clientY: at[1] })?.object.userData;
        if (hit && hit.kind === kind && hit.axis === axis) return at;
      }
      return null;
    },
  };
}
