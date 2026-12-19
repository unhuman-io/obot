"""Make the converted arm's base really fixed:  python3 isaac/fix_root.py ASSET_DIR   (run.sh convert does it)

Isaac Sim 6.2's importer marks the mount as the root of the articulation and ties it to the world
with a joint from outside. PhysX then takes the arm for a floating one on a joint: where the
environment puts the base (the floor's height and tilt) is pulled back, and copies of the first
environment fly apart. With the mark on the joint itself the base is fixed, where it is put.
"""

import re
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "usd/arm/payloads/Physics/physics.usda"
s = p.read_text()
marks = '"PhysicsArticulationRootAPI", "NewtonArticulationRootAPI", '
if 'def PhysicsFixedJoint "root_joint" (' in s:
    sys.exit(0)  # done before
assert s.count(marks) == 1, "not the file this was written for"
s = s.replace(marks, "")
s, n = re.subn(r'( *)def PhysicsFixedJoint "root_joint"\n',
               lambda m: f'{m[1]}def PhysicsFixedJoint "root_joint" (\n{m[1]}    prepend apiSchemas = [{marks[:-2]}]\n{m[1]})\n', s)
assert n == 1
# What the importer said about the articulation goes with the mark.
line = re.search(r"\n *(bool newton:selfCollisionEnabled = 0)\n", s)
if line:
    s = s.replace(line[0], "\n", 1)
    s = re.sub(r'(def PhysicsFixedJoint "root_joint" \(.*?\n *\)\n( *)\{\n)', lambda m: f"{m[1]}{m[2]}    {line[1]}\n", s, count=1, flags=re.S)
p.write_text(s)
print("fixed the base in", p)
