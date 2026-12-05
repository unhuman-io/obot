"""The classes of things the garage network tells apart, and which of the teacher's classes
each is made of.

The teacher is a large network trained on ADE20K (150 classes of things in pictures of
rooms and streets). Its classes are folded into the few that matter to a robot on a garage
floor. Class 0 means none of the others, as in the page server (segment.Labels.NOTHING).
Anything the teacher has that is not named here becomes "other".

Change the list, label again, train again: nothing else depends on it.
"""

from __future__ import annotations

# (name, colour on the page as r g b, the teacher's names for it)
CLASSES: list[tuple[str, tuple[int, int, int], tuple[str, ...]]] = [
    ("other", (0, 0, 0), ()),
    # A concrete floor is often taken for a road or a pavement.
    ("floor", (110, 110, 110), ("floor", "road", "sidewalk", "earth", "path", "rug", "dirt track", "runway",
                                "land", "sand", "field", "grass")),
    ("wall", (190, 190, 170), ("wall", "building", "fence", "column", "house", "skyscraper", "hovel")),
    ("ceiling", (230, 230, 230), ("ceiling",)),
    ("door", (150, 90, 40), ("door", "screen door")),
    ("window", (120, 190, 255), ("windowpane", "blind")),
    ("vehicle", (220, 40, 40), ("car", "bus", "truck", "van", "minibike", "boat", "airplane", "ship")),
    ("bicycle", (255, 130, 0), ("bicycle",)),
    ("shelves", (150, 110, 200), ("shelf", "cabinet", "bookcase", "wardrobe", "chest of drawers", "case", "buffet")),
    ("table", (200, 160, 60), ("table", "desk", "counter", "countertop", "coffee table", "kitchen island",
                               "pool table", "bar")),
    ("seat", (60, 160, 90), ("chair", "sofa", "armchair", "seat", "swivel chair", "bench", "stool", "ottoman",
                             "cushion")),
    ("box", (40, 170, 190), ("box", "basket", "barrel", "bag", "ashcan", "tank", "tray", "pot", "bottle")),
    ("person", (255, 60, 200), ("person",)),
    ("animal", (255, 200, 0), ("animal",)),
    ("appliance", (90, 90, 220), ("refrigerator", "washer", "oven", "stove", "dishwasher", "microwave", "radiator",
                                  "fan", "computer", "monitor", "screen", "crt screen", "television receiver",
                                  "arcade machine")),
    ("clothes", (240, 150, 170), ("apparel", "towel", "blanket", "curtain", "pillow")),
    ("stairs", (255, 255, 0), ("stairs", "stairway", "step", "escalator")),
    ("plant", (40, 120, 40), ("plant", "tree", "flower", "palm")),
]

NAMES = [name for name, _, _ in CLASSES]
COLOURS = [colour for _, colour, _ in CLASSES]
IGNORE = 255   # in a label picture: the teacher was not sure, nothing is learnt from this pixel


def from_teacher(teacher_names: dict[int, str]) -> tuple[list[int], list[str]]:
    """For each of the teacher's classes (by its number) the class here, and the teacher's
    names that are in none of the lists above (they become "other")."""
    def plain(name: str) -> str:   # "chest of drawers, chest, bureau, dresser" -> "chest of drawers"
        return name.replace(";", ",").split(",")[0].strip().lower()

    ours = {theirs: k for k, (_, _, names) in enumerate(CLASSES) for theirs in names}
    count = max(teacher_names) + 1
    to_ours = [ours.get(plain(teacher_names.get(k, "")), 0) for k in range(count)]
    unused = [plain(teacher_names[k]) for k in sorted(teacher_names) if to_ours[k] == 0]
    known = {plain(name) for name in teacher_names.values()}
    missing = sorted(name for name in ours if name not in known)
    if missing:
        raise ValueError(f"the teacher has no classes called {missing}: classes.py names them")
    return to_ours, unused
