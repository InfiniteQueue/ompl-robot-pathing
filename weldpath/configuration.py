"""Arm configurations: which of the robot's solutions for a pose a state is.

A six-axis arm reaches most poses in up to eight ways and, with joints that travel more
than a turn, in more again.  A study can teach a location in one of them, and the manifest
then carries it (``Locator.configuration``): Process Simulate's flags, and the joint values
it solves the location to in that configuration.  The planner has to place the locator in
that solution and keep it there, where it used to choose whichever the inverse kinematics
landed nearest.

**The flags are not read as a rule.**  What "positive" means for a joint is Process
Simulate's business, and the importer's attempt to work them out by hand was wrong for this
robot on two joints of three.  The joint values are Process Simulate's own answer, so they
are the reference, and what is held is the *branch* they are on, read off the geometry:

* **shoulder** -- which side of the joint 1 axis the wrist centre is on, across the plane
  the arm swings in.  It changes where the wrist passes over the joint 1 axis, the
  shoulder singularity, and nowhere else.  Process Simulate's overhead flag.
* **elbow** -- which way the arm is bent at joint 3, read in the plane the arm swings in.
  It changes where the arm is straight, the elbow singularity.  Joint 3's flag.
* **wrist** -- which way joint 5 has turned the wrist: the sign of the angle it holds the
  joint 6 axis at from the joint 4 axis.  It changes where they line up, the wrist
  singularity.  Joint 5's flag.  Read off joint 5's value from where the axes line up,
  not off the axes alone, which cannot tell the two wrists apart.
* **turns** -- which ``2 * pi`` turn each revolute joint is on.  The flag's turn.

The flags then say which of these matter: a part every flag behind it calls irrelevant is
left free.  Nothing here assumes joint 5 is singular at zero or that the shoulder has no
offset -- each boundary is where the geometry actually degenerates, measured off the
manifest's own joint axes through the cell's forward kinematics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .manifest import Locator, Manifest
from .planning import _turn_sector
from .profile import kinematic

# A branch measure is the sine of an angle; under this it is read as on the singularity
# itself, where the branch is not defined and so is not held.
SINGULAR = 1e-3

ARM_JOINTS = 6

# The flag behind each branch, as an index into Process Simulate's per-joint list.
ELBOW_FLAG = 2                  # joint 3
WRIST_FLAG = 4                  # joint 5
SHOULDER_FLAG = 0               # joint 1, alongside the overhead flag


def _closest(p1, d1, p2, d2):
    """The points on two lines nearest each other, or None where they are parallel."""
    w = p1 - p2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) <= 1e-12 * a * c:
        return None
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    return p1 + s * d1, p2 + t * d2


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else v


class ArmBranches:
    """Reads which branch a state of the arm is on.  See the module docstring.

    Built once from the manifest's joint anchors and axes, which are recorded with every
    joint at its captured value: each is turned into its parent link's own frame there, so
    reading it at any other state is one forward-kinematics call per link.  The cell to ask
    is passed per call, so a refinement worker reads its own.
    """

    def __init__(self, cell, man: Manifest):
        names = list(cell.joint_names)[:ARM_JOINTS]
        joints = {j.name: j for j in man.robot.joints}
        if len(names) < ARM_JOINTS or any(n not in joints for n in names):
            raise ValueError(f"the robot has {len(names)} arm joints named in the manifest, "
                             f"and the configuration of a {ARM_JOINTS}-axis arm needs "
                             f"{ARM_JOINTS}")
        self.joints = [joints[n] for n in names]
        if any(j.type != "revolute" for j in self.joints):
            raise ValueError("the arm has a joint that is not revolute")
        self.revolute = [True] * ARM_JOINTS
        scale = man.scale
        q0 = kinematic(np.array([j.captured_value for j in self.joints], dtype=float))
        frames = {}

        def local(link: str, point, axis=None):
            if link not in frames:
                frames[link] = np.linalg.inv(np.asarray(cell.fk(q0, link), dtype=float))
            T = frames[link]
            p = (T @ np.append(np.asarray(point, dtype=float), 1.0))[:3]
            return p, None if axis is None else T[:3, :3] @ np.asarray(axis, dtype=float)

        world = [(np.asarray(j.anchor_world, dtype=float) * scale, _unit(j.unit_axis))
                 for j in self.joints]
        # Each axis, held in the link it is fixed in -- its parent.
        self.axes = [(j.parent_link, *local(j.parent_link, p, u))
                     for j, (p, u) in zip(self.joints, world)]
        # The wrist centre: where the joint 4 and joint 5 axes meet, held in the link
        # between them, which carries both.
        met = _closest(world[3][0], world[3][1], world[4][0], world[4][1])
        centre = world[4][0] if met is None else 0.5 * (met[0] + met[1])
        self.centre = (self.joints[3].child_link, local(self.joints[3].child_link, centre)[0])
        # The wrist, read off joint 5's own value: the angle from the joint 4 axis to the
        # joint 6 axis about joint 5's, which joint 5 turns one for one.  It cannot be read
        # off the axes alone -- the other wrist solution turns joint 4 half a turn, which
        # reverses joint 5's axis as well as the angle, and the two cancel.
        u4, u5, u6 = world[3][1], world[4][1], world[5][1]
        self.wrist_zero = float(np.arctan2(np.cross(u4, u6) @ u5, u4 @ u6)) - float(q0[4])

    def _frames(self, cell, q) -> dict[str, np.ndarray]:
        """Every link this reads, from one state load: ``fk`` loads it, ``state`` holds it."""
        links = {link for link, _p, _u in self.axes} | {self.centre[0]}
        first = next(iter(links))
        out = {first: np.asarray(cell.fk(q, first), dtype=float)}
        transforms = cell.state.link_transforms
        for link in links - {first}:
            out[link] = np.array(transforms[link].matrix(), dtype=float)
        return out

    def measure(self, cell, q) -> dict[str, float]:
        """Each branch's measure, a sine: its sign is the branch, near 0 the singularity."""
        frames = self._frames(cell, np.asarray(q, dtype=float))

        def axis(i: int):
            link, p, u = self.axes[i]
            T = frames[link]
            return (T @ np.append(p, 1.0))[:3], T[:3, :3] @ u

        a1, u1 = axis(0)
        a2, u2 = axis(1)
        a3, u3 = axis(2)
        link, p = self.centre
        w = (frames[link] @ np.append(p, 1.0))[:3]

        # Shoulder: across the plane holding the joint 1 axis and the joint 2 axis's
        # normal, which is the plane the arm swings in -- so the side the wrist is on.
        n = _unit(np.cross(u1, u2))
        r = w - a1
        r = r - (r @ u1) * u1
        shoulder = float(r @ n) / max(float(np.linalg.norm(r)), 1e-12)

        # Elbow: the turn from the upper arm to the forearm about joint 3, in the plane
        # normal to it.  Neither anchor's position along its own axis changes this.
        upper = a3 - a2
        fore = w - a3
        upper = upper - (upper @ u3) * u3
        fore = fore - (fore @ u3) * u3
        elbow = float(np.cross(upper, fore) @ u3) / max(
            float(np.linalg.norm(upper) * np.linalg.norm(fore)), 1e-12)

        # Wrist: the sine of the angle joint 5 holds the joint 6 axis at from the joint 4
        # axis -- see wrist_zero.  0 where they line up, and its sign is the wrist.
        wrist = float(np.sin(self.wrist_zero + float(np.asarray(q, dtype=float)[4])))
        return {"shoulder": shoulder, "elbow": elbow, "wrist": wrist}

    def turns(self, q) -> list[int]:
        return [_turn_sector(v) for v in np.asarray(q, dtype=float)[:ARM_JOINTS]]


def _sign(value: float) -> int:
    return 0 if abs(value) < SINGULAR else (1 if value > 0 else -1)


@dataclass
class Taught:
    """A locator's taught configuration as the planner holds it.

    ``q`` is the taught joint values as kinematic values, ready to seed the inverse
    kinematics.  ``branches`` are the signs held, by part, and ``turns`` the turn held per
    joint index; a part the flags leave free, or that the taught pose sits on the
    singularity of, is in neither.
    """
    q: np.ndarray
    branches: dict[str, int] = field(default_factory=dict)
    turns: dict[int, int] = field(default_factory=dict)
    loose: list[str] = field(default_factory=list)   # parts on a singularity, so not held

    def holds(self, arm: ArmBranches, cell, q) -> bool:
        """Whether ``q`` is in this configuration."""
        q = np.asarray(q, dtype=float)
        got = arm.turns(q)
        if any(got[i] != t for i, t in self.turns.items()):
            return False
        if not self.branches:
            return True
        measured = arm.measure(cell, q)
        return all(_sign(measured[part]) == sign for part, sign in self.branches.items())

    def describe(self) -> str:
        parts = [p for p in ("shoulder", "elbow", "wrist") if p in self.branches]
        out = []
        if parts:
            out.append(f"{', '.join(parts)} branch")
        if self.turns:
            out.append("the turn of joint"
                       + ("s " if len(self.turns) > 1 else " ")
                       + ", ".join(str(i + 1) for i in sorted(self.turns)))
        said = " and ".join(out) if out else "nothing"
        if self.loose:
            said += (f" ({', '.join(self.loose)} not held: the taught pose is on that "
                     f"singularity)")
        return said


def taught(loc: Locator, arm: ArmBranches, cell, joint_names: list[str]) -> Taught:
    """What holding ``loc`` in its taught configuration means.  Raises ValueError where it
    cannot be held: no joint values to read the branch off, or not all of them."""
    c = loc.configuration
    if not c.joint_values:
        raise ValueError("Process Simulate could not reach it in its taught configuration, "
                         "so the manifest gives no joint values in it")
    names = list(joint_names)[:ARM_JOINTS]
    missing = [n for n in names if n not in c.joint_values]
    if missing:
        raise ValueError(f"its configuration gives no value for {', '.join(missing)}")
    q = kinematic(np.array([c.joint_values[n] for n in names], dtype=float))

    flags = list(c.joints)

    def relevant(i: int) -> bool:
        return i < len(flags) and flags[i][0] != "irrelevant"

    wanted = []
    if c.overhead != "irrelevant" or relevant(SHOULDER_FLAG):
        wanted.append("shoulder")
    if relevant(ELBOW_FLAG):
        wanted.append("elbow")
    if relevant(WRIST_FLAG):
        wanted.append("wrist")
    measured = arm.measure(cell, q)
    out = Taught(q=q)
    for part in wanted:
        sign = _sign(measured[part])
        if sign:
            out.branches[part] = sign
        else:
            out.loose.append(part)
    sectors = arm.turns(q)
    for i, (_state, turn) in enumerate(flags[:ARM_JOINTS]):
        if turn is not None:
            out.turns[i] = sectors[i]
    return out
