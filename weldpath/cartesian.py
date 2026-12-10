"""Cartesian-space tree search: a route whose every edge is a straight tool move.

The joint tree cannot do this: its edges are joint-space straight lines, which is what
lets it turn a wrist and what keeps it from following the tool's line.  A linear-profile
tree has to be a search of its own.

What is *not* different is the state space.  A tool pose does not determine an arm
configuration -- one pose has several inverse kinematics branches, and an edge that is
clear on one is blocked on another.  A tree whose nodes were poses would therefore keep
finding routes that no single configuration can execute, and joining two of its edges
could demand a wrist flip in the middle of a move the controller drives as a straight
line.  So the nodes here are joint states, exactly as the joint tree's are.  Only the **edge**
changes: the joint chord becomes the Cartesian line, checked along the curve the tool
actually follows.

The route that comes out is a polyline of straight moves, and a polyline is not itself
straight.  That is the point of the search -- the shape is free, sampled rather than
assumed, and nothing here presumes a detour is an offset from the chord, an arc, or any
other family a parametric search would have to be told about in advance.

Two things this module holds to, both learned the hard way elsewhere in the planner:

* **Edges carry their own states.**  ``plan_linear`` seeds each station from the previous
  solution and takes what comes back nearest, so it is greedy and its answer depends on
  where it started.  Asking it the same question twice can give a different chain, or no
  chain.  A tree that stored only endpoints would hand on routes that re-derive
  differently downstream and get thrown out by a verifier that is right to throw them out.
  Every edge here keeps the states it was validated on, and those are the states that
  ship.
* **No branch changes inside an edge.**  A station is refused if it lands further than
  ``jump_rad`` from the one before it on any joint, whatever the inverse kinematics says.
  Scattered seeds are still tried, so other configurations remain reachable, but only by
  starting a new edge from a node that already sits in one -- never by flipping halfway
  along a line the robot will drive without stopping.

  The consequence is worth stating plainly, because it bounds what this search can ever
  answer: **the configuration each half starts in is the one it dies in.**  Every node is
  joined to its root by a chain of stations none of which moved a joint more than
  ``jump_rad``, so a tree cannot walk from one inverse-kinematics branch to another, and
  two endpoints that need a wrist turned between them have no route here at any budget.
  ``branch_refusals`` is how the search notices that it is in that case rather than
  spending the clock on it -- see ``plan_cartesian``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .cell import Cell
from . import candidates, treetrace
from .planning import PlanningError, interpolate_pose, line_stations, rotation_angle

__all__ = ["CartesianBudget", "plan_cartesian"]


@dataclass
class CartesianBudget:
    """How hard the tree searches, and how far it reaches at a time.

    **The three time and count budgets are per gun opening, not per transit.**  The gun
    is part of the shape being steered around -- a tip 150 mm open sweeps a corridor a
    closed one never enters -- so a search that failed says something about the opening it
    ran at and nothing about any other.  ``seconds`` is what one opening gets to produce a
    first route before it is abandoned, ``process_seconds`` what that opening gets
    afterwards to better it, and ``gun_openings`` how many openings are attempted at all.
    They multiply: a transit the tree cannot solve costs ``gun_openings * seconds``, and
    ``planning.Deadline`` is the only thing bounding the product.

    ``extend_mm`` is the one setting worth understanding before the others.  It is how far
    a single extend drives the tool, and it trades the two failure modes against each
    other: short extends explore reliably but grow the tree slowly and pay a
    nearest-neighbour scan per millimetre of progress, while long ones cover ground but
    are refused whole the moment any station on them fails, wasting the inverse kinematics
    already spent on the stations before it.

    ``wide_box_mm`` is not used unless a caller asks for it, and only one does: the
    extraction legs of a detour, where the tree is the sole solver.  It is how far clear
    of the panels and tooling the wider sampling box stands, and the box itself is drawn
    round that geometry rather than round the leg's own two endpoints -- see
    ``planning._cartesian_solutions``, which swaps it in once a seed has failed.

    ``recut`` is the one setting here that is not about the search.  The tree has to reach
    the far endpoint, so it returns straight tool moves over the whole transit including
    the part of it that runs nowhere near a panel, where a straight-line route was never
    what anyone wanted.  With this on, ``planning._recut_outside_band`` cuts the route
    where it leaves the band and gives what is outside to the joint tree.

    ``min_step_mm`` is the counterpart of ``jointtree.JointBudget.min_step_rad``.  An
    extend keeps the stations that cleared, but when the very first one fails -- no
    inverse kinematics, a branch flip, or a collision -- there is nothing to keep, and a
    station is up to ``--check-step-mm`` of travel or one check step of turn, which can be
    more than a pocket has room for.  So that first station is retried along the same line
    at half its size, then a quarter, travel and turn together, until its travel is at most
    this and its turn at most the same fraction of the check step; the first that passes
    every test a station has to pass becomes the node, and the extend ends there.  Off at
    0, and off whatever it says under ``--check-step-mm 0``, where there is no station size
    for it to be a fraction of.

    The default is three halvings of the default ``--check-step-mm``, 7/8 mm, and so 3/8
    degree of turn.  As in the joint tree, any station whose binding measure is between
    half its cap and the whole of it gets exactly three.

    ``balance`` is the joint tree's ``JointBudget.balance``: each sample's tree drawn with
    the smaller one's chance ramping up as the node counts part, never past 90%; 0 is
    strict alternation.  This tree's samples already depend on the geometry once a branch
    seed has been drawn, so it costs no replay that was not already lost.

    ``candidates`` and ``candidate_spacing_mm`` are the joint tree's
    ``JointBudget.candidates`` and ``candidate_spacing_rad``, the spacing measured in this
    tree's own metric: tool travel plus turn at ``orient_weight_mm_per_rad``.

    ``samples`` is how many samples one gun opening's searches may draw between them
    before that opening is abandoned, counted over every seed it restarts from.  While it
    is above zero ``seconds`` does not bound that search -- only the segment's own clock
    does -- so an opening given up has had the same attempt on any machine and under any
    load.  The search after an opening's first route is still timed by
    ``process_seconds``: that is spent looking for a better route, not deciding whether
    there is one.  The default, 70, is the current build's median rate (0.56 samples a
    second over 34 searches that ended on the clock, 2026-11-30) times the 120 s it
    replaces.  0 abandons the opening on ``seconds`` instead.

    ``phase_two_samples`` is ``samples`` for the searches that run where phase two used
    to: a detour's extraction legs, and its traverse where no joint tree run is left to
    plan it.  ``main`` sets it to ``samples`` times ``--phase-two-sample-multiplier``.
    0 there too abandons the opening on ``seconds``.
    """
    seconds: float = 20.0           # wall clock before one gun opening is abandoned
    samples: int = 70               # samples before one gun opening is abandoned; 0 times it
    phase_two_samples: int = 210    # ...on a detour's legs, where phase two used to run
    process_seconds: float = 20.0   # wall clock on better routes, once one is found
    gun_openings: int = 3           # least openings attempted, where that many exist
    max_iters: int = 4000           # sample budget, whichever runs out first
    extend_mm: float = 80.0         # furthest one extend drives the tool
    extend_deg: float = 25.0        # ...and furthest it turns the tool, whichever binds
    margin_mm: float = 300.0        # how far outside the endpoints sampling may stray
    tilt_deg: float = 45.0          # how far off the endpoint slerp an orientation is drawn
    goal_bias: float = 0.10         # share of samples aimed at the far tree's root
    jump_rad: float = 0.50          # largest per-joint step allowed between two stations
    orient_weight_mm_per_rad: float = 200.0     # a radian of turn as this much tool travel
    branch_seeds: int = 8           # scattered seeds tried when the continuing one fails
    branch_refusals: int = 16       # coincident meetings refused before the case is given up
    recut: bool = True              # re-plan the stretches outside the band, joint tree
    seed: int = 0
    box: tuple | None = None        # a wider box to sample in as well; see ``_sample``
    wide_box_mm: float = 300.0      # how far clear of the fixture that wider box stands
    min_step_mm: float = 7.0 / 8    # retried first stations halve to this; 0 never retries
    candidates: int = 3             # nodes one sample may grow from, the nearest first
    candidate_spacing_mm: float = 40.0  # how far apart in the metric those nodes must be
    balance: float = 1.0            # ramp of samples towards the smaller tree; 0 alternates

    @property
    def enabled(self) -> bool:
        return self.seconds > 0.0 and self.max_iters > 0

# ---------------------------------------------------------------------------
# pose helpers
# ---------------------------------------------------------------------------
def _random_rotation(rng: np.random.Generator, max_angle: float) -> np.ndarray:
    """A rotation of at most ``max_angle`` about a uniformly random axis."""
    axis = rng.normal(size=3)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.eye(3)
    axis /= n
    th = float(rng.uniform(-max_angle, max_angle))
    K = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


# ---------------------------------------------------------------------------
# the tree
# ---------------------------------------------------------------------------
@dataclass
class _Node:
    q: np.ndarray
    pose: np.ndarray                # manifest units
    parent: int                     # -1 at the root
    chain: list[np.ndarray]         # states from the parent to here, parent's q pinned first


class _Tree:
    """Nodes and the edges that reached them, with a nearest-neighbour scan over poses.

    Distance is tool travel plus turn, the turn converted to millimetres by
    ``orient_weight_mm_per_rad`` so the two are commensurate.  The rotation part is scored
    by the Frobenius distance between the rotation matrices rather than by the angle
    itself -- ``|Ra - Rb|_F = 2 sqrt(2) sin(theta/2)`` -- because that is one vectorised
    subtraction over the whole tree, where the angle needs a trace and an atan2 per node.
    It is a substitute and not the metric.  Scaled by ``1 / sqrt(2)`` it matches the
    weighted angle for small turns, but it grows as ``2 sin(theta/2)`` rather than as
    ``theta``, so a half turn reads 2 where the angle reads pi; added to the travel term,
    large turns are charged rather less against travel than the weight says.
    """

    def __init__(self, root_q: np.ndarray, root_pose: np.ndarray, w_mm_per_rad: float):
        self.nodes: list[_Node] = [_Node(np.asarray(root_q, dtype=float),
                                         np.asarray(root_pose, dtype=float), -1, [])]
        self.w = w_mm_per_rad / np.sqrt(2.0)     # see the note on the Frobenius form
        self._pos = np.empty((16, 3), dtype=float)
        self._rot = np.empty((16, 9), dtype=float)
        # Per node: extends tried from it, and the sum of how far each got as a share of
        # how far it set out to go -- the record :mod:`weldpath.candidates` ranks by.
        self._tries = np.zeros(16, dtype=float)
        self._gain = np.zeros(16, dtype=float)
        self._n = 0
        self._push(root_pose)

    def _push(self, pose: np.ndarray) -> None:
        if self._n == len(self._pos):
            self._pos = np.vstack([self._pos, np.empty_like(self._pos)])
            self._rot = np.vstack([self._rot, np.empty_like(self._rot)])
            self._tries = np.concatenate([self._tries, np.zeros_like(self._tries)])
            self._gain = np.concatenate([self._gain, np.zeros_like(self._gain)])
        self._pos[self._n] = pose[:3, 3]
        self._rot[self._n] = pose[:3, :3].reshape(9)
        self._n += 1

    def add(self, q: np.ndarray, pose: np.ndarray, parent: int,
            chain: list[np.ndarray]) -> int:
        self.nodes.append(_Node(np.asarray(q, dtype=float),
                                np.asarray(pose, dtype=float), parent, chain))
        self._push(pose)
        return len(self.nodes) - 1

    def distances(self, pose: np.ndarray) -> np.ndarray:
        """Every node's distance to ``pose`` in the search's metric, in node order."""
        dp = np.linalg.norm(self._pos[:self._n] - pose[:3, 3], axis=1)
        dr = np.linalg.norm(self._rot[:self._n] - pose[:3, :3].reshape(9), axis=1)
        return dp + self.w * dr

    def nearest(self, pose: np.ndarray) -> int:
        return int(np.argmin(self.distances(pose)))

    def record(self, index: int, progress: float | None) -> None:
        """Note one extend from ``index`` that got ``progress`` of its way, 0 to 1."""
        if progress is not None:
            self._tries[index] += 1.0
            self._gain[index] += min(max(float(progress), 0.0), 1.0)

    def records(self) -> tuple[np.ndarray, np.ndarray]:
        """Extends tried from each node and their summed progress, for the failure view."""
        return self._tries[:self._n].copy(), self._gain[:self._n].copy()

    def candidate(self, pose: np.ndarray, tried: list[int],
                  spacing: float) -> int | None:
        """The next node to grow from towards ``pose``, after ``tried`` -- see ``candidates``."""
        return candidates.next_candidate(
            self.distances(pose), tried,
            [self.distances(self.nodes[t].pose) for t in tried],
            self._tries[:self._n], self._gain[:self._n], spacing)

    def route_from_root(self, index: int) -> list[np.ndarray]:
        """Every state from this tree's root down to ``index``, in that order."""
        edges: list[list[np.ndarray]] = []
        i = index
        while self.nodes[i].parent >= 0:
            edges.append(self.nodes[i].chain)
            i = self.nodes[i].parent
        out = [self.nodes[i].q]
        for chain in reversed(edges):
            out.extend(chain[1:])           # chain[0] is the state already emitted
        return out


# ---------------------------------------------------------------------------
# the extend
# ---------------------------------------------------------------------------
def _steer(cell: Cell, step_mm: float, max_step: float, budget: CartesianBudget,
           q_from: np.ndarray, pose_from: np.ndarray, pose_to: np.ndarray, *,
           reach_mm: float, rng: np.random.Generator, report: dict | None = None
           ) -> tuple[list[np.ndarray], np.ndarray] | None:
    """Drive the tool along the straight line towards ``pose_to``, as far as it will go.

    Returns the states it reached and the pose it stopped at, or ``None`` when it could
    not leave ``q_from`` at all.  Stopping early is a result, not a failure: the prefix is
    collision free and reachable, so it is a real place for the tree to stand, and
    throwing it away because the rest of the line was blocked is what makes a
    single-shot linear check useless as a search primitive.

    ``plan_linear`` is not reused here for exactly that reason -- it raises on the first
    station it cannot solve, discarding the ones before it -- and because seeding policy
    matters at this level.  The continuing configuration is tried first and alone; only if
    it fails are scattered seeds brought in, and any answer landing further than
    ``jump_rad`` from the previous station on any joint is refused however it was found.

    ``report``, where given, is filled as :func:`weldpath.jointtree._steer` fills it:
    ``short``, whether the only station is a shortened one, and ``progress``, the share
    of the line this extend set out to take that it got -- 0 when it kept nothing, and
    ``None`` when there was nowhere to go.
    """
    if report is not None:
        report.update(short=False, progress=0.0)
    pa = np.asarray(pose_from, dtype=float)
    pb = np.asarray(pose_to, dtype=float)
    dist = float(np.linalg.norm(pb[:3, 3] - pa[:3, 3]))
    turn = rotation_angle(pa[:3, :3], pb[:3, :3])

    # How much of the line this extend takes: whichever of travel and turn binds first.
    t = 1.0
    if dist > 1e-9:
        t = min(t, reach_mm / dist)
    if turn > 1e-9:
        t = min(t, np.radians(budget.extend_deg) / turn)
    if t <= 1e-9:
        if report is not None:
            report["progress"] = None
        return None

    n = line_stations(pa, interpolate_pose(pa, pb, t), step_mm, max_step)

    def station(pose, current):
        """The state for ``pose`` reached from ``current`` by one straight move, or None."""
        q = cell.solve_pose(pose, [current], branch_seeds=0)
        if q is None and budget.branch_seeds:
            q = cell.solve_pose(pose, [current], branch_seeds=budget.branch_seeds, rng=rng)
        if q is None:
            return None                     # no collision-free inverse kinematics here
        if float(np.max(np.abs(q - current))) > budget.jump_rad:
            return None                     # a branch flip; not executable inside one move
        if cell.segment_collides(current, q, max_step=max_step):
            return None                     # clear at both stations, blocked between them
        return q

    chain = [np.asarray(q_from, dtype=float)]
    current = chain[0]
    reached = pa
    s = 0.0                                 # how far along pa -> pb the last kept station is
    for k in range(1, n + 1):
        pose = interpolate_pose(pa, pb, t * k / n)
        q = station(pose, current)
        if q is None:
            break
        chain.append(q)
        current = q
        reached = pose
        s = t * k / n

    # Nothing cleared, so the first station was too long a move for where the tree stands:
    # try shorter ones along the same line -- ``budget.min_step_mm``.  Its turn is held to
    # the same fraction of the check step as its travel is of ``step_mm``.
    if len(chain) < 2 and budget.min_step_mm > 0.0 and np.isfinite(step_mm):
        turn_floor = budget.min_step_mm * max_step / step_mm
        frac = t / n
        travel, angle = dist * frac, turn * frac
        for _ in range(32):
            if travel <= budget.min_step_mm + 1e-9 and not (turn_floor > 0.0
                                                            and angle > turn_floor + 1e-12):
                break
            frac, travel, angle = frac / 2.0, travel / 2.0, angle / 2.0
            pose = interpolate_pose(pa, pb, frac)
            q = station(pose, chain[0])
            if q is not None:
                chain.append(q)
                reached = pose
                s = frac
                if report is not None:
                    report["short"] = True
                break

    if len(chain) < 2:
        return None
    if report is not None:
        report["progress"] = min(1.0, s / t)
    return chain, reached


# ---------------------------------------------------------------------------
# the search
# ---------------------------------------------------------------------------
def _sample(rng: np.random.Generator, pa: np.ndarray, pb: np.ndarray,
            budget: CartesianBudget) -> np.ndarray:
    """A pose to grow towards: a point near the endpoints, turned a little off their slerp.

    Neither half is uniform over what the robot could reach, and both bounds are the
    search's own admission of what it expects.  Position is drawn from the box the two
    endpoints span, inflated by ``margin_mm`` -- a detour has to leave the chord to be
    worth finding, but one that leaves it by more than the fixture is deep is not a detour.
    Orientation is drawn near the interpolation between the two endpoint orientations and
    perturbed by at most ``tilt_deg``, because a tool that arrives at a weld square to the
    panel is square to it most of the way in, and sampling SO(3) freely would spend nearly
    the whole budget on orientations no route uses.

    **The box is a hard wall on where the tool may be put, not merely on where samples
    land.**  A steer travels at most ``extend_mm`` from an existing node towards the
    sample, so every node of the tree lies in the convex hull of the two endpoints and
    this box -- and the box contains them, so the hull is the box.  Nothing can walk the
    tool further out of a pocket than ``margin_mm``, however long the search runs, which
    is what makes that figure the setting an extraction stands or falls on rather than a
    preference about detours.

    ``budget.box`` is a second, wider box offered by the caller, and what is sampled is
    the **smallest box enclosing both** -- a superset of their union, which is not itself
    a box.  Replacing the endpoint box outright would be the obvious reading of "a wider
    box", and it is wrong in one case that matters: a box drawn round the fixture need not
    contain an endpoint, and a search whose samples never come near the place it has to
    reach is worse off than one with no extra room at all.  Enclosing both can only add,
    and being a box it keeps the hull argument above intact.
    """
    lo = np.minimum(pa[:3, 3], pb[:3, 3]) - budget.margin_mm
    hi = np.maximum(pa[:3, 3], pb[:3, 3]) + budget.margin_mm
    if budget.box is not None:
        lo = np.minimum(lo, np.asarray(budget.box[0], dtype=float))
        hi = np.maximum(hi, np.asarray(budget.box[1], dtype=float))
    out = interpolate_pose(pa, pb, float(rng.uniform(0.0, 1.0)))
    out[:3, 3] = rng.uniform(lo, hi)
    out[:3, :3] = out[:3, :3] @ _random_rotation(rng, np.radians(budget.tilt_deg))
    return out


def plan_cartesian(cell: Cell, qa: np.ndarray, qb: np.ndarray, *,
                   max_step: float, label: str = "",
                   budget: CartesianBudget | None = None, log=None) -> list[np.ndarray]:
    """A route from ``qa`` to ``qb`` whose every move is a straight line of the tool.

    Bidirectional, because both ends are given and growing from one of them alone throws
    away half of what is known.  The trees take turns -- alternately, or with
    ``CartesianBudget.balance`` weighted towards the smaller.

    Stations along each edge are spaced by ``Cell.tcp_check_mm`` -- the same tool-space
    step the joint-space check subdivides on, read from the cell rather than passed in so
    that there is one number and no way for a caller to hand this a coarser one.

    The states come back dense -- every station the search validated -- and consecutive
    states are pairwise checked along the Cartesian line between them.  Reducing that to
    the few points a controller needs is the reduction passes' job, not this one's, and
    they already work under the linear profile.

    ``label`` names this search in the failure view and is used for nothing else -- see
    :mod:`weldpath.treetrace`, which keeps the trees a segment builds, these and the joint
    tree's alike, in case the segment ends up with no route at all.
    """
    budget = budget or CartesianBudget()
    rng = np.random.default_rng(budget.seed)
    began = time.perf_counter()
    deadline = began + budget.seconds
    step_mm = float(getattr(cell, "tcp_check_mm", 0.0)) or float("inf")

    pa, pb = cell.pose_mm(qa), cell.pose_mm(qb)
    if cell.in_collision(qa) or cell.in_collision(qb):
        raise PlanningError("cartesian tree: an endpoint is already in collision")

    start = _Tree(qa, pa, budget.orient_weight_mm_per_rad)
    goal = _Tree(qb, pb, budget.orient_weight_mm_per_rad)
    a, b = start, goal
    forward = True                          # whether `a` is still the start tree
    # Per tree, for the log line: nodes owed to a shortened first station, candidates
    # tried after the nearest and how many of those grew, and connect targets switched.
    tallies = {True: {}, False: {}}
    tries = max(1, int(budget.candidates))

    def note(key: str) -> None:
        tallies[forward][key] = tallies[forward].get(key, 0) + 1

    iters = 0
    met = refused = 0       # arrivals at one pose, and those refused on the branch test
    worst = 0.0             # furthest apart two such arrivals were, on any one joint
    while iters < budget.max_iters and time.perf_counter() < deadline:
        iters += 1
        if budget.balance > 0.0:
            forward = rng.uniform() < candidates.start_share(
                len(start.nodes), len(goal.nodes), budget.balance)
            a, b = (start, goal) if forward else (goal, start)
        note("turn")
        target = (b.nodes[0].pose if rng.uniform() < budget.goal_bias
                  else _sample(rng, pa, pb, budget))

        # The nearest node first, then -- while what was grown is less than one full
        # station -- other nodes near the sample: see ``CartesianBudget.candidates``.
        tried: list[int] = []
        new = pose = None
        for c in range(tries):
            i = (a.nearest(target) if c == 0
                 else a.candidate(target, tried, budget.candidate_spacing_mm))
            if i is None:
                break
            tried.append(i)
            got: dict = {}
            grown = _steer(cell, step_mm, max_step, budget, a.nodes[i].q, a.nodes[i].pose,
                           target, reach_mm=budget.extend_mm, rng=rng, report=got)
            a.record(i, got["progress"])
            if c > 0:
                note("extra")
            if grown is None:
                continue
            chain, pose = grown
            new = a.add(chain[-1], pose, i, chain)
            if got["short"]:
                note("short")
            if c > 0:
                note("grew")
            if not got["short"]:
                break
        if new is None:
            a, b, forward = b, a, not forward
            continue
        pose = a.nodes[new].pose

        # Reach for the other tree from where we just landed, repeatedly -- this is the
        # "connect" half, and it is what makes the two trees meet in a handful of extends
        # rather than waiting for a sample to fall between them.
        #
        # A step that keeps nothing turns to another of the far tree's nodes, up to
        # ``candidates`` targets in all, chosen as a sample's candidates are; one that
        # kept only a shortened station carries on towards the same node.
        j = b.nearest(pose)
        targets = [j]
        cursor, cursor_pose, cursor_index = a.nodes[new].q, pose, new
        while time.perf_counter() < deadline:
            got = {}
            step = _steer(cell, step_mm, max_step, budget, cursor, cursor_pose,
                          b.nodes[j].pose, reach_mm=budget.extend_mm, rng=rng,
                          report=got)
            a.record(cursor_index, got["progress"])
            if step is None:
                if len(targets) >= tries:
                    break
                j = b.candidate(cursor_pose, targets, budget.candidate_spacing_mm)
                if j is None:
                    break
                targets.append(j)
                note("switch")
                continue
            if got["short"]:
                note("short")
            link, cursor_pose = step
            cursor_index = a.add(link[-1], cursor_pose, cursor_index, link)
            cursor = link[-1]
            gap = float(np.linalg.norm(cursor_pose[:3, 3] - b.nodes[j].pose[:3, 3]))
            turn = rotation_angle(cursor_pose[:3, :3], b.nodes[j].pose[:3, :3])
            if gap > 1e-6 or turn > 1e-9:
                continue
            # The two trees are at the same pose.  They are not yet at the same joint
            # state: `link` ended wherever the inverse kinematics landed, and the far
            # tree's node is its own solution for that pose.  Closing that gap is a joint
            # move at a standstill, so it is checked as one.
            met += 1
            far = b.nodes[j].q
            apart = float(np.max(np.abs(cursor - far)))
            if apart > budget.jump_rad:
                refused += 1
                worst = max(worst, apart)
                break                       # met in space, on different branches
            if cell.segment_collides(cursor, far, max_step=max_step):
                break
            route = _join(a, cursor_index, b, j, forward)
            treetrace.offer(label, start, goal, "cartesian", seed=budget.seed,
                            opening=cell.opening_mm())
            if log:
                log(f"      cartesian tree: joined after {iters} samples, "
                    f"{len(start.nodes) + len(goal.nodes)} nodes, {len(route)} states"
                    f"{_note(budget, tallies)}")
            return _checked(cell, route, max_step, qa, qb)

        # Every meeting so far has been at one pose with the two halves in different
        # configurations, and enough of them to be the case rather than the luck of where
        # the connect aimed.  That is not a search that needs longer: the two trees are in
        # branches neither can leave -- see the note on this module -- so every remaining
        # second would buy another arrival refused on the same test.  Ended here rather
        # than predicted beforehand, because this is the tree's own evidence at poses it
        # really reached, where a test on the endpoints alone can only guess: a transit
        # whose J1 honestly sweeps two radians looks identical to one needing a wrist
        # turned, and refusing that one its tree would cost a route to save a minute.
        #
        # Conservative in the one way that matters: a single meeting the branch test
        # *passed* -- refused by the collision check instead, so ``refused`` falls behind
        # ``met`` -- means the two halves can hold one configuration between them after
        # all, and then the problem is geometry and the clock is worth spending.
        if refused >= budget.branch_refusals and refused == met:
            treetrace.offer(label, start, goal, "cartesian", seed=budget.seed,
                            opening=cell.opening_mm())
            raise _spent(PlanningError(
                f"cartesian tree: the two halves met at one tool pose {met} times and "
                f"arrived in a different configuration every time, up to {worst:.3f} rad "
                f"apart on one joint against the {budget.jump_rad:g} rad a straight move "
                f"may change; a tool-line edge cannot turn a wrist, so this pair has no "
                f"route here at any budget ({iters} samples, "
                f"{len(start.nodes)} and {len(goal.nodes)} nodes"
                f"{_note(budget, tallies)})"), iters)

        a, b, forward = b, a, not forward

    treetrace.offer(label, start, goal, "cartesian", seed=budget.seed,
                    opening=cell.opening_mm())
    raise _spent(PlanningError(
        f"cartesian tree: no straight-line route after {iters} samples and "
        f"{time.perf_counter() - began:.0f}s ({len(start.nodes)} and {len(goal.nodes)} nodes"
        f"{_note(budget, tallies)})"
        + (f"; the two halves met at one pose {met} time"
           f"{'' if met == 1 else 's'} and were refused on the branch test every time"
           if met and refused == met else "")), iters)


def _spent(exc: PlanningError, samples: int) -> PlanningError:
    """``exc`` carrying how many samples the search drew, for a caller counting them.

    The per-opening loop in :func:`weldpath.planning._cartesian_solutions` abandons an
    opening on samples drawn over all its seeds, and a failed search returns nothing else
    to count them by.
    """
    exc.samples = int(samples)
    return exc


def _note(budget: CartesianBudget, tallies: dict) -> str:
    """The log line's account of shortened stations and extra candidates, per tree.

    Each figure is the start tree's and then the goal tree's.  Parts whose setting is off
    are left out, so a run with both off reads as it did before either existed.
    """
    def pair(key: str) -> str:
        return f"{tallies[True].get(key, 0)} and {tallies[False].get(key, 0)}"

    out = ""
    if budget.balance > 0.0:
        out += f"; {pair('turn')} samples taken"
    if budget.min_step_mm > 0.0:
        out += f"; {pair('short')} from shortened first stations"
    if budget.candidates > 1:
        out += (f"; {pair('extra')} extra candidates, {pair('grew')} of which grew, "
                f"{pair('switch')} connect targets switched")
    return out


def _join(a: _Tree, ia: int, b: _Tree, ib: int, forward: bool) -> list[np.ndarray]:
    """The one state list the two trees describe, in start-to-goal order.

    An edge is stored in the direction it was grown, and the far tree grew backwards from
    the goal, so its half is reversed on the way out.  Reversing is sound here in a way it
    would not be for a joint-space edge that had only been sampled: the line from b to a
    is the same line as from a to b, and the states are kept rather than re-solved, so
    what ships is what was checked.
    """
    left = a.route_from_root(ia)
    right = b.route_from_root(ib)
    right.reverse()
    joined = left + right
    return joined if forward else list(reversed(joined))


def _checked(cell: Cell, route: list[np.ndarray], max_step: float,
             qa: np.ndarray, qb: np.ndarray) -> list[np.ndarray]:
    """The assembled route, with the assembly itself checked rather than assumed.

    Every pair here was validated as it was grown, so this can only fail on a bookkeeping
    mistake -- an edge stitched in the wrong order, or a chain whose ends were not the
    states its nodes claimed.  That is precisely the class of error worth catching at the
    seam rather than three passes downstream, where it reads as a planner that produces
    untraversable routes.
    """
    route[0] = np.asarray(qa, dtype=float)
    route[-1] = np.asarray(qb, dtype=float)
    for k, (x, y) in enumerate(zip(route, route[1:])):
        if cell.segment_collides(x, y, max_step=max_step):
            raise PlanningError(
                f"cartesian tree: assembled route is blocked at move {k} -> {k + 1}, "
                f"which means the tree and the route disagree")
    return route
