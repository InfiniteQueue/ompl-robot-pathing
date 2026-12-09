"""Joint-space tree search: the Cartesian tree's framework with the joint chord as its edge.

:mod:`weldpath.cartesian` exists because a joint-space planner cannot plan linear motion.
This module is the joint-space planner, and it replaced the one this program used to call
-- OMPL, through Tesseract -- because nothing inside that could be seen.  What the
profiling found was that a sampling run's time was not going where the obvious story said
-- ``contactTest`` is **0.013 ms** with the robot 150 mm clear against **4.7 ms** 5 mm off
a panel, so collision checking in open air is nearly free, and yet an OMPL run in open air
was not.  The cost was inside the planner, not the geometry, and no flag reached it.
Putting the same state space and the same edge in a loop of our own made that cost
attributable and the sampling ours to change.

**The same state space, deliberately.**  Nodes are joint vectors, as OMPL's were and as the
Cartesian tree's are.  Nothing here is a different problem; it is the same problem solved
where we can read the clock.

**Three differences that are not incidental.**

* **The edge is checked by the cell, not by the planner.**  Every extend is
  :meth:`Cell.segment_collides` at ``--check-step-deg`` with the tool-space bisection
  under it -- the *same* test ``planning._route_fault`` applies to a finished route.  So a
  route from here cannot be refused by it.  OMPL's could be, and were: it bounded
  ``longest_valid_segment_length``, one distance over the whole joint vector in its own
  metric, which is not commensurable with the largest-single-joint rule the cell uses, and
  counted over the shipped logs of nine studies **47 of 1017 sampler runs came back with a
  route this cell then refused**.  Those were whole searches thrown away.
* **A blocked extend keeps its clear prefix.**  The extend is that same
  ``segment_collides`` cut into ``--check-step-deg`` pieces so that the part which cleared
  is still a place for the tree to stand.  This is the one thing a single-shot check
  cannot give a search, and it is the trick :mod:`weldpath.cartesian` is built on.
* **No inverse kinematics anywhere.**  The Cartesian tree pays a ``solve_pose`` per
  station and refuses any station that lands further than ``jump_rad`` from the last, both
  because its edge is a pose path that an arm has to be found for.  A joint chord is
  already a joint path.  That removes the per-station IK, the branch-flip refusal, and --
  the part that matters for what this is *for* -- the constraint that every edge be a
  straight tool move.  Measured on twelve real failing extractions, the two Cartesian
  trees ended 400 to 600 mm apart after 250 samples with no sampling policy closing the
  gap: those legs are not short of samples, they are short of a *shape*, and a joint edge
  is the shape they were missing.

**Nodes keep out of the joint 5 stop band, and an extend overshoots to see that they do.**
A node is a stop -- ``plan_joint`` returns the node chain, and the reduction passes pick
their waypoints out of it -- and the band is where the robot may not stop, so a station
inside it is not offered as one.

Refusing to *enter* the band would be the simpler rule and it would be a trap.  The band is
``2 * Cell.stop_band_rad`` wide, 0.524 rad at the 15 degrees these cells use, against an
``extend_rad`` of 0.50: no single extend could carry joint 5 across it, so joint 5 could
never change sign, so the wrist could never be reconfigured -- which is most of what this
search is here for, a Cartesian edge being unable to turn a wrist at all.  The margin is 5%,
so the rule would look sound and would quietly turn solvable transits into unsolvable ones.

So an extend that ends inside the band keeps going rather than stopping there, by at most
``band_overshoot_rad`` past its own reach, and takes the first station the other side.  Two
cases have no better answer and are left alone: an extend that cannot get clear within that
much falls back to its last station outside the band, and one that *began* inside it -- from
a locator that placed in the band, which ``toolpath`` reports when it happens -- is not held
to the rule at all.

**Edges do not carry their states, and that is a real difference from the Cartesian
tree.**  That rule is there because ``plan_linear`` is greedy and seeded, so asking it the
same question twice can give a different chain or none; a route that re-derived
differently downstream would be thrown out by a verifier right to throw it out.  A joint
chord has nothing to re-derive -- ``a + t * (b - a)`` is the same line every time -- so
only the two ends need keeping.  It is also why the failure view can draw an edge this
never stored and still be drawing the motion that was checked: see ``plan_joint``.  What
is returned is nevertheless the **dense** station list rather than the waypoints, for a
different reason: ``planning._split_runs`` may label
a near-panel move linear, and a linear move is flown along the tool's straight line rather
than along the joint chord this validated.  At one check step apart the two curves
coincide, so handing back the stations is what makes the route clear under the cell's own
check *as shipped* rather than only as planned.  Returning the waypoints would also have
been sound -- it was the footing OMPL's four-point routes were on, and
``_verify_runs`` is what catches a run that will not fly -- but it would be sound by the
grace of a downstream pass rather than by construction.

**One metric, and it is the max-norm.**  ``segment_collides`` lays its grid down by the
*largest single joint's* delta, so the max-norm is what an edge's price is proportional to.
Ranking neighbours by anything else would rank by one quantity and pay for another: an L2
metric prefers a node that is close in the aggregate over one that is close in the joint
that will decide the check count.  So ``extend_rad`` is a max-norm bound, ``nearest`` is a
max-norm scan, and the two are the same number throughout.  Per-joint weights are offered
for the case where that is the wrong call, and default to none.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import candidates, treetrace
from .cell import Cell
from .planning import PlanningError

__all__ = ["JointBudget", "plan_joint"]


@dataclass
class JointBudget:
    """How hard the tree searches, and how far one extend drives the joint vector.

    The time and count budgets are per gun opening for the reason
    :class:`weldpath.cartesian.CartesianBudget`'s are: the gun is part of the shape being
    steered around, so a search that failed is evidence about the opening it ran at and
    about no other.

    ``extend_rad`` is the setting worth understanding first.  It is the furthest any one
    joint moves in a single extend, so an extend costs at most ``extend_rad / max_step``
    collision tests and that is the whole of what it costs -- there is no inverse
    kinematics behind it.  The trade is the usual one: short extends grow the tree slowly
    and pay a nearest-neighbour scan per unit of progress, long ones cover ground but
    spend more of their tests past the point where the chord is already blocked.  Unlike
    the Cartesian tree's ``extend_mm`` there is no wasted IK in that overrun, which is
    what makes a long extend cheaper here than there.

    ``margin_rad`` is the joint-space analogue of ``CartesianBudget.margin_mm`` and is
    **off by default**, because the thing being compared against samples the full
    kinematic limits.  Set, it confines samples to the box the two endpoints span inflated
    by this much, intersected with the limits.  It is a hard wall on where the arm may be
    put, not a preference: an extend travels at most ``extend_rad`` towards a sample, so
    every node lies in the convex hull of the endpoints and the box, and the box contains
    them.

    ``weights`` scales each joint before the metric is taken, for a cell where a radian of
    one joint is not worth a radian of another.  ``None`` is unit weights, which is what
    the max-norm argument in the module docstring assumes; anything else makes ``nearest``
    rank by something other than what an edge costs, so it is an override rather than a
    tuning knob.

    ``j2_bias`` stretches joint 2's share of every extend towards a random sample: the
    sample is drawn and its nearest node chosen exactly as without it, and then joint 2's
    component of the direction from that node is multiplied by this before the extend
    sets off, clipped to the sampling box.  The max-norm extend divides one reach between
    the joints in proportion to their deltas, so this reapportions an extend rather than
    lengthening it: wherever joint 2 was not already the largest delta it moves this many
    times as far and the others no further; where it becomes the largest it takes the full
    reach and the others give way.  Weights would not do this -- they change which joint
    is the largest only when joint 2 is close to being it already, and they change
    ``nearest`` as well.  Samples aimed at the far tree's root and every connect are left
    alone, since each has to arrive somewhere exact.  1 is the unbiased search.

    It was added to spread a tree whose nodes sit at a near-constant distance from the
    robot.  What a stub cell with no obstacles shows, at Path 1's start pose (2026-11-27,
    300 samples, 8 seeds): at 2 joint 2 moves 1.46 times as far per extend, not 2 --
    joint 2's range is 136 degrees and half the stretched targets are clipped to it --
    and the spread of the tool's distance from the base does not change (interquartile
    536 mm unbiased, 523 at 2).  Joint 2 over its whole range moves the tool only 1587 to
    1864 mm from the base at that pose; joint 3 moves it 1157 to 3048 and joint 5 about
    1300.  And the middle of joint 3's range is the arm near full stretch, which is where
    uniform samples pull the tree.  A stretch changes how fast the tree moves towards its
    samples, not where they are, so it does not move that shell.

    ``direction_share`` is the share of random samples drawn by direction instead of by
    position: a direction drawn uniformly in tool travel at the growing tree's root, put
    through the inverse of the Jacobian there, see :func:`_direction_map`
    -- then a distance uniform along it from the root to the edge of the sampling box, so
    nothing is clipped and the joint direction is exactly the one mapped -- see
    :func:`_sample_direction`.  Uniform positions seen from a root near the edge of the
    box mostly lie towards its middle, and uniform joint-space directions send the tool
    some ways far more often than others.  These do neither, at the price of reaching less
    far into the large parts of the box.  The tool keeps to its drawn direction only near
    the root, where the Jacobian holds; they are uniform as seen from the root only, not
    from the nodes grown since, and ``j2_bias`` is not applied to them.  0 is off, and
    draws nothing extra, so a seed replays as it did before.

    ``min_step_rad`` is for a tree rooted somewhere tight.  An extend is checked in
    stations one ``max_step`` apart and keeps the stations that cleared, but a station is
    the smallest move the tree can make, and when the very first one collides there is
    nothing to keep.  Measured on a pocketed goal (2026-11-27, 73052-11-R_2t to
    73052-06-R_2t in Path 1), one station moved the tool 10 to 118 mm against 4.5 mm of
    clearance at the root, and the goal trees of ten joint searches ended with 3 to 13
    nodes, nearly all of them one or two stations from their parent.  So a first station
    that collides is retried along the same chord at half the step, then a quarter, and so
    on until the step is at most this, and the first that clears becomes the node.  Only
    that one station is taken -- the extend does not walk on at the short step, so a
    retry costs a handful of contact tests whether it clears or not and an open-air extend
    costs nothing extra.  0 is off.

    The default is three halvings of the default ``--check-step-deg``, 3/8 degree.  "Until
    at most" rather than "while at least" is what makes that three: a station is usually a
    little under the check step -- a 0.5 rad extend is ten stations of 2.865 degrees -- so
    its third halving lands just under 3/8 and the stricter rule would never try it.  Any
    station between half a check step and a whole one gets exactly three; a shorter one,
    from an extend that was already short, gets fewer.

    ``candidates`` is how many nodes one sample may be grown from, the nearest first --
    see :mod:`weldpath.candidates`.  When the nearest node moves less than one full
    station -- nothing, or only a shortened one -- the next is taken from the nodes near
    the sample, at least ``candidate_spacing_rad`` from every node tried at it, ranked by
    distance over how far that node's extends have got.  Every node gained is kept.  The
    connect does the same with its target: when a step towards the far tree's node keeps
    nothing it turns to another of the far tree's nodes, chosen the same way, rather than
    giving up.  A step that kept only a shortened station still carries on towards the
    same node, which is how a connect creeps along a slot.  1 is the nearest node alone.

    ``balance`` gives the smaller tree more of the samples.  Strict alternation gives each
    tree half, and where one end is pocketed and the other open the open tree takes its
    half and grows hundreds of nodes while the pocketed one, failing most of its extends,
    stays at a handful.  With this on, each sample's tree is drawn at random, the start
    tree with the chance :func:`weldpath.candidates.start_share` gives from the two node
    counts -- even while the trees match, ramping towards the smaller as the gap opens,
    never past 90%.  It costs one random number per sample, so the samples still replay
    from a seed, but which tree each is applied to now depends on the geometry, as do the
    direction samples, which are drawn from the growing tree's root.  0 is strict
    alternation and draws nothing extra.
    """
    seconds: float = 20.0           # wall clock before one gun opening is abandoned
    process_seconds: float = 20.0   # wall clock on better routes, once one is found
    gun_openings: int = 3           # least openings attempted, where that many exist
    max_iters: int = 20000          # sample budget, whichever runs out first
    extend_rad: float = 0.50        # furthest any one joint moves in one extend
    band_overshoot_rad: float = 0.50  # extra reach to carry joint 5 clear of the stop band
    goal_bias: float = 0.10         # share of samples aimed at the far tree's root
    margin_rad: float | None = None  # confine sampling to the endpoints' box, inflated
    weights: tuple | None = None    # per-joint scaling before the metric; None is unit
    j2_bias: float = 1.0            # joint 2's share of an extend, stretched; 1 is none
    direction_share: float = 0.5    # share of samples drawn by direction from the root
    min_step_rad: float = float(np.radians(3.0) / 8)  # retried first stations halve to this
    candidates: int = 3             # nodes one sample may grow from, the nearest first
    candidate_spacing_rad: float = 0.2  # how far apart in the metric those nodes must be
    balance: float = 1.0            # ramp of samples towards the smaller tree; 0 alternates
    seed: int = 0

    @property
    def enabled(self) -> bool:
        return self.seconds > 0.0 and self.max_iters > 0


@dataclass
class _Node:
    q: np.ndarray
    parent: int                     # -1 at the root


class _Tree:
    """Nodes and the edges between them, with a max-norm nearest-neighbour scan.

    The scan is one vectorised reduction over a contiguous array that grows by doubling,
    which is the same arrangement :class:`weldpath.cartesian._Tree` uses and for the same
    reason: it runs once per sample and once per connect pass, so it is on the hot path
    even though each one is cheap.
    """

    def __init__(self, root_q: np.ndarray, weights: np.ndarray | None):
        root_q = np.asarray(root_q, dtype=float)
        self.nodes: list[_Node] = [_Node(root_q, -1)]
        self.w = weights
        self._q = np.empty((16, len(root_q)), dtype=float)
        # Per node: extends tried from it, and the sum of how far each got as a share of
        # how far it set out to go -- the record :mod:`weldpath.candidates` ranks by.
        self._tries = np.zeros(16, dtype=float)
        self._gain = np.zeros(16, dtype=float)
        self._n = 0
        self._push(root_q)

    def _push(self, q: np.ndarray) -> None:
        if self._n == len(self._q):
            self._q = np.vstack([self._q, np.empty_like(self._q)])
            self._tries = np.concatenate([self._tries, np.zeros_like(self._tries)])
            self._gain = np.concatenate([self._gain, np.zeros_like(self._gain)])
        self._q[self._n] = q
        self._n += 1

    def add(self, q: np.ndarray, parent: int) -> int:
        q = np.asarray(q, dtype=float)
        self.nodes.append(_Node(q, parent))
        self._push(q)
        return len(self.nodes) - 1

    def distances(self, q: np.ndarray) -> np.ndarray:
        """Every node's distance to ``q`` in the search's metric, in node order."""
        d = np.abs(self._q[:self._n] - q)
        if self.w is not None:
            d = d * self.w
        return np.max(d, axis=1)

    def nearest(self, q: np.ndarray) -> int:
        return int(np.argmin(self.distances(q)))

    def record(self, index: int, progress: float | None) -> None:
        """Note one extend from ``index`` that got ``progress`` of its way, 0 to 1."""
        if progress is not None:
            self._tries[index] += 1.0
            self._gain[index] += min(max(float(progress), 0.0), 1.0)

    def records(self) -> tuple[np.ndarray, np.ndarray]:
        """Extends tried from each node and their summed progress, for the failure view."""
        return self._tries[:self._n].copy(), self._gain[:self._n].copy()

    def candidate(self, q: np.ndarray, tried: list[int], spacing: float) -> int | None:
        """The next node to grow from towards ``q``, after ``tried`` -- see ``candidates``."""
        return candidates.next_candidate(
            self.distances(q), tried, [self.distances(self._q[t]) for t in tried],
            self._tries[:self._n], self._gain[:self._n], spacing)

    def route_from_root(self, index: int) -> list[np.ndarray]:
        """The waypoints from this tree's root down to ``index``, in that order."""
        out: list[np.ndarray] = []
        i = index
        while i >= 0:
            out.append(self.nodes[i].q)
            i = self.nodes[i].parent
        out.reverse()
        return out


def _span(a: np.ndarray, b: np.ndarray, w: np.ndarray | None) -> float:
    """The distance the metric reports: the largest single joint's delta, weighted."""
    d = np.abs(np.asarray(b, dtype=float) - np.asarray(a, dtype=float))
    if w is not None:
        d = d * w
    return float(np.max(d))


# ---------------------------------------------------------------------------
# the extend
# ---------------------------------------------------------------------------
def _steer(cell: Cell, max_step: float, budget: JointBudget, w: np.ndarray | None,
           q_from: np.ndarray, q_to: np.ndarray,
           reach_rad: float, exact: bool = False,
           report: dict | None = None) -> list[np.ndarray] | None:
    """Drive the joint vector along the chord towards ``q_to``, as far as it will go.

    Returns the stations it reached, ``q_from`` pinned first, or ``None`` when it could not
    leave ``q_from`` at all.  Stopping early is a result and not a failure.

    This is :meth:`Cell.segment_collides` over the whole extend, cut into pieces one
    ``max_step`` long so that a blocked extend still yields the part that cleared.  Each
    piece is asked of ``segment_collides`` rather than of ``in_collision`` on purpose: the
    bisection under the joint grid is what catches the gun stepping clean through a fixture
    between two samples, and a loop over bare state tests would not have it.  The station
    shared by two consecutive pieces is tested twice and costs nothing the second time --
    ``Cell.in_collision`` remembers its verdict per state.

    ``report``, where given, is filled with what the caller needs to rank the node it
    grew from: ``short``, whether the extend's only station is a shortened one, and
    ``progress``, the share of the way to ``min(reach_rad, span)`` it got -- 0 when it
    kept nothing, and ``None`` when there was nowhere to go.
    """
    if report is not None:
        report.update(short=False, progress=0.0)
    q_from = np.asarray(q_from, dtype=float)
    d = np.asarray(q_to, dtype=float) - q_from
    span = _span(q_from, q_to, w)
    if span < 1e-12:
        if report is not None:
            report["progress"] = None
        return None

    t = min(1.0, reach_rad / span)
    # Pieces are measured in the *unweighted* largest joint, which is what the grid
    # ``segment_collides`` lays down is measured in; the weights belong to the metric that
    # chose this neighbour, not to the check that validates the edge.
    raw = float(np.max(np.abs(d))) * t
    n = max(1, int(np.ceil(raw / max_step)))
    dt = t / n

    # Stations of that same size are what the overshoot walks too, so the only thing it
    # changes is how many there may be.  Bounded by the chord as well: there is nothing
    # past ``q_to`` to walk to.
    most = n
    if dt > 1e-12:
        reach = min(1.0, (reach_rad + max(budget.band_overshoot_rad, 0.0)) / span)
        most = max(n, int(reach / dt))

    # Whether the parent is itself a state the robot may not stop at.  It can be: a
    # locator with no solution outside the band is placed inside it, and a tree rooted
    # there would otherwise be unable to put down a single node.
    from_banded = cell.in_stop_band(q_from)

    chain = [q_from]
    current = q_from
    k = 0
    while k < most:
        # Past its own reach the extend carries on only while the station it has arrived
        # at is one the robot may not stop at -- that is the whole of the overshoot.
        if k >= n and not cell.in_stop_band(current):
            break
        k += 1
        q = q_from + d * (dt * k)
        if not cell.within_limits(q):
            break
        if cell.segment_collides(current, q, max_step=max_step):
            break
        chain.append(q)
        current = q

    # Nothing cleared, so the first station was too long a move for where the tree stands:
    # try shorter ones along the same chord -- ``budget.min_step_rad``.
    if len(chain) == 1 and budget.min_step_rad > 0.0:
        frac, size = dt, raw / n
        while size > budget.min_step_rad + 1e-12:
            frac, size = frac / 2.0, size / 2.0
            q = q_from + d * frac
            if cell.within_limits(q) and not cell.segment_collides(q_from, q,
                                                                   max_step=max_step):
                chain.append(q)
                if report is not None:
                    report["short"] = True
                break

    # The node this extend offers is ``chain[-1]`` and a node is a stop, so trailing
    # stations inside the band are dropped and the extend ends at the last one outside it.
    # An extend left with nothing outside returns None, which reads to the caller as any
    # other blocked extend: the trees swap and another sample is drawn.
    #
    # ``exact`` is the connect's: it has to arrive on the far tree's own node to join, and
    # a far node inside the band is one of the endpoints, which the reduction passes leave
    # alone anyway.  Trimming that arrival away would leave the two halves unable to meet
    # at all.
    if not from_banded:
        while len(chain) > 1 and cell.in_stop_band(chain[-1]):
            if exact and _span(chain[-1], q_to, w) <= 1e-9:
                break
            chain.pop()

    if len(chain) < 2:
        if report is not None:
            report["short"] = False
        return None
    if report is not None:
        # The share of the chord reached, against the share this extend set out to take;
        # an overshoot past the stop band can make it more than 1, which counts as 1.
        raw_d = float(np.max(np.abs(d)))
        s = float(np.max(np.abs(chain[-1] - q_from))) / raw_d if raw_d > 0 else 0.0
        report["progress"] = min(1.0, s / t) if t > 0 else 0.0
    return chain


# ---------------------------------------------------------------------------
# the search
# ---------------------------------------------------------------------------
def _sample(rng: np.random.Generator, cell: Cell, qa: np.ndarray, qb: np.ndarray,
            budget: JointBudget) -> np.ndarray:
    """A configuration to grow towards: uniform over the limits, or over a box in them.

    Uniform over the limits is the default, as it was in the OMPL planner this replaced,
    so that the comparison between the two was of the search and not of the prior.
    ``margin_rad`` is the other option and it is the Cartesian tree's: the arm is expected
    somewhere between its two endpoints, and a detour that leaves that region by more than
    this is not a detour.
    """
    return rng.uniform(*_box(cell, qa, qb, budget))


def _box(cell: Cell, qa: np.ndarray, qb: np.ndarray,
         budget: JointBudget) -> tuple[np.ndarray, np.ndarray]:
    """The region samples are drawn from: the limits, or the margin box inside them."""
    lo, hi = cell.lower, cell.upper
    if budget.margin_rad is not None:
        lo = np.maximum(lo, np.minimum(qa, qb) - budget.margin_rad)
        hi = np.minimum(hi, np.maximum(qa, qb) + budget.margin_rad)
    return lo, hi


def _direction_map(cell: Cell, root: np.ndarray) -> np.ndarray | None:
    """Joint motion per millimetre of tool travel at ``root``: a damped pseudo-inverse.

    Its three columns are tool travel along world x, y and z, so a vector drawn uniformly
    over those three and put through this is a joint direction whose first move sends the
    tool an even way in space, by the least joint motion that does it -- which leaves the
    tool's orientation free and puts the motion in the arm rather than the wrist.  Drawing
    the tool's turn as well was tried and measured (2026-11-30, Path 1, three roots): the
    wrist's three singular values are a tenth of the arm's or less, so the inverse handed
    nearly every direction to the wrist and the tool travelled a tenth as far per radian.

    The Jacobian is taken by forward differences at the root, one forward kinematics per
    joint and one at the root, which a search pays once per tree -- the root does not
    move.  The damping only keeps the inverse finite near a singularity;
    :func:`_sample_direction` normalises what comes out, so it changes no direction away
    from one.

    ``None`` where the cell has no forward kinematics, as a stub cell may not, or the
    Jacobian is not finite; directions are then drawn in joint space.
    """
    pose = getattr(cell, "pose_mm", None)
    if pose is None:
        return None
    h = 1e-4
    p0 = np.asarray(pose(root), dtype=float)[:3, 3]
    cols = []
    for j in range(len(root)):
        q = np.array(root, dtype=float)
        q[j] += h
        cols.append((np.asarray(pose(q), dtype=float)[:3, 3] - p0) / h)
    jac = np.column_stack(cols)
    if not np.all(np.isfinite(jac)):
        return None
    u, s, vt = np.linalg.svd(jac, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return None
    damp = 1e-3 * s[0]
    return vt.T @ np.diag(s / (s * s + damp * damp)) @ u.T


def _sample_direction(rng: np.random.Generator, root: np.ndarray, lo: np.ndarray,
                      hi: np.ndarray, dmap: np.ndarray | None = None) -> np.ndarray:
    """A configuration in a random direction from ``root``, inside the box.

    With ``dmap`` from :func:`_direction_map` the direction is uniform in tool travel at
    the root and mapped to joints; without it, uniform over the joint-space sphere.  The
    mapping is a linearisation, so the tool keeps to that direction only near the root.
    The distance is uniform between the root and wherever that direction leaves the box.
    It draws the same amount whatever the root, the box and the map are: one normal per
    joint, of which the map uses the first three, and one uniform.
    """
    z = rng.normal(size=len(root))
    u = z if dmap is None else dmap @ z[:dmap.shape[1]]
    share = rng.uniform()
    u /= max(float(np.linalg.norm(u)), 1e-12)
    wall = np.where(u > 0.0, hi, lo)
    moving = np.abs(u) > 1e-12
    reach = float(np.min((wall[moving] - root[moving]) / u[moving])) if moving.any() else 0.0
    return np.clip(root + u * (max(reach, 0.0) * share), lo, hi)


# Joint 2 in the cell's joint order, counted from 0 as ``cell.STOP_BAND_JOINT`` is.
BIAS_JOINT = 1


def _stretch(q_near: np.ndarray, target: np.ndarray, lo: np.ndarray, hi: np.ndarray,
             bias: float) -> np.ndarray:
    """``target`` moved so that joint 2's delta from ``q_near`` is ``bias`` times as large.

    The other joints keep their deltas exactly, so the extend still heads where the sample
    pointed in every joint but this one.  Clipped to the sampling box, which can only
    shorten joint 2's share again and never puts the arm somewhere the box forbids.
    """
    if bias == 1.0 or len(target) <= BIAS_JOINT:
        return target
    out = np.array(target, dtype=float)
    j = BIAS_JOINT
    out[j] = np.clip(q_near[j] + bias * (target[j] - q_near[j]), lo[j], hi[j])
    return out


def plan_joint(cell: Cell, qa: np.ndarray, qb: np.ndarray, *,
               max_step: float, label: str = "",
               budget: JointBudget | None = None, log=None) -> list[np.ndarray]:
    """A route of joint moves from ``qa`` to ``qb``, clear under the cell's own check.

    Bidirectional RRT-Connect: the trees take turns -- alternately, or with
    ``JointBudget.balance`` weighted towards the smaller -- and after every extend the tree
    that just grew reaches greedily for the other.  That is the same arrangement
    :func:`weldpath.cartesian.plan_cartesian` uses, which is the point -- the framework is
    held fixed and only the edge changes, so a difference in what the two solve is a
    difference between a straight tool move and a joint chord rather than between two
    searches.

    The states come back dense, every station the search validated, as the Cartesian
    tree's do.  See the module docstring for why that and not the waypoints.

    ``label`` names this search in the log line and in the failure view.

    **Both trees are offered to :mod:`weldpath.treetrace` whatever this returned**, as the
    Cartesian tree's are, so a failed segment can be looked at rather than read off a log
    line that says two node counts.  Offering costs a reference and nothing else: the nodes
    are already built, and the search computes no pose, no clearance and no chain for them.
    The objection to this was that the failure view needs all three per node -- and it
    does, which is why :mod:`weldpath.treeview` derives them from ``q`` when it writes the
    file, on a segment that has already failed, rather than here on every run that has not.
    Deriving an edge there draws the chord that was validated: the stations are
    ``a + t * (b - a)`` at the same ``max_step``, which is the same arithmetic ``_steer``
    did and so the same points for any extend that stayed within its reach.  One that
    overshot to clear the stop band is the same chord at a spacing that can differ.
    """
    budget = budget or JointBudget()
    rng = np.random.default_rng(budget.seed)
    began = time.perf_counter()
    deadline = began + budget.seconds
    w = None if budget.weights is None else np.asarray(budget.weights, dtype=float)

    qa = np.asarray(qa, dtype=float)
    qb = np.asarray(qb, dtype=float)
    if cell.in_collision(qa) or cell.in_collision(qb):
        raise PlanningError("joint tree: an endpoint is already in collision")

    start = _Tree(qa, w)
    goal = _Tree(qb, w)
    a, b = start, goal
    forward = True                          # whether `a` is still the start tree
    # Per tree, for the log line: nodes owed to a shortened first station, candidates
    # tried after the nearest and how many of those grew, and connect targets switched.
    tallies = {True: {}, False: {}}
    box = _box(cell, qa, qb, budget)
    tries = max(1, int(budget.candidates))
    # Per tree, keyed as ``tallies`` is: joint motion per unit of tool motion at its root.
    dmaps = ({True: _direction_map(cell, qa), False: _direction_map(cell, qb)}
             if budget.direction_share > 0.0 else {True: None, False: None})

    def note(key: str) -> None:
        tallies[forward][key] = tallies[forward].get(key, 0) + 1

    iters = 0
    while iters < budget.max_iters and time.perf_counter() < deadline:
        iters += 1
        if budget.balance > 0.0:
            # Drawn every sample, so the draws stay in step whichever tree it picks.
            forward = rng.uniform() < candidates.start_share(
                len(start.nodes), len(goal.nodes), budget.balance)
            a, b = (start, goal) if forward else (goal, start)
        note("turn")
        aimed = rng.uniform() < budget.goal_bias
        # The direction draw is only made where the setting is on, so a seed replays its
        # samples as it did before that setting existed.
        directed = (not aimed and budget.direction_share > 0.0
                    and rng.uniform() < budget.direction_share)
        if aimed:
            drawn = b.nodes[0].q
        elif directed:
            drawn = _sample_direction(rng, a.nodes[0].q, *box, dmaps[forward])
        else:
            drawn = _sample(rng, cell, qa, qb, budget)

        # The nearest node first, then -- while what was grown is less than one full
        # station -- other nodes near the sample: see ``JointBudget.candidates``.
        tried: list[int] = []
        new = None
        for c in range(tries):
            i = (a.nearest(drawn) if c == 0
                 else a.candidate(drawn, tried, budget.candidate_spacing_rad))
            if i is None:
                break
            tried.append(i)
            target = drawn
            if not aimed and not directed:
                # Each node is chosen for the sample as drawn; only the direction the
                # extend sets off in is changed.  No draw depends on it, so a seed still
                # replays the same sample sequence -- what each iteration aimed at is the
                # sample with joint 2 stretched from the node it grew from.
                target = _stretch(a.nodes[i].q, drawn, *box, budget.j2_bias)
            got: dict = {}
            chain = _steer(cell, max_step, budget, w, a.nodes[i].q, target,
                           budget.extend_rad, report=got)
            a.record(i, got["progress"])
            if c > 0:
                note("extra")
            if chain is None:
                continue
            new = a.add(chain[-1], i)
            if got["short"]:
                note("short")
            if c > 0:
                note("grew")
            if not got["short"]:
                break
        if new is None:
            a, b, forward = b, a, not forward
            continue

        # The connect half: reach for the other tree from where we just landed, over and
        # over, which is what makes the two meet in a handful of extends rather than
        # waiting for a sample to fall between them.  In joint space the meeting is
        # unambiguous -- the far node *is* a configuration, so arriving at it is arriving,
        # with no pose that two branches could both answer and no standstill move left to
        # check.
        #
        # A step that keeps nothing turns to another of the far tree's nodes, up to
        # ``candidates`` targets in all, chosen as a sample's candidates are.
        j = b.nearest(a.nodes[new].q)
        targets = [j]
        cursor, cursor_index = a.nodes[new].q, new
        while time.perf_counter() < deadline:
            far = b.nodes[j].q
            got = {}
            step = _steer(cell, max_step, budget, w, cursor, far, budget.extend_rad,
                          exact=True, report=got)
            a.record(cursor_index, got["progress"])
            if step is None:
                if len(targets) >= tries:
                    break
                j = b.candidate(cursor, targets, budget.candidate_spacing_rad)
                if j is None:
                    break
                targets.append(j)
                note("switch")
                continue
            if got["short"]:
                note("short")
            cursor_index = a.add(step[-1], cursor_index)
            cursor = step[-1]
            if _span(cursor, far, w) > 1e-9:
                continue
            route = _join(a, cursor_index, b, j, forward, max_step)
            treetrace.offer(label, start, goal, "joint", seed=budget.seed,
                            opening=cell.opening_mm())
            if log:
                log(f"      joint tree: joined after {iters} samples, "
                    f"{len(start.nodes) + len(goal.nodes)} nodes, {len(route)} states"
                    f"{_note(budget, tallies)}")
            return _checked(cell, route, max_step, qa, qb)

        a, b, forward = b, a, not forward

    treetrace.offer(label, start, goal, "joint", seed=budget.seed,
                    opening=cell.opening_mm())
    raise PlanningError(
        f"joint tree: no route after {iters} samples and "
        f"{time.perf_counter() - began:.0f}s "
        f"({len(start.nodes)} and {len(goal.nodes)} nodes{_note(budget, tallies)})")


def _note(budget: JointBudget, tallies: dict) -> str:
    """The log line's account of shortened stations and extra candidates, per tree.

    Each figure is the start tree's and then the goal tree's.  Parts whose setting is off
    are left out, so a run with both off reads as it did before either existed.
    """
    def pair(key: str) -> str:
        return f"{tallies[True].get(key, 0)} and {tallies[False].get(key, 0)}"

    out = ""
    if budget.balance > 0.0:
        out += f"; {pair('turn')} samples taken"
    if budget.min_step_rad > 0.0:
        out += f"; {pair('short')} from shortened first stations"
    if budget.candidates > 1:
        out += (f"; {pair('extra')} extra candidates, {pair('grew')} of which grew, "
                f"{pair('switch')} connect targets switched")
    return out


def _join(a: _Tree, ia: int, b: _Tree, ib: int, forward: bool,
          max_step: float) -> list[np.ndarray]:
    """The one state list the two trees describe, dense, in start-to-goal order.

    The waypoints are what the trees hold; the stations between them are re-derived here
    rather than stored, a joint chord being the same line every time it is asked for --
    see the module docstring.  The re-derived stations are the ones ``_steer`` checked for
    any extend that stayed within its reach; an extend that overshot to clear the stop band
    can come back at a different spacing along the same chord, which :func:`_checked`
    covers by re-running the check over the assembled route rather than trusting it.
    ``a`` and ``b`` meet at the same configuration, so the far tree's copy of it is dropped
    on the way in.
    """
    waypoints = a.route_from_root(ia) + b.route_from_root(ib)[::-1][1:]
    if not forward:
        waypoints.reverse()

    out = [waypoints[0]]
    for x, y in zip(waypoints, waypoints[1:]):
        span = float(np.max(np.abs(y - x)))
        n = max(1, int(np.ceil(span / max_step)))
        for k in range(1, n + 1):
            out.append(x + (y - x) * (k / n))
    return out


def _checked(cell: Cell, route: list[np.ndarray], max_step: float,
             qa: np.ndarray, qb: np.ndarray) -> list[np.ndarray]:
    """The assembled route, with the assembly itself checked rather than assumed.

    Every pair here was validated as it was grown, so this can only fail on a bookkeeping
    mistake -- an edge stitched in the wrong order, or a tree reversed that should not have
    been.  That is the class of error worth catching at the seam rather than three passes
    downstream, where it reads as a planner producing untraversable routes.  It is nearly
    free: the cell remembers a contact test per state, and these are the states it just
    made.
    """
    route[0] = np.asarray(qa, dtype=float)
    route[-1] = np.asarray(qb, dtype=float)
    for k, (x, y) in enumerate(zip(route, route[1:])):
        if cell.segment_collides(x, y, max_step=max_step):
            raise PlanningError(
                f"joint tree: assembled route is blocked at move {k} -> {k + 1}, "
                f"which means the tree and the route disagree")
    return route
