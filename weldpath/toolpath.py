"""Turn the manifest's ordered locators into planned, phased motion.

Locators are visited in manifest order and one output segment is produced per consecutive
pair, matching the sample output.

A transit runs weld to weld and is free to curve away from the panel immediately.  Welds
used to get a straight lead-in and lead-out of a fixed length along one fixed direction,
which asked for a clear tunnel a weld set deep in panelling often has no room for; where a
straight run near the panel is wanted it is now found by measuring the route, in
:func:`~weldpath.planning._finish`, rather than assumed at the weld.  Per the brief the
gun is treated as stationary through the weld: the robot stops at the locator, the opening
changes from ``gun_opening_arrive`` to ``gun_opening_leave``, and no motion is planned for
the closing itself.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field

import numpy as np

from . import meshprep
from . import stagetrace
from . import treetrace
from .cell import PROBE_EPSILON_MM, STOP_BAND_JOINT, Cell
from .manifest import Locator, Manifest, flexible_locators
from .configuration import ArmBranches, Taught, taught as taught_configuration
from .cartesian import CartesianBudget
from .jointtree import JointBudget
from .fallback import FallbackFinder
from .penalty import GunPreference
from . import parallel
from .planning import (DEFAULT_FINISH_ATTEMPTS, LIN, PTP, Deadline, LinearZone,
                       MotionModel, OmplBudget, PlanningError,
                       Relocation, StandOff, opening_cap, snap_opening, unique_openings,
                       plan_freespace, _flatten, _refine_chain, _same_opening,
                       _split_runs, _stop_cost, _verify_runs, rotation_angle, validate)



# How much of a blocking hull's own size the re-cut aims at.  Half, so one step divides
# it about eight ways: a step that only shaved it would need many rebuilds to say anything,
# and one much finer would pay for a cut well past the point the refusal is answered.  The
# hull shrinks with every step, so this converges on its own and the floor is what stops it.
RECUT_FRACTION = 0.5

# How far a taught configuration's joint values may put the tool from the location they
# were solved for before the run says they do not describe it.  The study's robot and this
# cell's agree to about 0.1 mm on Path 1, so these are loose against that and tight against
# joint values that belong to some other pose.
TAUGHT_MISMATCH_MM = 1.0
TAUGHT_MISMATCH_DEG = 0.5


def _mm(opening: float | None) -> str:
    """A gun opening for a log line, where ``None`` is a cell with no gun joint."""
    return "no gun state" if opening is None else f"{opening:g} mm"


def _took(seconds: float) -> str:
    """An elapsed time, in the unit the reader is holding it against.

    Seconds are what every other figure in this log is in -- the per-run limits, the
    shortcut and polish budgets, each solve -- so they stay the number.  A segment is the
    one thing here that routinely runs into minutes, and reading ``--segment-minutes``
    against ``412.3s`` is arithmetic the log can do instead.
    """
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    return f"{seconds:.1f}s ({seconds / 60:.1f} min)"


def _fixed_neighbours(locators: list[Locator], flexible: set[str]
                      ) -> tuple[dict[str, Locator], dict[str, Locator]]:
    """The nearest fixed locator before and after each flexible one, by name."""
    before: dict[str, Locator] = {}
    after: dict[str, Locator] = {}
    for order, out in ((locators, before), (locators[::-1], after)):
        fixed = None
        for loc in order:
            if loc.name in flexible:
                out[loc.name] = fixed
            else:
                fixed = loc
    return before, after


@dataclass(frozen=True)
class _Blocked:
    """A locator a hull refused: which pair, which hull on each side, how deep, where.

    ``distance`` and ``q`` are in environment units, as the cell reports them.  The pose is
    the one the diagnosis measured, which is a solution taken without the collision check:
    the collision-free solve returned nothing, so there is no better pose to name.

    ``clearance`` is the obstacle clearance the locator was being placed against, read
    while it was in force: a weld's, a flexible via's group's, or the cell's own.
    """
    locator: str
    opening: float
    pair: tuple[str, str]
    hulls: tuple[int, int]
    distance: float
    q: np.ndarray
    clearance: float


@dataclass
class _Scan:
    """What one sweep of a parameter found: the winner, every sample, and the windows."""
    best: float | None              # the value kept, or None where nothing was clear
    samples: dict                   # value -> (state or None, clearance)
    windows: list                   # runs of consecutive clear samples, in order
    spacing: float                  # how fine the sweep ended up

    @property
    def tried(self) -> int:
        return len(self.samples)

    def describe(self, scale: float = 1.0, plus: bool = False) -> str:
        """The clear windows, as a log line says them.  ``scale`` carries a sign.

        ``plus`` prints the sign on positive values, which a stand-off wants -- it is a
        displacement, and the direction is half of what it says -- and an opening does not.
        """
        fmt = "{:+.2f}" if plus else "{:.2f}"
        return ", ".join(
            fmt.format(scale * r[0]) if len(r) == 1 else
            f"{fmt.format(scale * r[0])} to {fmt.format(scale * r[-1])}"
            for r in self.windows)


def _scan_for_clear(lo: float, hi: float, *, scan: float, resolution: float,
                    measure, known: dict | None = None) -> _Scan:
    """The value in ``lo..hi`` placing the robot with the most room, and where else was clear.

    One algorithm on one parameter, shared by the two axes a blocked weld can be freed
    along: how far its pose stands off the panel, and how far the gun is open.  All it
    wants of the caller is ``measure(x) -> (state, clearance)``, a blocked value reading
    ``-inf``.  The two were the same code written twice before this; they are the same
    question asked of different numbers.

    Not a bisection, because clear is not monotonic in either parameter.  Backing a weld
    off frees the tip from the panel but can put the throat into tooling behind it, and
    opening the gun frees the throat but swings the moving electrode into whatever is
    beside it -- so in both cases there may be several clear windows with blocked ground
    between them, some narrower than any fixed scan.  So:

    1. scan the range every ``scan``;
    2. split every gap between two blocked samples in half, and again, until the spacing is
       at or below ``resolution`` -- carrying on after something is clear, since a better
       window may be narrower.  A window narrower than the final spacing can still fall
       between samples and be missed.  A gap with a clear end is not split: anything clear
       inside it runs on from that sample's window, which the climb below explores;
    3. in every clear window, climb from its best sample -- try half the scan spacing either
       side, keep whichever reads more clearance, halve, stop at the resolution.  That finds
       the best point near that sample, not necessarily a narrower peak elsewhere in a wide
       window.

    ``known`` pre-seeds values the caller has already measured, so a sweep bounded by a
    solve that has just failed does not pay for it twice.
    """
    samples: dict = dict(known or {})

    def sample(x: float) -> float:
        x = round(min(max(x, lo), hi), 9)
        if x not in samples:
            samples[x] = measure(x)
        return x

    def clear(x: float) -> bool:
        return samples[x][0] is not None

    def rank(x: float) -> tuple[float, float]:
        return samples[x][1], x

    cells = max(1, int(np.ceil((hi - lo) / scan - 1e-9)))
    step = (hi - lo) / cells
    for k in range(cells + 1):
        sample(lo + k * step)
    coarse = step

    while step > resolution + 1e-9:
        grid = sorted(samples)
        step /= 2.0
        gaps = [(a + b) / 2.0 for a, b in zip(grid, grid[1:])
                if not clear(a) and not clear(b)]
        if not gaps:
            break
        for x in gaps:
            sample(x)

    windows: list[list[float]] = []
    run: list[float] = []
    for x in sorted(samples):
        if clear(x):
            run.append(x)
        elif run:
            windows.append(run)
            run = []
    if run:
        windows.append(run)
    if not windows:
        return _Scan(None, samples, [], step)

    for run in windows:
        x = max(run, key=rank)
        h = coarse / 2.0
        while True:
            x = max((x, sample(x - h), sample(x + h)), key=rank)
            if h <= resolution + 1e-9:
                break
            h /= 2.0
    return _Scan(max((x for x in samples if clear(x)), key=rank), samples, windows, step)


@dataclass
class Phase:
    """A run of waypoints sharing one motion type and one gun state.

    ``kind`` is internal bookkeeping for the run log; it is not serialised, because the
    consumer's schema has no member for it.
    """
    kind: str                       # weld | freespace | traverse
    motion: str                     # PTP | LIN
    states: list[np.ndarray]
    gun_opening_mm: float = 0.0
    # True where the gun is deliberately up against a panel -- the weld itself and the
    # linear moves on and off it. Freespace transits are not meant to touch anything.
    contact_allowed: bool = False


@dataclass
class Segment:
    source: str
    target: str
    phases: list[Phase] = field(default_factory=list)
    error: str | None = None
    # The same motion with each freespace transit as the sampling planner returned it,
    # before shortcutting and reduction. The linear phases are shared with ``phases``,
    # since nothing optimises those. Only populated when it is asked for.
    raw_phases: list[Phase] = field(default_factory=list)


# How far apart two attempts' seeds are kept.  An attempt seeds both randomised passes of
# every leg it refines, so the stride has to clear the leg count of any segment by a wide
# margin, or attempt 1 of leg 2 would be attempt 2 of leg 1 and the second attempt would
# repeat the first's draws on a leg it had already done.
_ATTEMPT_SEED_STRIDE = 1_000


@dataclass
class _Pending:
    """One searched segment, waiting for the refinement that was deferred off it.

    Everything ``_assemble`` needs and nothing it does not.  ``legs`` is what the search
    returned -- a list of ``(runs, opening)``, one per leg of the transit, a detour having
    three where a direct transit has one -- and it is the only part a refinement replaces.
    The phases built before the search (the weld the segment departs from) travel with it
    because they are already in ``phases`` and the refinement does not touch them.
    """
    a: Locator
    b: Locator
    final: bool
    qa: np.ndarray
    qb: np.ndarray
    legs: list
    raw_legs: list | None
    phases: list
    raw_phases: list
    weld_phase: "Phase | None"


# Headroom past the clearance a locator has to meet, so the report can distinguish a pose
# that just scrapes past from one with room around it.  Without it the query stops at the
# threshold and every success reads the same.
CLEARANCE_REPORT_HEADROOM_MM = 25.0

# How far past --near-panel-mm the clearance query has to see.  A reading at the probe means
# nothing was found within it, so a probe no wider than the band cannot tell a state inside
# the band from one far outside it.
#
# An epsilon, and 25 mm until it was looked at.  What the width has to do is make a state
# standing exactly at the threshold read its real distance instead of saturating, which
# any epsilon does; the reading itself is thrown away by both callers, who keep only the
# comparison.  25 mm therefore bought nothing and cost the difference between a 145 mm
# probe and a 120 mm one, 180 ms a query against 153, measured on Path 4's cell.  It
# must stay equal to ``PROBE_EPSILON_MM`` so that the manager this sizes and the one
# ``--linear-introduce-mm``'s own threshold asks for are the same object rather than two
# clones a thousandth of a millimetre apart.
NEAR_PANEL_HEADROOM_MM = PROBE_EPSILON_MM


class ToolpathPlanner:
    def __init__(self, cell: Cell, man: Manifest, *,
                 ompl: OmplBudget | None = None,
                 cartesian: CartesianBudget | None = None,
                 joint: JointBudget | None = None,
                 fallback_runs: int = 0, relocate: Relocation | None = None,
                 segment_seconds: float = 0.0,
                 main_openings: int = 5, extra_openings: int = 0,
                 opening_round_mm: float = 5.0,
                 gun: GunPreference | None = None, retune_openings: int = 0,
                 fallback_mm: float = 100.0, fallback_step_mm: float = 40.0,
                 fallback_poses: int = 2,
                 segment_length: float = 0.02, check_step_deg: float = 3.0,
                 continuous_check: bool = False,
                 shortcut_seconds: float = 2.0, polish_seconds: float = 5.0,
                 near_panel_mm: float = 0.0, linear_speed_mm_s: float = 0.0,
                 linear_crossing_penalty_s: float = 0.0,
                 linear_introduce_mm: float = 0.0,
                 linear_reorient_deg: float = 0.0,
                 direct_clearance_mm: float = 0.0,
                 finish_attempts: int = DEFAULT_FINISH_ATTEMPTS,
                 weld_clearance_mm: float | None = None,
                 earned_weld_clearance: bool = True,
                 weld_clearance_slack_mm: float = 1.0,
                 stand_off_search: bool = True, stand_off_scan_mm: float = 0.5,
                 stand_off_resolution_mm: float = 0.05,
                 opening_search: bool = True, opening_scan_mm: float = 10.0,
                 opening_resolution_mm: float = 1.0,
                 export_dir: str | None = None,
                 treeview: bool = True, treeview_max_poses: int = 1500,
                 treeview_searches: int = 0, treeview_all: bool = False,
                 stand_off: bool = True,
                 recut_hulls: bool = True, recut_attempts: int = 3,
                 recut_floor_mm: float = 2.0,
                 keep_unrefined: bool = False, refine_attempts: int = 1, log=print):
        self.cell = cell
        self.man = man
        self.log = log
        self.ompl = ompl or OmplBudget()
        # Only ever reached when the sampling planner's first phase came back empty, and
        # only where the near-panel band is in force.  A cell whose transits solve never
        # pays for it.
        self.cartesian = cartesian
        # Set, the sampling planner's slot is run by ``weldpath.jointtree`` instead of
        # OMPL -- ``--joint-tree``.  It replaces that planner rather than joining the
        # candidate set: the two answer the same question over the same state space, so
        # running both would spend one budget twice.  The Cartesian tree is untouched and
        # still ranked against whatever this returns.
        self.joint = joint
        self.fallback_runs = fallback_runs
        # Wall clock for one segment's search.  Every budget below it bounds a part of the
        # search and they multiply, so this is what bounds a segment that has no route at
        # all: past it the search stops and the segment is reported as one that found
        # none, which the run loop already knows how to carry on from.  See Deadline.
        self.segment_seconds = segment_seconds
        # How many gun openings a transit is planned over: the rotation phase one deals
        # its runs round, the reserve phase two walks afterwards, and the multiple the
        # values found by bisection are rounded to.  See planning._opening_lists.
        self.main_openings = main_openings
        self.extra_openings = extra_openings
        self.opening_round_mm = opening_round_mm
        # What an opening costs, and how many the finished leg is re-priced at once the
        # searching is done.  The first is a weight on every candidate's score; the second
        # is a pass of its own, after all the others.  See penalty.GunPreference and
        # planning._retune_opening.
        self.gun = gun or GunPreference(1.0)
        self.retune_openings = max(0, int(retune_openings))
        # The trials run before the route is polished, so they are the one pass that can
        # change what a leg is flown at as well as where it goes.  The grid comes from the
        # same flag every opening the program chooses lands on, this being one of them.
        self.stand_off = StandOff(enabled=bool(stand_off),
                                  round_mm=float(opening_round_mm))
        # How far the shortcut and polish passes displace a waypoint when they try
        # relocating one, and how the distance is drawn between those bounds.
        self.relocate = relocate or Relocation()
        self.segment_length = segment_length
        self.continuous_check = bool(continuous_check)
        self.check_step = np.deg2rad(check_step_deg)
        self.shortcut_seconds = shortcut_seconds
        self.polish_seconds = polish_seconds
        # Stretches of a transit that run this close to a panel or to tooling come out as
        # linear motion instead of joint motion.  The band is the whole of that decision:
        # it is asked of each move, and no leg has to qualify before its moves may be
        # linear.  The clearance query has to see past the band, not just to it: a reading
        # at the probe means nothing was found, so a probe equal to the band reads every
        # state outside it as sitting on its edge.
        self.zone = LinearZone(near_mm=near_panel_mm,
                               linear_speed_mm_s=linear_speed_mm_s,
                               crossing_penalty_s=linear_crossing_penalty_s,
                               introduce_mm=linear_introduce_mm,
                               reorient_deg=linear_reorient_deg)
        # How much air the straight move between two waypoints has to keep before it is
        # taken in preference to searching.  A collision check answers whether the move
        # touches anything, not whether it is a move anybody would choose, and the two
        # part company on a transit that slides along a panel: clear at the margin, and
        # the one shape of route the searches would never have proposed.  0 leaves the
        # collision check as the whole of the test, which is what it was.
        self.direct_clearance_mm = max(0.0, float(direct_clearance_mm))
        # How many candidate routes a transit may offer to the finishing passes before it
        # is given up on.  At least one, that being the transit itself rather than a
        # retry: 0 would mean a transit that searches and then finishes nothing.
        self.finish_attempts = max(1, int(finish_attempts))
        # Every locator reports its measured clearance against the one it has to meet,
        # placed or not, so the query has to see past the larger threshold with room to
        # spare.  A probe that stops at the threshold can only ever answer "at least the
        # requirement", which is the half of the question already known.
        report_probe = max(cell.obstacle_clearance / man.scale,
                           weld_clearance_mm or 0.0) + CLEARANCE_REPORT_HEADROOM_MM
        # ``--linear-introduce-mm`` is read by the same at-or-under test as the band, so
        # the query has to see past whichever of the two is the wider.  Past, not to: a
        # reading at the probe is "nothing found", and a state exactly at the limit would
        # otherwise be indistinguishable from one a metre out.
        wanted = max(max(near_panel_mm, self.zone.reach_mm) + NEAR_PANEL_HEADROOM_MM
                     if self.zone.enabled else 0.0,
                     report_probe,
                     # Read by the same at-or-under test, and for the same reason it has
                     # to be seen past: a floor at the probe is one every state meets by
                     # the query running out of range.
                     (self.direct_clearance_mm + NEAR_PANEL_HEADROOM_MM
                      if self.direct_clearance_mm > 0.0 else 0.0))
        # Kept: a re-cut replaces the cell, and the new one has to be asked for the same
        # reach.  See _adopt.
        self._probe_mm = wanted
        if wanted > 0.0:
            cell.require_proximity(wanted, log=log)
        # A hull that refuses an input waypoint is re-cut finer where it stands, where the
        # raw CAD says it is over-reporting; see _recut_blocking_hulls.
        self.recut_hulls = bool(recut_hulls)
        self.recut_attempts = max(0, int(recut_attempts))
        self.recut_floor_mm = max(0.0, float(recut_floor_mm))
        self._recuts = 0
        # Filled by _diagnose, read by the re-cut pass once every locator has been tried.
        self.blocks: list[_Blocked] = []
        # Set when --export-collision-geometry is on: a pose that cannot be placed then
        # also writes the two links that blocked it, as they sat when it was rejected.
        self.export_dir = export_dir
        # A segment that fails writes what its searches reached -- the Cartesian and joint
        # trees -- into the study directory, as something that can be opened and looked
        # at.  See treeview; the cap is on how many nodes get a baked robot pose, those
        # being most of the file.  ``treeview_all`` writes the same for a segment whose
        # search succeeded, and turns the view on by itself.
        self.treeview_all = bool(treeview_all)
        self.treeview = bool(treeview) or self.treeview_all
        self.treeview_max_poses = max(0, int(treeview_max_poses))
        self.treeview_searches = max(0, int(treeview_searches))
        self.keep_unrefined = keep_unrefined
        # How many times each segment's refinement is run once every segment has been
        # searched; the quickest result is kept.  See ``_refine_pending``.
        self.refine_attempts = max(1, int(refine_attempts))
        # None means "no separate weld rule", i.e. the cell's own clearance throughout.
        self.weld_clearance = (None if weld_clearance_mm is None
                               else weld_clearance_mm * man.scale)
        # The weld clearance a transit is planned at is read off its own weld poses rather
        # than taken flat, the shift having already bought air the margin never looked at.
        # See _earned_weld_clearance; the slack is how far under the reading it sits.
        self.earned_weld_clearance = bool(earned_weld_clearance)
        self.weld_clearance_slack_mm = max(0.0, float(weld_clearance_slack_mm))
        # A weld blocked at its shifted pose searches the shorter stand-offs back towards the
        # imported one; see _search_stand_off.
        if stand_off_scan_mm <= 0.0 or stand_off_resolution_mm <= 0.0:
            raise ValueError("the stand-off scan spacing and resolution must be positive")
        self.stand_off_search = bool(stand_off_search)
        self.stand_off_scan_mm = float(stand_off_scan_mm)
        self.stand_off_resolution_mm = float(stand_off_resolution_mm)
        # A weld that declares no gun opening, or whose declared one places nowhere at all,
        # has one searched for over the gun's travel; see _search_opening.
        if opening_scan_mm <= 0.0 or opening_resolution_mm <= 0.0:
            raise ValueError("the gun-opening scan spacing and resolution must be positive")
        self.opening_search = bool(opening_search)
        self.opening_scan_mm = float(opening_scan_mm)
        self.opening_resolution_mm = float(opening_resolution_mm)
        self.start_q = man.start_q(cell.joint_names)
        # Gun opening each locator turned out to be reachable at, filled in by run().
        self.openings: dict[str, float] = {}
        # Vias the refinement may move but not delete; see manifest.flexible_locators.
        self.flexible, self._flexible_ignored = flexible_locators(man)
        # The fixed locator either side of each flexible via, which the margins it is
        # placed, searched and refined to are read from -- see _span_clearance.  Never
        # missing for a flexible via: the first and last locators are always fixed.
        self._fixed_before, self._fixed_after = _fixed_neighbours(man.locators,
                                                                  self.flexible)
        # No path search: see _given_pair.
        self.refine_only = bool(man.refine_only)
        # Locators taught a configuration, and what holding each to it means -- or, as a
        # string, why it cannot be, which fails it at placement.  See _solve.
        self.arm: ArmBranches | None = None
        self.taught: dict[str, Taught | str] = {}
        configured = [loc for loc in man.locators if loc.configuration is not None]
        if configured:
            try:
                self.arm = ArmBranches(cell, man)
            except ValueError as exc:
                for loc in configured:
                    self.taught[loc.name] = f"its configuration cannot be read: {exc}"
            else:
                for loc in configured:
                    try:
                        self.taught[loc.name] = taught_configuration(
                            loc, self.arm, cell, cell.joint_names)
                    except ValueError as exc:
                        self.taught[loc.name] = str(exc)
        # How far each flexible via ended up from where it was placed, in mm and degrees,
        # filled in by _refine_pending for the ones that moved.
        self.flexible_moves: dict[str, tuple[float, float]] = {}
        # Poses to route a difficult transit through are searched for per transit and only
        # when one is needed; see weldpath.fallback and _fallback_for.
        self._fallback_args = dict(fallback_mm=fallback_mm, step_mm=fallback_step_mm,
                                   max_poses=fallback_poses)
        self.fallback = FallbackFinder(cell, man, log=self.log, **self._fallback_args)

    def _adopt(self, cell: Cell) -> None:
        """Take a rebuilt cell in place of the current one.

        Everything the planner asked of the old cell has to be asked again: the clearance
        manager is built per cell, and the fallback finder holds one.  The cell's own
        settings travel with it, ``build`` applying them itself rather than leaving them to
        be assigned afterwards -- which is exactly what a rebuild would have dropped.
        """
        self.cell = cell
        if self._probe_mm > 0.0:
            cell.require_proximity(self._probe_mm, log=self.log)
        self.fallback = FallbackFinder(cell, self.man, log=self.log,
                                       **self._fallback_args)

    def _fallback_for(self, a: Locator, b: Locator, qa: np.ndarray, qb: np.ndarray):
        """A callable giving this transit one fallback pose per end, run only if asked.

        Handed to ``plan_freespace`` rather than a list because the search costs real time
        -- each end walks out of its locator solving inverse kinematics at every step it
        takes -- and most transits solve at the first gun opening and never reach for a
        detour.  The planner calls this once, after every opening has failed directly.

        What comes back is in route order: the start locator's own fallback, then the end
        locator's.  The planner reads each for its configuration and for which end it
        belongs to, that being what tells an extraction from a traverse, and knows nothing
        else about how either was found.

        This replaces taking the study's first via and routing everything through it.  That
        was one pose for the whole run, chosen without reference to either end of the move
        it was rescuing or to how much room there was around it; it was only ever a guess
        that a pose the path already visited would be a clear one.
        """
        def find() -> list:
            return self.fallback.pair(qa, qb, a.pose_world, b.pose_world)
        return find

    def _span_clearance(self, a: Locator, b: Locator, anchors: dict | None = None,
                        quiet: bool = False):
        """Clearance context for the stretch from ``a`` to ``b``, read off its fixed ends.

        A flexible via is not an end of anything: it is a hint about where a transit
        between two fixed locators should go, and the refinement treats it as one.  So
        everything that touches one -- placing it, searching a segment to or from it,
        refining its group -- works to the margin of a transit between the fixed locators
        either side, :meth:`_clearance_for` of those.  ``a`` and ``b`` stand for
        themselves where they are fixed, so with no flexible vias this is exactly
        :meth:`_clearance_for` of the two.

        **Why it matters.**  A path this program wrote, read back with its vias marked
        flexible, has vias that were only ever held to the weld's earned margin, on the
        transit to or from a weld.  Judged as vias, against the cell's own
        ``--obstacle-clearance-mm``, they refused to place and failed both segments beside
        them; and a segment searched to the cell's figure could not end on one, nor be
        refined in a group that works to another.
        """
        start = self._fixed_before.get(a.name, a)
        end = self._fixed_after.get(b.name, b)
        return self._clearance_for(start, end, anchors=anchors, quiet=quiet)

    def _clearance_for(self, *locators: Locator, anchors: dict | None = None,
                       quiet: bool = False):
        """Clearance context for work that touches these locators.

        A move with a weld at either end is governed by the weld clearance: the gun has to
        be able to reach the panel it is welding, while a transit between two ordinary
        vias has no reason to be that permissive.

        **That permission is granted to the whole block, which for a transit is the whole
        route**, and the margin is therefore the one number the planners, the refinement
        passes and this cell's own sweep all work to.  It is **earned from the leg's own
        weld poses** where the anchors are in hand -- see :meth:`_earned_weld_clearance`.
        Placement still gets the declared figure flat, there being nothing measured yet to
        derive one from.

        There used to be a second rule over the top of it.  ``--scoped-weld-clearance``
        confined the permission to within a radius of each weld and had
        ``Cell.in_collision`` take it back beyond that, which meant the searches were
        handed one margin and judged against another: a route legal to the planner was
        refused here at a sample, with nothing stepped over.  Measured on Path 1's
        ``via114 -> 73050-01-R_2t``, 3095 states and five whole routes were refused that
        way in one segment, every refusal naming the scope.  What it was guarding against
        is not what the routes do -- the leg that shipped reads 120 mm, 52.6 mm and then
        2.7 mm at the weld itself, so the only near-panel point on it is the weld -- and
        what does the guarding now is the margin, which the planners can see.
        """
        welds = [l for l in locators if l.is_weld]
        if self.weld_clearance is None or not welds:
            return self.cell.clearance(self.cell.obstacle_clearance)
        if anchors is None:
            return self.cell.clearance(self.weld_clearance)
        return self.cell.clearance(
            self._earned_weld_clearance(locators, welds, anchors, quiet=quiet))

    def _earned_weld_clearance(self, locators, welds, anchors, quiet: bool = False) -> float:
        """The margin this leg's own weld poses have earned, in scene units.

        ``--weld-shift-mm`` backs every weld locator off its panel before planning and the
        imported pose is restored for export, so the pose the robot is actually placed at
        has real air around it -- measured over ten studies' logs, 37 weld placements read
        4.3 to 5.6 mm at the 5 mm shift, median 5.2.  **Nothing was reading that figure.**
        The margin handed to the planners was ``--weld-clearance-mm`` flat, 0 mm by
        default, and 0 only ever had to be loose enough for the weld pose itself to place.
        So the searches were told the whole transit could graze a panel, explored a region
        that wide, and had the result taken back afterwards by the scoped relaxation --
        which lived on ``Cell.in_collision`` in Python, where the planners could not see it.
        One Path 3 segment refused 3698 states that way: every one is search effort spent
        inside a region the cell was never going to accept.  That rule is gone and this is
        what stands in its place -- the planners are handed this margin and judged against
        it, and nothing in Python refuses a state they were told was legal.

        This closes that gap from the generous side.  The margin becomes the tightest
        reading at this leg's own weld poses, less ``--weld-clearance-slack-mm``, clamped
        into ``[--weld-clearance-mm, --obstacle-clearance-mm]``.  Both halves of the clamp
        matter: it can never be looser than the declared weld clearance, and never
        stricter than an ordinary transit's margin, so this can only ever move the figure
        *towards* the cell's own and never past it.

        **Measured at the openings this leg will be flown at, and at every weld pose for
        each of them.**  The gun is a state variable the anchor does not carry -- an anchor
        is robot joints and the opening is applied over the top -- so the same pose reads
        differently as the tip swings, and the leg holds one opening across *both* of its
        ends at a time.  Taking each weld's reading at its own opening alone would set the
        margin from a geometry the leg is never in.  The rest of the rotation is left out
        deliberately: a wider opening that reads tighter at an endpoint is screened out of
        the rotation by the endpoint check that already exists, which is the right answer
        for it, where folding it in here would tighten every leg to its worst opening.

        **An opening at which a weld pose reads through the part is skipped, and until it
        was this derivation never once engaged.**  It is the same exclusion read from the
        other end: ``_opening_lists`` screens such an opening out of the rotation, so the
        leg is never flown at it, and a reading taken there measures penetration rather
        than air.  Nothing guarded against it -- a penetration is a finite negative
        number, so it won the minimum outright and the clamp pulled the margin back to the
        declared floor.
        Measured on Path 1's ``via114 -> 73050-01-R_2t``: ``via114`` is placed with the gun
        shut, the weld pose is 6.4 mm *inside* ``Assy_ST200_RH`` at that opening and reads
        +2.7 mm at its own 25 mm, so the leg earned 0 mm where it should have earned 1.7 --
        and the log line below, which only prints when the margin beats the declared
        figure, had never appeared in a run of any study.

        What it cannot do is make a guarantee.  The reading is at the endpoints, and a
        transit's tight spot is often neither of them -- a weld's 5 mm is usually the
        electrode against the panel it welds, while a pinch halfway along is the gun's
        throat against tooling beside it.  A leg whose only route ran under this fails or
        detours instead.  What bounds that is the clamp: never stricter than an ordinary
        transit's margin, which is what every leg with no weld on it already flies to.
        """
        flat = self.weld_clearance
        if not self.earned_weld_clearance:
            return flat
        ceiling = self.cell.obstacle_clearance
        if ceiling <= flat:
            # The weld rule is already no looser than the cell's own, so there is nothing
            # to earn and no band to narrow.
            return flat
        # The leg's own preferred openings, which is what ``_transit_openings`` offers
        # first and what ``_plan_pair`` leaves the gun holding at either end.
        openings = sorted({self._leave_opening(locators[0]),
                           self._arrive_opening(locators[-1])})
        worst: float | None = None
        read_at: list[float] = []
        for loc in welds:
            q = anchors.get(loc.name)
            if q is None:
                continue
            for opening in openings:
                with self.cell.gun_opening(opening):
                    got = self.cell.clearance_mm(q)
                # A reading at or under zero is the tip through the part: a geometry the
                # leg cannot be flown in, and not a measurement of the air this pose has.
                # Asked as a penetration rather than as ``in_collision`` on purpose -- a
                # collision test answers against whatever margin happens to be in force,
                # and at the cell's own 5 mm that would reject the weld's own opening too,
                # which reads +2.7 mm on Path 1 and is exactly the figure wanted here.
                if not np.isfinite(got) or got <= 0.0:
                    continue
                if opening not in read_at:
                    read_at.append(opening)
                worst = got if worst is None else min(worst, got)
        if worst is None:
            return flat
        earned = (worst - self.weld_clearance_slack_mm) * self.man.scale
        margin = min(ceiling, max(flat, earned))
        if margin > flat and not quiet:
            # Only the openings that contributed a reading, the others having been
            # skipped as penetrations -- naming one the leg cannot be flown at would
            # misreport where the figure came from.
            shown = ", ".join(f"{o:g}" for o in sorted(read_at))
            skipped = len(openings) - len(read_at)
            capped = " (the cell's own)" if margin >= ceiling else ""
            self.log(f"    planning this transit at {margin / self.man.scale:.1f} mm "
                     f"rather than the {flat / self.man.scale:.1f} mm the weld rule "
                     f"declares{capped}: the tightest weld pose reads {worst:.1f} mm with "
                     f"the gun at {shown} mm, less {self.weld_clearance_slack_mm:g} mm of "
                     f"slack"
                     + (f" ({skipped} opening{'' if skipped == 1 else 's'} skipped, the "
                        f"tip through the part there)" if skipped else ""))
        return margin

    def _report_clearance(self, loc: Locator, q: np.ndarray | None,
                          opening: float, placed: bool) -> None:
        """State the clearance the pose actually has beside the one it has to meet.

        Printed for every locator on the first pass whether it was placed or not, because
        the two cases raise the same question and neither answered it before.  A weld that
        was placed with 0.3 mm to spare is a weld the next change to the geometry will
        break, and nothing said so; a weld that was rejected by 30 mm is a different
        problem from one rejected by 0.3, and the blocking pair alone does not separate
        them.  Call inside the clearance and gun-opening context, so the requirement read
        here is the one the solve was actually held to.
        """
        required = self.cell.obstacle_clearance / self.man.scale
        verdict = "placed" if placed else "rejected"
        if q is None:
            self.log(f"    '{loc.name}' at {opening:g} mm: no pose to measure "
                     f"({required:+.1f} mm required) -- {verdict}")
            return
        got = self.cell.clearance_mm(q)
        probe = self.cell.probe_mm
        if not np.isfinite(got):
            shown = "unmeasured"
        elif probe > 0.0 and got >= probe:
            shown = f"beyond {probe:+.1f} mm"     # the query ran out of range, not a reading
        else:
            shown = f"{got:+.1f} mm"
        self.log(f"    '{loc.name}' at {opening:g} mm: clearance {shown} against "
                 f"{required:+.1f} mm required -- {verdict}")

    # -- per-locator anchor states ------------------------------------------
    def _locator_openings(self, loc: Locator) -> list[float]:
        """Gun openings worth trying when reaching this locator, most preferred first.

        A weld's declared opening is process data: the gun has to be where the weld
        schedule says, so a wider one is not offered here as an alternative to it.  What
        happens when it does not place is ``_search_opening``, which runs only after this
        list is exhausted -- so the schedule is still what is tried first and what ships
        wherever it works.  An empty list is a weld that declares nothing at all, where
        there is no schedule to honour and the search is the primary path rather than a
        fallback.

        An ordinary via carries no such requirement -- it declares nothing and is planned
        closed by default -- so if the tip fouls something there, opening or closing it is
        a legitimate way through and is tried straight away.

        The two it invents are on the ``--gun-opening-round-mm`` grid.  They were the raw
        joint limit and half of it, and a via placed at either shipped that number in its
        waypoints -- 164.158939 mm and 82.079469 mm on this cell, neither of them something
        anybody can set the gun to.
        """
        if not self.cell.gun_joint_name:
            return [0.0]
        if loc.is_weld:
            return [] if loc.gun_opening_arrive is None else [float(loc.gun_opening_arrive)]
        widest = self.man.gun_opening_max
        cap = opening_cap(widest, self.opening_round_mm)
        # Deduped for the same reason a transit's list is: a gun with no travel to speak of
        # collapses all three of these onto zero, and solving the same pose three times
        # over means three identical failures, three diagnoses and three geometry exports
        # before the locator is given up on.
        return unique_openings(
            [0.0, cap, snap_opening(cap / 2.0, self.opening_round_mm, widest)], cap)

    def _diagnose(self, loc: Locator, seed: np.ndarray, tag: str = "",
                  opening: float = 0.0) -> str:
        """Why the pose was rejected.  Call inside the clearance and gun-opening context.

        Worth the extra solve: "no solution" and "solution rejected by the collision check"
        need completely different fixes -- a reachability problem against a geometry one --
        and a message that covers both sends the reader after the wrong one.  Naming the
        blocking pair and its depth turns a modelling artefact into something obvious,
        since convex hulls over-report contact badly on the C-shaped castings here.
        """
        q = self._solve(loc, loc.pose_world, seed, require_collision_free=False,
                        avoid_stop_band=False)
        # Measured off this pose rather than a third solve of its own: the collision-free
        # solve returned nothing to measure, and this is the same pose the pair below is
        # named from, so the two lines describe one state.
        self._report_clearance(loc, q, opening, placed=False)
        if q is None:
            if loc.name in self.taught:
                return ("no inverse-kinematics solution inside the joint limits in its "
                        "taught configuration")
            return "no inverse-kinematics solution inside the joint limits"
        hits = self.cell.contacts(q)
        if not hits:
            return "reachable, but the pose reads as in collision"
        (a, b), hit = min(hits.items(), key=lambda kv: kv[1].distance)
        worst, point = hit.distance, hit.point
        # Kept for the re-cut pass, which runs once every locator has been tried.  This is
        # the one place the blocking pair, the hull within each link and the pose are all
        # in hand at the same time.
        self.blocks.append(_Blocked(loc.name, float(opening), (a, b), hit.hulls,
                                    float(worst), np.array(q, dtype=float),
                                    float(self.cell.obstacle_clearance)))
        more = f" (+{len(hits) - 1} more)" if len(hits) > 1 else ""
        # Where the contact sits, said in the frame the reader is looking at: the TCP's
        # own axes are the ones the approach and the lead-in are defined along, so "40 mm
        # behind and 12 mm off to the side" locates it on the gun without a viewer.
        local = self.cell.in_tcp_frame(q, point)
        self._export_blocked(q, (a, b), tag or loc.name)
        where = ("" if not np.all(np.isfinite(local)) else
                 f"; closest at ({local[0]:+.1f}, {local[1]:+.1f}, {local[2]:+.1f}) mm "
                 f"from the TCP, in the TCP's own axes")
        return (f"reachable, but {a} <-> {b} reads {worst / self.man.scale:+.1f} mm"
                f"{more} against a "
                f"{self.cell.obstacle_clearance / self.man.scale:+.1f} mm clearance{where}")

    def _export_blocked(self, q: np.ndarray, pair: tuple[str, str], tag: str) -> None:
        """Write the blocking geometry, if the run was asked for collision geometry.

        The state has to be pushed into the environment first: the contact test that found
        this pair went through the contact manager, which carries its own transforms, and
        the exporter reads the environment's.
        """
        if not self.export_dir:
            return
        from . import hullexport
        try:
            self.cell.sync_env(q)
            hullexport.export_pair(self.cell.env, self.man, self.export_dir, pair, tag,
                                   log=self.log)
        except Exception as exc:                # diagnostics must not mask the failure
            self.log(f"      could not write the blocking geometry: "
                     f"{type(exc).__name__}: {exc}")

    def _solve(self, loc: Locator, pose: np.ndarray, seed: np.ndarray,
               require_collision_free: bool = True,
               avoid_stop_band: bool = True) -> np.ndarray | None:
        """A joint state standing ``loc``'s robot at ``pose``, or None.

        The one inverse-kinematics call every placement goes through -- the locator's own
        pose, each stand-off and each gun opening tried, and the diagnosis of a refusal.

        A locator with no configuration is solved as it always was: nearest the seed and
        the start state, scattered seeds exposing the other branches.  **One taught a
        configuration is solved from its taught joint values alone**, with no scattered
        seeds, and the answer is kept only if it is in the configuration -- see
        :mod:`weldpath.configuration`.  A pose has one solution per configuration, so
        there is no other to fall back on: if that one is blocked the locator is, which is
        the study's to answer, and offering a different arm instead would be ignoring it.
        """
        held = self.taught.get(loc.name)
        if held is None:
            return self.cell.solve_pose(pose, [seed, self.start_q],
                                        require_collision_free=require_collision_free,
                                        avoid_stop_band=avoid_stop_band)
        if isinstance(held, str):
            return None
        q = self.cell.solve_pose(pose, [held.q], require_collision_free=require_collision_free,
                                 branch_seeds=0, avoid_stop_band=avoid_stop_band)
        if q is None or not held.holds(self.arm, self.cell, q):
            return None
        return q

    def _solve_locator(self, loc: Locator, seed: np.ndarray,
                       anchors: dict | None = None) -> tuple[np.ndarray, float]:
        """Joint solution for a locator, plus the gun opening it was reached at.

        Placed against :meth:`_span_clearance` of the locator alone: its own margin where
        it is fixed, and its group's where it is a flexible via.  ``anchors`` are the
        states placed so far, which a flexible via between welds earns its margin from;
        without them it gets the weld rule's declared figure, as a weld itself does.
        """
        held = self.taught.get(loc.name)
        if isinstance(held, str):
            raise PlanningError(f"cannot place the robot at locator '{loc.name}' in its "
                                f"taught configuration -- {held}")
        problems = []
        # Snapshot: an inner stand-off sweep replaces ``pose_world`` on success, and the
        # opening search has to start from the stand-off the study asked for rather than
        # from wherever a failed attempt left the pose.
        full_shift = np.array(loc.pose_world, dtype=float)
        for opening in self._locator_openings(loc):
            with self._span_clearance(loc, loc, anchors, quiet=True), \
                    self.cell.gun_opening(opening):
                q = self._solve(loc, loc.pose_world, seed)
                searched = ""
                if q is None and self.stand_off_search and loc.pose_world_import is not None:
                    q, searched = self._search_stand_off(loc, seed)
                if q is None:
                    # Diagnosed at the full shift: the search only replaces pose_world when
                    # it finds somewhere clear.
                    tag = f"{loc.name}_at_{opening:g}mm"
                    problems.append(f"at {opening:g} mm, "
                                    f"{self._diagnose(loc, seed, tag, opening)}{searched}")
                else:
                    self._report_clearance(loc, q, opening, placed=True)
            if q is not None:
                if self.cell.in_stop_band(q):
                    # Every solution found was inside it.  A locator is an endpoint the
                    # passes never move, so this one stands.
                    self.log(f"    ! '{loc.name}' has no solution outside the joint 5 "
                             f"stop band; placed at "
                             f"{np.rad2deg(q[STOP_BAND_JOINT]):.1f} deg")
                if opening:
                    self.log(f"    '{loc.name}' needs the gun at {opening:g} mm to be "
                             f"reachable")
                return q, opening
        # A weld that declares no opening, or whose declared one places nowhere at all,
        # is what _search_opening is for.  Reached only once the declared opening has been
        # tried at every stand-off, so the schedule is honoured wherever it can be.
        if (loc.is_weld and self.opening_search and self.cell.gun_joint_name
                and self.man.gun_opening_max > 0.0):
            loc.pose_world = np.array(full_shift, dtype=float)
            with self._span_clearance(loc, loc, anchors, quiet=True):
                q, opening, note = self._search_opening(loc, seed)
                if q is not None:
                    self._report_clearance(loc, q, opening, placed=True)
            if q is not None:
                if self.cell.in_stop_band(q):
                    self.log(f"    ! '{loc.name}' has no solution outside the joint 5 "
                             f"stop band; placed at "
                             f"{np.rad2deg(q[STOP_BAND_JOINT]):.1f} deg")
                return q, opening
            problems.append(f"no gun opening reaches it{note}")

        detail = ("; ".join(problems)
                  or "it declares no gun opening and --weld-opening-search is off")
        hint = ("" if "reachable, but" not in detail else
                (". Hulls over-report contact on concave parts; the blocking hull is "
                 "measured against the raw geometry and re-cut finer once every locator "
                 "has been tried" if self.recut_hulls else
                 ". Hulls over-report contact on concave parts: check the pair against "
                 "the raw geometry before trusting it, and see --recut-blocking-hulls "
                 "and --hull-cell-mm"))
        raise PlanningError(f"cannot place the robot at locator '{loc.name}' -- "
                            f"{detail}{hint}")

    def _search_stand_off(self, loc: Locator, seed: np.ndarray
                          ) -> tuple[np.ndarray | None, str]:
        """Find a shorter stand-off for a weld the full ``--weld-shift-mm`` could not place.

        Candidates lie on the line the shift moved the weld along, from the imported pose (0)
        to the full shift, orientation unchanged.  The one kept is the clear pose reading the
        most clearance, ties going to the larger stand-off.  On success ``loc.pose_world`` is
        replaced, so the transits, the fallback search and the endpoint check all read the
        pose that was actually placed; the imported pose is left alone.

        The sweep is :func:`_scan_for_clear`, which the gun-opening search runs too.  Why it
        is a scan with gap splitting rather than a bisection is argued there, and holds for
        the same reason on both axes.

        Returns the state, or None and a note for the failure message.  Call inside the
        clearance and gun-opening context the locator is being solved in.
        """
        imported = np.asarray(loc.pose_world_import, dtype=float)
        offset = np.asarray(loc.pose_world, dtype=float)[:3, 3] - imported[:3, 3]
        span = float(np.linalg.norm(offset))
        if span <= 0.0:
            return None, ""
        # Signed as --weld-shift-mm is, along the locator's own z.
        sign = 1.0 if float(offset @ imported[:3, 2]) >= 0.0 else -1.0

        def pose_at(d: float) -> np.ndarray:
            P = imported.copy()
            P[:3, 3] += offset * (d / span)
            return P

        def measure(d: float):
            q = self._solve(loc, pose_at(d), seed)
            return q, (-np.inf if q is None else self.cell.clearance_mm(q))

        # The full shift has just failed, so it bounds the sweep without being solved again.
        found = _scan_for_clear(0.0, span, scan=self.stand_off_scan_mm,
                                resolution=self.stand_off_resolution_mm, measure=measure,
                                known={round(span, 9): (None, -np.inf)})
        if found.best is None:
            return None, (f"; no shorter stand-off is clear either ({found.tried - 1} tried "
                          f"between 0 and {sign * span:+g} mm, {found.spacing:.3g} mm apart)")
        self.log(f"    '{loc.name}' is blocked at the full {sign * span:+g} mm stand-off; "
                 f"clear at {found.describe(sign, plus=True)} mm ({found.tried - 1} tried), "
                 f"standing off {sign * found.best:+.2f} mm")
        loc.pose_world = pose_at(found.best)
        return found.samples[found.best][0], ""

    def _search_opening(self, loc: Locator, seed: np.ndarray
                        ) -> tuple[np.ndarray | None, float, str]:
        """The gun opening to reach this weld at, where the declared one will not do.

        Two cases arrive here and they are the same question.  A weld the study gave no
        opening for, where there is nothing to honour and something has to be chosen; and a
        weld whose declared opening places the robot nowhere at all, neither at the
        stand-off it asked for nor at any shorter one.  Both ask "which openings is this
        pose reachable at", and it is asked the way the stand-off asks its own question,
        through :func:`_scan_for_clear`.

        **The two axes are searched in order, not as one grid, and the order is the point.**
        A stand-off is a planning device: ``_restore_weld_poses`` puts the waypoint back on
        the imported pose before anything is written, so deviating along it costs nothing
        anyone downstream can see.  An opening is process data that ships.  So the declared
        opening at the declared stand-off is still tried first and still ships wherever it
        works -- which is exactly what happened before this existed -- and only once no
        opening works at the stand-off already settled on is the pose allowed to move as
        well.  Searched as one grid, an opening reading a millimetre more clearance could
        displace the study's own choice, which is not a trade anyone asked for.

        Only the arrival opening is searched.  The departure one describes the *transit out
        of* the weld rather than anything geometric here -- see ``_leave_opening`` -- and is
        settled by that transit's own search.

        Returns the state, the opening it was reached at, and a note for the failure message.
        """
        widest = float(self.man.gun_opening_max)
        declared = loc.gun_opening_arrive

        def measure(o: float):
            with self.cell.gun_opening(o):
                q = self._solve(loc, loc.pose_world, seed)
                return q, (-np.inf if q is None else self.cell.clearance_mm(q))

        found = _scan_for_clear(0.0, widest, scan=self.opening_scan_mm,
                                resolution=self.opening_resolution_mm, measure=measure)
        if found.best is not None:
            best, state = found.best, found.samples[found.best][0]
            # The sweep's grid is `widest` divided into cells and then halved down to the
            # resolution, so what it returns is never a round number.  Snapped onto the
            # flag's grid -- and *re-solved* there, never merely relabelled: the state and
            # the clearance were measured at `best`, and returning a different opening
            # beside them would be claiming a pose nothing checked.  A snap that does not
            # place the robot keeps the exact value, which is a real opening that works
            # over a tidy one that does not.
            snapped = snap_opening(best, self.opening_round_mm, widest)
            if abs(snapped - best) > 1e-9:
                at_snap, _ = measure(snapped)
                if at_snap is not None:
                    best, state = snapped, at_snap
                else:
                    self.log(f"      '{loc.name}' does not place at {snapped:g} mm, so "
                             f"the opening is kept at the {best:g} mm the sweep found")
            why = ("declares no gun opening" if declared is None else
                   f"cannot be placed at the {declared:g} mm the study asks for")
            # Flagged where it overrides the study, plain where it fills in a blank.
            mark = "" if declared is None else "! "
            self.log(f"    {mark}'{loc.name}' {why}; clear at {found.describe()} mm "
                     f"({found.tried} tried), reaching it at {best:g} mm")
            return state, best, ""

        if not (self.stand_off_search and loc.pose_world_import is not None):
            return None, 0.0, (f"; and no opening between 0 and {widest:g} mm places it "
                               f"either ({found.tried} tried)")

        # Both wrong at once -- the tip through the panel *and* the throat in tooling, so
        # neither axis frees it alone.  One inner sweep of the stand-off per opening, on the
        # coarse grid only: each sample here is already a whole sweep of the other axis
        # rather than a single solve, so splitting this axis too would multiply the two.
        self.log(f"    '{loc.name}' is blocked at every gun opening at this stand-off; "
                 f"searching the stand-off at each of them")
        keep = np.array(loc.pose_world, dtype=float)
        cells = max(1, int(np.ceil(widest / self.opening_scan_mm - 1e-9)))
        pairs: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        for k in range(cells + 1):
            opening = min(widest, k * widest / cells)
            with self.cell.gun_opening(opening):
                q, _ = self._search_stand_off(loc, seed)
                if q is not None:
                    pairs.append((self.cell.clearance_mm(q), opening, q,
                                  np.array(loc.pose_world, dtype=float)))
            # Restored between trials: the inner sweep replaces the pose on success, and the
            # next opening has to be measured from the stand-off this weld started at.
            loc.pose_world = np.array(keep, dtype=float)
        if not pairs:
            return None, 0.0, (f"; and no combination of opening and stand-off places it "
                               f"either ({cells + 1} openings swept)")
        _, opening, q, pose = max(pairs, key=lambda t: (t[0], t[1]))
        loc.pose_world = pose
        self.log(f"    ! '{loc.name}' needed both: reaching it at {opening:g} mm with the "
                 f"pose moved off the full stand-off as well")
        return q, opening, ""

    def _leave_opening(self, loc: Locator) -> float:
        """Gun opening the study asks the robot to leave this locator holding.

        A preference rather than a commitment.  It seeds the transit's opening list, and
        what that transit is actually solved at is written back over the weld phase once
        it is -- see ``_plan_pair``.

        The two openings a weld declares describe the **transits either side of it**, not
        the squeeze: the squeeze is not modelled at all, the robot being stationary through
        the weld.  A study chains them, one weld's leave being the next weld's arrive
        (measured across Paths 2 and 3: every pair agrees), which is the same statement
        read from the two ends of one transit.  So this is not searched -- there is nothing
        geometric to search for.  What decides it is which opening that transit can be
        flown at, which is the transit search's question and not this one's.
        """
        if loc.is_weld:
            return 0.0 if loc.gun_opening_leave is None else float(loc.gun_opening_leave)
        placed = self.openings.get(loc.name)
        return 0.0 if placed is None else float(placed)

    def _arrive_opening(self, loc: Locator) -> float:
        """Gun opening the robot must be holding as it reaches this locator.

        Read from what the locator was actually placed at rather than from what it
        declared.  A weld whose declared opening placed nowhere, or that declared none,
        has had one found for it, and it is that one every transit arriving here has to be
        holding -- the declared value is a pose the robot was never shown to reach.
        """
        placed = self.openings.get(loc.name)
        if placed is not None:
            return float(placed)
        return 0.0 if loc.gun_opening_arrive is None else float(loc.gun_opening_arrive)

    # -- main ----------------------------------------------------------------
    def run(self) -> list[Segment]:
        man = self.man
        locators = man.locators
        if len(locators) < 2:
            return []
        if self.refine_only:
            self.log("  refine only (planning.refine_only in the manifest): no path search; "
                     "each segment is the one move between its locators as given, and only "
                     "the routes through flexible vias are refined")
        for name, why in self._flexible_ignored:
            self.log(f"  '{name}' is marked flexible, but is held fixed: {why}")
        for loc in locators:
            held = self.taught.get(loc.name)
            if isinstance(held, Taught):
                self.log(f"  '{loc.name}' is held to its taught configuration: the "
                         f"{held.describe()} of the joint values the study solves it to")
                # Those values are meant to stand the robot on the locator.  Where they do
                # not, the study and this cell disagree about the robot or the location,
                # and a refusal to place it will be that rather than the geometry.
                at = self.cell.pose_mm(held.q)
                mm = float(np.linalg.norm(at[:3, 3] - loc.export_pose[:3, 3]))
                deg = float(np.rad2deg(rotation_angle(at, loc.export_pose)))
                if mm > TAUGHT_MISMATCH_MM or deg > TAUGHT_MISMATCH_DEG:
                    self.log(f"    ! its joint values put the tool {mm:.1f} mm and "
                             f"{deg:.1f} deg from the location, so they do not describe "
                             f"it: placing it in their configuration may find nothing")
            elif held is not None:
                self.log(f"  ! '{loc.name}' has a taught configuration it cannot be held "
                         f"to, so it will not be placed: {held}")
        if self.flexible:
            names = [loc.name for loc in locators if loc.name in self.flexible]
            self.log(f"  {len(names)} flexible via{'' if len(names) == 1 else 's'}, "
                     f"placed and searched to under the margin of the fixed locators either "
                     f"side, then free to move in the refinement: "
                     + ", ".join(names))

        anchors = self._place_locators()
        for attempt in range(self.recut_attempts):
            if len(anchors) == len(locators) or not self._recut_blocking_hulls():
                break
            self.log(f"  placing every locator again against the re-cut geometry "
                     f"({attempt + 2} of {self.recut_attempts + 1} attempts)")
            anchors = self._place_locators()
        self.fallback.announce()

        segments: list[Segment] = []
        pending: dict = {}
        pairs = list(zip(locators, locators[1:]))
        for index, (a, b) in enumerate(pairs):
            seg = Segment(a.name, b.name)
            self.log(f"  segment {a.name} -> {b.name} [{index + 1}/{len(pairs)}]")
            stagetrace.section(f"segment {a.name} -> {b.name} [{index + 1}/{len(pairs)}]")
            if self.treeview:
                treetrace.start(self.treeview_searches)
            # One clock for the segment's search, which is both what the search may spend
            # and what the segment is reported as taking.  Started out here rather than
            # inside _plan_pair so that everything the search does counts against it --
            # searching for a fallback pose included -- and so that a segment that never
            # reached a transit still reports a time.  The refinement is not on it: that
            # runs later, in _refine_pending, once every segment has been searched.
            deadline = Deadline(self.segment_seconds)
            spent = 0.0
            try:
                if a.name not in anchors:
                    raise PlanningError(f"no reachable joint solution for '{a.name}'")
                if b.name not in anchors:
                    raise PlanningError(f"no reachable joint solution for '{b.name}'")
                with self._span_clearance(a, b, anchors):
                    if self.refine_only:
                        before = pending.get(len(segments) - 1)
                        lead = (before.legs[-1][1] if before is not None and before.legs
                                and a.name in self.flexible else None)
                        pending[len(segments)] = self._given_pair(
                            a, b, anchors, final=index == len(pairs) - 1, lead=lead)
                    else:
                        pending[len(segments)] = self._plan_pair(
                            a, b, anchors, deadline, final=index == len(pairs) - 1)
                spent = deadline.spent
                if self.treeview_all:
                    # Now, while the trees are still held: ``finally`` lets them go, and
                    # keeping every segment's until the refinement had run would hold a
                    # whole study's searches at once.
                    self._write_view(a, b, anchors, None)
            except PlanningError as exc:
                # Read before the diagnostic view is written, that being a file write and
                # not search: a figure including it would read as the budget overrun.
                spent = deadline.spent
                seg.error = str(exc)
                self.log(f"    ! {exc}")
                self._write_view(a, b, anchors, str(exc))
            finally:
                treetrace.stop()
                self.log(f"    segment {a.name} -> {b.name} planned in {_took(spent)}")
            segments.append(seg)

        self._refine_pending(segments, pending, anchors)
        return segments

    def _refine_pending(self, segments: list[Segment], pending: dict, anchors) -> None:
        """Spend the refinement budgets, every segment's at once, now the searching is done.

        **Why this is a stage of its own.**  Refining a segment the moment it is searched
        is the one ordering that cannot use more than one thread: a search owns the cell's
        margins and its gun for the length of a segment -- ``_clearance_for`` wraps the
        whole of it and writes to the environment -- so nothing of another segment may run
        beside it.  A refinement owns none of that.  It takes a finished route and asks
        clearances of it, which is what :meth:`Cell.worker` makes safe for a thread.  So
        every segment is searched first, and the refinements, which by then have nothing
        left to interleave with, are run together.

        That is also the better parallel axis.  A study is a dozen segments and more; the
        work splits across them with nothing pinned and nothing merged, where splitting one
        route into stretches had to pin a waypoint at every cut and so changed which
        waypoints the pass was able to drop.

        ``--refine-attempts`` is how many times a segment is refined.  One by default, so
        the passes are spent exactly as they were; more runs the same segment from
        different seeds and keeps whichever came out quickest, the two randomised passes
        being hill climbs whose seed chooses the hill.  Every attempt is its own job in the
        one queue, so three segments at two attempts is six jobs over the threads rather
        than three that each wait their turn.

        A refinement that fails leaves the segment with the route it already had.  That
        route was finished and verified during the search -- the stop band cleared, the
        split made, the whole of it checked -- so it is shippable, and the passes that
        failed on it only ever had its speed to offer.  Failing the segment over them would
        throw away a working route to no end.

        **A job is a group of segments, not always one.**  The search runs from each
        locator to the next, but the refinement runs from one fixed locator to the next:
        segments meeting at a flexible via are one job, and their legs either side of it
        are refined as one route with the via kept in it -- see ``_refine_chain``, and
        ``_chains`` for when a join is left fixed after all.  With no flexible vias every
        group is one segment and this is what it always was, seeds included.  A group stops
        at a segment whose search failed, since a via beside one has a route to meet that
        does not exist yet.  A refinement that fails leaves the whole group with the routes
        it had, which all start and end on the vias as placed.

        A group is refined and checked to **one margin, that of a transit between its two
        fixed ends** -- ``_clearance_for`` of those alone.  The vias between them are hints
        about where to go rather than ends, so the stretch is the one transit it would be
        without them; and a group whose ends are welds would otherwise be refined to the
        weld's margin on one side of a via and an ordinary transit's on the other, at a
        point the via is free to cross.
        """
        plans = []
        for group in self._refine_groups(segments, pending):
            ps = [pending[index] for index in group]
            chains, held = self._chains(ps)
            for name, why in held:
                self.log(f"  flexible via '{name}' is held where it was placed: {why}")
            plans.append((group, ps, chains))
        # Refine only: a route is refined only where it runs through a flexible via, which
        # is a chain of more than one leg.  Everything else is the move the manifest gave,
        # and is assembled as it stands.
        refined = [g for g, (_group, _ps, chains) in enumerate(plans)
                   if not self.refine_only or any(len(c) > 1 for c in chains)]
        jobs = [(g, number) for g in refined
                for number in range(max(1, self.refine_attempts))]
        if self.refine_only:
            self.log(f"  refine only: refining the routes through a flexible via that can "
                     f"move, {len(refined)} of {len(plans)} between fixed locators; the "
                     f"rest stand as given, and there is no shortcut, which could only "
                     f"reshape a move between two locators")
        if not jobs:
            self._assemble_groups(segments, plans, jobs, [], anchors)
            return
        refining = sum(len(plans[g][0]) for g in refined)
        # This ran on one thread whenever the stage trace was on, which --write-log turns
        # on by default, so the refinement was in practice never parallel.  The trace is
        # one file with no locking and a stage is one write per waypoint, so two
        # refinements writing together split one route's table rather than merely
        # reordering blocks.  ``parallel.run`` now buffers the trace per attempt and
        # replays the buffers in submission order, as it already did for the log, so the
        # file a parallel run writes is the file a sequential one would have written.
        threads = parallel.threads(len(jobs))
        joined = (f" as {len(refined)} route{'' if len(refined) == 1 else 's'} between "
                  f"fixed locators" if len(refined) != refining else "")
        self.log(f"refining {refining} segment"
                 f"{'' if refining == 1 else 's'}{joined}: {len(jobs)} job"
                 f"{'' if len(jobs) == 1 else 's'} of up to "
                 f"{self.relocate.limits_note(self._shortcut_seconds(), self.polish_seconds)}"
                 + (f", {threads} at once" if threads > 1 else ""))
        # **Every job gets its own cell, and it is cloned here, under that segment's own
        # margins.**  A segment is planned inside ``_clearance_for``, which sets the
        # obstacle clearance the whole of it is judged to -- a weld at either end earns a
        # more permissive figure than a transit between two vias -- and that margin lives
        # on the *environment*, which every worker shares.  Two segments refining at once
        # under one environment would therefore be judged to whichever margin was set
        # last.  What makes it sound is that a worker's contact managers are clones: they
        # carry the margins in force when the clone was taken, and are never consulted
        # against the environment again.  So the clone is taken inside the context, one
        # per job, on this thread, and each refinement then runs to the margin its own
        # segment was planned to -- or, for a group, the one margin the group is refined
        # and checked to (see above).
        #
        # Taken even at one thread, so there is one path through here rather than two.
        views = []
        for g, _number in jobs:
            with self._group_clearance(plans[g][1], anchors):
                views.append(self.cell.worker())

        def attempt(g: int, number: int, view: Cell):
            _group, ps, chains = plans[g]

            def job(log):
                try:
                    return self._refine_group(view, ps, chains, number, log)
                except PlanningError as exc:
                    log(f"    ! {ps[0].a.name} -> {ps[-1].b.name} attempt {number + 1} "
                        f"could not be refined, so the route it had stands: {exc}")
                    return None

            return job

        done = parallel.run(
            [attempt(g, number, view) for (g, number), view in zip(jobs, views)],
            threads, self.log)
        self.cell.absorb(*views)
        self._assemble_groups(segments, plans, jobs, done, anchors)

    def _assemble_groups(self, segments: list[Segment], plans: list, jobs: list,
                         done: list, anchors) -> None:
        """Keep the quickest attempt per group and assemble every segment, in order.

        A group with no attempt in ``jobs`` -- one refine-only leaves alone, or one whose
        attempts all failed -- is assembled from the legs it was given.
        """
        best: dict = {}
        for (g, _number), got in zip(jobs, done):
            if got is not None and (g not in best or got[0] < best[g][0]):
                best[g] = got
        for g, (group, ps, _chains) in enumerate(plans):
            if g in best and self.refine_attempts > 1:
                costs = ", ".join(f"{got[0]:.2f}" for (i, _n), got in zip(jobs, done)
                                  if got is not None and i == g)
                self.log(f"  {ps[0].a.name} -> {ps[-1].b.name}: {costs} s over "
                         f"{self.refine_attempts} attempts, keeping the quickest")
            for s, (index, p) in enumerate(zip(group, ps)):
                seg = segments[index]
                legs = best[g][1][s] if g in best else p.legs
                try:
                    with self._group_clearance(ps, anchors):
                        seg.phases, seg.raw_phases = self._assemble(p, legs)
                except PlanningError as exc:
                    seg.error = str(exc)
                    self.log(f"  ! {seg.source} -> {seg.target}: {exc}")
                if s > 0 and g in best:
                    self._report_move(p.a, p.qa, legs)

    def _group_clearance(self, ps: list["_Pending"], anchors):
        """The clearance context a group is refined and assembled in: its fixed ends'.

        Through :meth:`_span_clearance`, because a group that a failed segment cut short
        can begin or end on a flexible via, and is still refined to the margin its
        segments were searched to.
        """
        return self._span_clearance(ps[0].a, ps[-1].b, anchors)

    def _refine_groups(self, segments: list[Segment], pending: dict) -> list[list[int]]:
        """Indices of the segments refined together, in order.

        A group runs from one fixed locator to the next: a segment joins the one before it
        where the locator between them is flexible.  A segment with nothing to refine --
        its search failed, so there is no route -- ends the group it would have joined, and
        the vias either side of it stay where they were placed.
        """
        groups: list[list[int]] = []
        for index, seg in enumerate(segments):
            p = pending.get(index)
            if p is None or not p.legs:
                continue
            if (groups and groups[-1][-1] == index - 1
                    and p.a.name in self.flexible):
                groups[-1].append(index)
            else:
                groups.append([index])
        return groups

    def _chains(self, ps: list["_Pending"]) -> tuple[list[list[tuple[int, int]]],
                                                     list[tuple[str, str]]]:
        """A group's legs, as the routes they are refined in: lists of ``(segment, leg)``.

        Legs follow one another through the group, a segment's last leg ending on the via
        its next begins on.  At a flexible via the two are one route, refined together
        with the via kept in it -- provided both are flown at the same gun opening.  Where
        the gun changes the robot stands still at the via while it does, so the via is an
        end of two legs at two openings, and moving it would mean re-checking each leg at
        its own: it is left fixed, and named, rather than moved under one opening's
        checks.  The same goes for legs that do not meet exactly there, which should not
        happen.

        Within a segment, legs are never joined: they are a detour's gun states, which
        change at the fallback pose between them.
        """
        chains: list[list[tuple[int, int]]] = []
        held: list[tuple[str, str]] = []
        for s, p in enumerate(ps):
            for leg in range(len(p.legs)):
                if s > 0 and leg == 0 and chains:
                    prev = chains[-1][-1]
                    runs_a, open_a = ps[prev[0]].legs[prev[1]]
                    runs_b, open_b = p.legs[0]
                    end, start = _flatten(runs_a), _flatten(runs_b)
                    meet = bool(end and start
                                and np.allclose(end[-1], start[0], atol=1e-9))
                    if meet and _same_opening(open_a, open_b):
                        chains[-1].append((s, 0))
                        continue
                    held.append((p.a.name, "the routes either side do not meet there"
                                 if not meet else
                                 f"the gun changes there, from {_mm(open_a)} to "
                                 f"{_mm(open_b)}"))
                chains.append([(s, leg)])
        return chains, held

    def _hold(self, cell: Cell, loc: Locator):
        """The test a flexible via's state must pass to stay in its taught configuration,
        read through ``cell`` -- the refinement's own worker -- or None where it has none."""
        held = self.taught.get(loc.name)
        if not isinstance(held, Taught):
            return None
        arm = self.arm
        return lambda q: held.holds(arm, cell, q)

    def _shortcut_seconds(self) -> float:
        """The shortcut's budget, which refine-only spends nothing of.

        Every waypoint inside a refine-only route is a flexible via, and a shortcut never
        cuts past one, so all it could do is reshape a move between two locators -- a
        change to the path as given, which is not what the mode is for.  0 skips the pass
        outright rather than running it short.
        """
        return 0.0 if self.refine_only else self.shortcut_seconds

    def _refine_group(self, cell: Cell, ps: list["_Pending"], chains, number: int, log):
        """One attempt at one group: every route refined, and what the result costs.

        Returns the cost and, per segment, its legs as ``_assemble`` takes them.  Each
        route is refined at the gun opening it is flown at, which the refinement may itself
        change -- ``_stand_off`` trades the opening for air around the tool -- so the
        opening comes back with every leg of the route and travels on to ``_assemble``.

        The cost is the stop-to-stop time of the whole group under the penalty, which is
        what the passes themselves work against, so ranking two attempts by it ranks them
        on the thing they were trying to improve.

        Seeded per route as a segment's legs always were, so a group of one segment draws
        exactly what it drew before groups existed.
        """
        out: list[list] = [[None] * len(p.legs) for p in ps]
        for c, chain in enumerate(chains):
            s0, l0 = chain[0]
            opening = ps[s0].legs[l0][1]
            if self.refine_only and len(chain) == 1:
                # A move between two locators neither of which can move here -- fixed, or
                # a flexible via held where the gun changes -- so it stands as given.
                out[s0][l0] = ps[s0].legs[l0]
                continue
            with cell.gun_opening(opening):
                got, chosen = _refine_chain(
                    cell, [ps[s].legs[leg][0] for s, leg in chain], zone=self.zone,
                    shortcut_seconds=self._shortcut_seconds(),
                    polish_seconds=self.polish_seconds,
                    check_step=self.check_step, relocate=self.relocate,
                    opening=opening, stand_off=self.stand_off, gun=self.gun,
                    seed=number * _ATTEMPT_SEED_STRIDE + c,
                    names=[ps[s].a.name for s, _leg in chain[1:]],
                    holds=[self._hold(cell, ps[s].a) for s, _leg in chain[1:]], log=log)
            for (s, leg), runs in zip(chain, got):
                out[s][leg] = (runs, chosen)
        model = MotionModel(cell, max_step=self.check_step, zone=self.zone)
        cost = sum(_stop_cost(model, _flatten(runs)) for legs in out for runs, _o in legs)
        return cost, out

    def _report_move(self, loc: Locator, placed: np.ndarray, legs: list) -> None:
        """Say how far the refinement moved a flexible via, and remember it.

        Read off the segment leaving it, whose first state is where the via now stands.
        """
        if not legs or not legs[0][0]:
            return
        now = _flatten(legs[0][0])[0]
        was_pose, now_pose = self.cell.pose_mm(placed), self.cell.pose_mm(now)
        mm = float(np.linalg.norm(now_pose[:3, 3] - was_pose[:3, 3]))
        deg = float(np.rad2deg(rotation_angle(was_pose, now_pose)))
        if mm < 0.01 and deg < 0.01:
            return
        self.flexible_moves[loc.name] = (mm, deg)
        self.log(f"  flexible via '{loc.name}' moved {mm:.1f} mm and {deg:.1f} deg from "
                 f"where it was placed")

    def _place_locators(self) -> dict[str, np.ndarray]:
        """Solve every locator in manifest order, seeding each from the last that placed.

        Run again whole after a hull has been re-cut, rather than retried for the locator
        that failed.  A re-cut changes what the hulls read, and the pair margins the build
        derives are shifted by exactly that reading -- measured at the start pose and at
        every waypoint -- so a finer hull moves the margins as well as the geometry, and not
        necessarily the same way for every pose.  A locator placed under the coarser hulls
        is not guaranteed to place again, so the whole pass is the only honest report of the
        geometry actually loaded.
        """
        anchors: dict[str, np.ndarray] = {}
        self.blocks = []
        seed = self.start_q
        for loc in self.man.locators:
            try:
                anchors[loc.name], self.openings[loc.name] = self._solve_locator(loc, seed)
                seed = anchors[loc.name]
            except PlanningError as exc:
                self.log(f"  ! {exc}")
        self._settle_flexible(anchors)
        return anchors

    def _settle_flexible(self, anchors: dict[str, np.ndarray]) -> None:
        """Hold each placed flexible via to the margin its group has now earned.

        The placement pass reaches a flexible via before the fixed locator after it, so a
        group with a weld at either end cannot yet earn its margin from the weld poses
        and the via is placed against the weld rule's declared figure -- the same figure a
        weld is itself placed against, and never stricter than the earned one.  With every
        locator placed, the margin its segments will be searched to is known, and a via
        that does not meet it is placed again against it, seeded from where it stood.  One
        that cannot be is dropped, and fails the segments either side as any locator that
        does not place would.
        """
        for loc in self.man.locators:
            if loc.name not in self.flexible or loc.name not in anchors:
                continue
            q = anchors[loc.name]
            with self._span_clearance(loc, loc, anchors, quiet=True), \
                    self.cell.gun_opening(self.openings[loc.name]):
                if not self.cell.in_collision(q):
                    continue
                margin = self.cell.obstacle_clearance / self.man.scale
            self.log(f"    flexible via '{loc.name}' is clear of the weld rule's declared "
                     f"margin but not the {margin:+.1f} mm its route earns from its weld "
                     f"poses; placing it again against that")
            try:
                anchors[loc.name], self.openings[loc.name] = self._solve_locator(
                    loc, q, anchors)
            except PlanningError as exc:
                del anchors[loc.name]
                self.log(f"  ! {exc}")

    def _required_clearance(self, block: _Blocked) -> float:
        """What the raw geometry has to leave between a blocked pair, at its locator.

        The same two figures the build holds a pair to: the self-collision margin between
        the robot's own links, and against the panels and tooling the obstacle clearance
        the locator was placed against -- the weld clearance at a weld, a gun that cannot
        approach the panel it is welding being no use, and a flexible via's group's.  That
        last is read off the block rather than worked out again here, so this can never
        hold a pair to a figure the placement was not.
        """
        statics = {s.name for s in self.man.static_objects}
        if any(name in statics for name in block.pair):
            return block.clearance
        return self.cell.margin

    def _aim_recut(self, link: str, index: int, targets: dict) -> None:
        """Note one hull to re-cut, at a cell drawn from its own size.

        The cell comes from the hull rather than from the link's ``--<category>-cell-mm``:
        what has to divide is this piece, the flag describes the whole link, and a piece
        that was never refined may be far larger than the flag suggests.  A cell no smaller
        than the piece cannot divide it at all, so :data:`RECUT_FRACTION` of its own
        diagonal is the coarsest cut that is certain to say something.
        """
        if not self.cell.geometry.get(link):
            # Asked here rather than left to the caller that opens the file: a link with
            # no prepared geometry has no hull to divide, and the pass runs while a
            # locator is already failing, which is the worst place to raise from.
            self.log(f"      {link} has no prepared convex geometry, so there is nothing "
                     f"to re-cut")
            return
        if index < 0:
            # A link of one convex piece has no subshape to report, and comes back as -1.
            # That is the case with most to gain -- one hull over a whole part claims every
            # hollow in it -- so it is resolved rather than passed over.  Verified on a
            # C-shaped bar: single-hull, the contact reports -1; re-cut, it reports the
            # piece.
            count = self.cell.hull_count(link)
            if count != 1:
                self.log(f"      the contact did not say which of {link}'s {count} hulls "
                         f"it hit, so there is nothing to re-cut")
                return
            index = 0
        extent = self.cell.hull_extent(link, index)
        if extent is None:
            self.log(f"      {link} has no prepared convex geometry holding a hull "
                     f"{index}, so there is nothing to re-cut")
            return
        diagonal = float(np.linalg.norm(extent))
        cell_mm = diagonal * RECUT_FRACTION
        if cell_mm < self.recut_floor_mm:
            self.log(f"      hull {index} of {link} is already {diagonal:.1f} mm across, "
                     f"so a finer cut would be under the {self.recut_floor_mm:g} mm floor")
            return
        self.log(f"      re-cutting hull {index} of {link}, "
                 f"{extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.1f} mm, at a "
                 f"{cell_mm:.1f} mm cell")
        targets.setdefault(link, {})[index] = cell_mm

    def _recut_blocking_hulls(self) -> bool:
        """Re-cut the hulls that refused a locator, where the raw CAD says they are wrong.

        A locator is refused when the collision check rejects every pose that reaches it.
        The check reads convex hulls, which claim every hollow they span, so the refusal may
        be the approximation rather than the cell -- badly so on the C-shaped castings here,
        where a hulled link has read 23.4 mm of penetration against 6.1 mm of real overlap.
        The appeal is the raw concave CAD, and where that says the pair is clear the hull
        that read otherwise is cut finer *where it stands* and the locator tried again.

        Three things make that worth doing rather than telling the operator to lower a cell
        size by hand.  The hull is named, not guessed at: a contact reports which convex
        piece of each link it hit.  The piece's own triangles are in the prepared file, so
        re-cutting it needs no decomposition and costs about four hulls, against four times
        the hulls of the whole link -- 901 to 15508 on one panel shell, measured, for a cell
        taken from 20 mm to 5. And the error runs the safe way: the pieces of a cut hull are
        contained in it, so this can stop reporting a contact that was never there and
        cannot stop reporting one that is.

        Returns whether the geometry changed, which is what tells the caller there is any
        point placing the locators again.  It does not change where a pair's margin is set:
        the margins are re-derived by the rebuild, from what the new hulls read.

        Nothing is re-cut on the strength of a hull reading alone.  A pair whose raw
        geometry really is too close is the study being wrong, and no cell size answers it;
        a pair that cannot be measured is not evidence either way.  Both are reported and
        left standing, which is also what stops the pass walking a cell down to its floor
        for a refusal it was never going to fix.
        """
        if not self.recut_hulls or not self.blocks:
            return False
        # The deepest reading per locator.  A locator refused at several gun openings is
        # one problem, and the worst of those readings is the one with most to gain.
        worst: dict[str, _Blocked] = {}
        for b in self.blocks:
            if b.locator not in worst or b.distance < worst[b.locator].distance:
                worst[b.locator] = b

        scale = self.man.scale
        self.log(f"  {len(worst)} locator{'' if len(worst) == 1 else 's'} refused by a "
                 f"hull; measuring each blocking pair against the raw concave meshes. "
                 f"Every pair loads full-resolution CAD into a scene of its own")
        targets: dict[str, dict[int, float]] = {}
        for name, b in sorted(worst.items()):
            a, c = b.pair
            self.log(f"    '{name}' at {b.opening:g} mm: {a} <-> {c} reads "
                     f"{b.distance / scale:+.1f} mm on the hulls")
            true_d = self.cell.exact_distance(b.pair, b.q, log=self.log)
            if true_d is None:
                self.log(f"      the raw meshes could not be measured here, so nothing "
                         f"says the hulls are wrong; the pair stands")
                continue
            needed = self._required_clearance(b)
            if true_d < needed:
                self.log(f"      the raw geometry really is {true_d / scale:+.1f} mm "
                         f"apart, short of the {needed / scale:+.1f} mm required, so this "
                         f"is the study rather than the hulls; the pair stands")
                continue
            self.log(f"      the raw geometry is {true_d / scale:+.1f} mm apart, so the "
                     f"hulls over-report by {(true_d - b.distance) / scale:.1f} mm")
            for link, index in zip(b.pair, b.hulls):
                # Both sides, because the measurement convicts the pair and not one of
                # them: either hull may be the one claiming space it has no material in,
                # and a piece costs about four hulls to cut.
                self._aim_recut(link, index, targets)

        if not targets:
            return False
        self._recuts += 1
        swap: dict[str, str] = {}
        for link, cells in sorted(targets.items()):
            source = self.cell.geometry[link]
            dst = os.path.join(os.path.dirname(source),
                               f"{link}.recut{self._recuts}.obj").replace("\\", "/")
            # Every hull of this link in one call: the indices are this file's own, and
            # re-cutting one would shift the rest.
            st = meshprep.recut_groups(
                source, dst, {i: c * scale for i, c in cells.items()},
                overlap=float(getattr(self.cell, "hull_overlap", 0.0) or 0.0))
            if not st["groups_recut"]:
                self.log(f"    {link}: nothing divided -- the hull is already as fine as "
                         f"its own tessellation goes, which is a floor no cell size "
                         f"reaches past")
                continue
            self.log(f"    {link}: {st['groups_recut']} hull"
                     f"{'' if st['groups_recut'] == 1 else 's'} cut into "
                     f"{st['groups_recut'] + st['hulls_added']}, taking the link from "
                     f"{st['groups_in']} to {st['shells_kept']} hulls ({st['seconds']}s)")
            swap[link] = dst
        if not swap:
            return False
        self.log("  rebuilding the scene with the re-cut geometry; the broadphase is built "
                 "again and every pair margin is re-derived from what the new hulls read")
        self._adopt(self.cell.rebuild(swap))
        return True

    def _write_view(self, a: Locator, b: Locator, anchors,
                    failure: str | None) -> None:
        """Write a segment's search out as something that can be looked at.

        ``failure`` is why the segment failed, or ``None`` for one whose search succeeded,
        which is only written under ``--treeview-all``.  A failed segment is written
        whatever the segment failed on, which is why the endpoints are allowed to
        be missing: a segment can fail because a locator never placed, and then there is no
        transit and no tree, only the cell and the reason.  ``treeview`` writes what exists.

        Written to the study directory -- ``Manifest.directory``, the one the manifest was
        read from -- because that is where the operator already is, and because it is the
        one directory this program is always given.  ``export_dir`` is not it: that is set
        only when ``--export-collision-geometry`` is passed, so hanging this off it meant
        the view silently did not appear on any ordinary run.  Every file is named in the
        log, so nothing lands there silently.
        """
        if not self.treeview:
            return
        from . import treeview
        treeview.write(
            self.cell, self.man, self.man.directory,
            segment=f"{a.name}--to--{b.name}", failure=failure,
            qa=anchors.get(a.name), qb=anchors.get(b.name),
            check_step=self.check_step,
            kept=treetrace.kept(), searches=treetrace.searches(),
            dropped=treetrace.dropped(),
            opening=self.openings.get(b.name),
            max_poses=self.treeview_max_poses, log=self.log)

    @staticmethod
    def _transit_openings(a: Locator, b: Locator, leave_open: float,
                          arrive_open: float) -> list[float]:
        """Gun openings to try for the transit between two locators, best first.

        The departure opening leads: it is the one already in force, so using it costs no
        gun change at the start of the move, and it is the state the robot was proved to
        stand at ``a`` in.  The arrival opening follows, being the state it has to be
        holding by the time it reaches ``b``.

        This used to put the arrival opening first where ``b`` was a weld and ``a`` was
        not, on the grounds that a weld's opening is process data and the pose was only
        ever checked in it.  That reasoning still holds for the destination pose; what it
        did not account for is that the transit has to leave ``a`` as well as arrive at
        ``b``, and the same argument applies at that end.  The order is now uniform, and
        the arrival opening is still tried second rather than not at all.
        """
        return [leave_open, arrive_open]

    def _plan_pair(self, a: Locator, b: Locator, anchors,
                   deadline: Deadline | None = None, final: bool = False) -> "_Pending":
        """Solve one segment and stop at the legs, leaving the refinement to be queued.

        **The search and the optimisation are two stages of a run now, not one.**  The
        optimisation is the only part of a segment that is worth running beside another
        segment's -- a search holds the cell's margins and its gun, where a refinement
        takes a finished route and reads clearances off it -- and it is also the part that
        has no reason to happen when it happens.  Nothing downstream of a segment needs
        that segment refined before the next one is searched.  So this returns what the
        search found, ``run`` collects those across every segment, and the refinements run
        together once there is no searching left to interleave with.

        The legs come back unrefined but **not unfinished**: the candidate ranking, the
        stop-band clearing, the split by motion type and the verification all ran, because
        those are what let a route be *refused* and the next candidate offered -- see
        ``_finish_ranked``.  Deferring those would mean deferring the whole candidate list
        and the cell state that ranked it.  What is deferred is the two passes that only
        make a working route quicker: the shortcut and the polish.
        """
        # The path starts at the first locator, not at start_state. start_state seeds
        # inverse kinematics and sets the gun's initial opening; it never contributes a
        # waypoint of its own, and it is not what a difficult transit detours through --
        # see weldpath.fallback.
        # The clock belongs to the segment and ``run`` owns it, so that what the search is
        # held to and what the segment is reported as taking are one reading rather than
        # two that nearly agree.  A caller with no clock of its own gets a fresh one, which
        # is what this did for itself before.
        deadline = deadline if deadline is not None else Deadline(self.segment_seconds)
        phases: list[Phase] = []
        qa, qb = anchors[a.name], anchors[b.name]
        transit_start, transit_end = qa, qb
        leave_open, arrive_open = self._leave_opening(a), self._arrive_opening(b)

        # The robot holds still at a weld while the opening steps from arrive to leave, so
        # that is a phase boundary: same pose, new gun state.  That gun motion is not
        # simulated -- the robot is stationary and the tip's own travel is clear by
        # inspection, and not simulating it is what keeps the weld from needing the panel
        # collisions switched off.
        if a.is_weld:
            phases.append(Phase("weld", LIN, [qa], leave_open, True))

        # Phases up to here are shared with the unrefined copy: nothing optimises a linear
        # move, so it is the same motion in both files.
        raw_phases: list[Phase] = list(phases) if self.keep_unrefined else []

        # The weld phase, corrected once the transit out of it has been solved.
        weld_phase = phases[-1] if a.is_weld else None
        raw_legs: list | None = [] if self.keep_unrefined else None
        legs = plan_freespace(
            self.cell, transit_start, transit_end,
            ompl=self.ompl, cartesian=self.cartesian, joint=self.joint,
            segment_length=self.segment_length,
            continuous_check=self.continuous_check,
            check_step=self.check_step,
            fallback_find=self._fallback_for(a, b, transit_start, transit_end),
            fallback_runs=self.fallback_runs, relocate=self.relocate,
            deadline=deadline,
            # Nothing here.  ``plan_freespace`` already understands a leg handed no
            # refinement budget -- it is how the two-leg fallback defers legs it may yet
            # discard -- and this is that same deferral applied to every leg.  The real
            # budgets are spent by ``_refine_pending`` once every segment has been
            # searched.
            shortcut_seconds=0.0,
            polish_seconds=0.0,
            zone=self.zone,
            direct_clearance=self.direct_clearance_mm,
            finish_attempts=self.finish_attempts,
            openings=self._transit_openings(a, b, leave_open, arrive_open),
            main_openings=self.main_openings,
            extra_openings=self.extra_openings,
            opening_round_mm=self.opening_round_mm,
            gun=self.gun, stand_off=self.stand_off,
            retune_openings=self.retune_openings,
            record=raw_legs, log=self.log)
        return _Pending(a=a, b=b, final=final, qa=qa, qb=qb, legs=legs,
                        raw_legs=raw_legs, phases=phases, raw_phases=raw_phases,
                        weld_phase=weld_phase)

    def _given_pair(self, a: Locator, b: Locator, anchors, final: bool = False,
                    lead: float | None = None) -> "_Pending":
        """One segment as the manifest gives it, for ``planning.refine_only``: no search.

        The route is the single move from one locator to the next, split by motion type
        exactly as a searched route is, so a path this program wrote and the study read
        back is flown as it was written.  The move has to be clear, and it is checked as a
        finished route is (``_verify_runs``) at each gun opening in turn:

        * ``lead``, the opening the leg arriving at ``a`` was flown at, where ``a`` is a
          flexible via -- a route through a flexible via is only refined as one where the
          gun holds through it, so continuing at the same opening is what lets it move;
        * the opening ``a`` leaves at, then the one ``b`` is placed at, as a search
          offers them.

        A move clear at none of them fails the segment as a failed search would, and the
        log says what blocked it at each opening.

        Call inside the segment's clearance context, as ``_plan_pair`` is.
        """
        qa, qb = anchors[a.name], anchors[b.name]
        leave_open, arrive_open = self._leave_opening(a), self._arrive_opening(b)
        phases: list[Phase] = []
        # The weld this segment leaves, as _plan_pair builds it; _assemble corrects its
        # opening to the one the move is flown at.
        if a.is_weld:
            phases.append(Phase("weld", LIN, [qa], leave_open, True))
        raw_phases: list[Phase] = list(phases) if self.keep_unrefined else []
        weld_phase = phases[-1] if a.is_weld else None

        tried: list[float] = []
        for opening in (lead, *self._transit_openings(a, b, leave_open, arrive_open)):
            if opening is None or any(_same_opening(opening, t) for t in tried):
                continue
            tried.append(float(opening))
        faults = []
        for opening in tried:
            with self.cell.gun_opening(opening):
                model = MotionModel(self.cell, max_step=self.check_step, zone=self.zone)
                runs = _split_runs(model, [qa, qb])
                try:
                    _verify_runs(model, runs, "the move as given")
                except PlanningError as exc:
                    faults.append(f"at {opening:g} mm, {exc}")
                    continue
            if faults:
                self.log(f"    flying it at {opening:g} mm: " + "; ".join(faults))
            return _Pending(a=a, b=b, final=final, qa=qa, qb=qb, legs=[(runs, opening)],
                            raw_legs=[[qa, qb]] if self.keep_unrefined else None,
                            phases=phases, raw_phases=raw_phases, weld_phase=weld_phase)
        raise PlanningError(f"refine only, so not searched: the move from '{a.name}' to "
                            f"'{b.name}' is blocked " + "; ".join(faults))

    def _assemble(self, p: "_Pending", legs: list) -> tuple[list[Phase], list[Phase]]:
        """Turn one segment's refined legs into the phases that ship, and check them.

        Everything here reads or writes the one cell this planner owns and none of it is a
        search, so it stays on the calling thread and runs per segment in order: a few
        milliseconds of validation against the minutes the refinement it follows takes.
        """
        a, b, final = p.a, p.b, p.final
        qa, qb = p.qa, p.qb
        phases, raw_phases = p.phases, p.raw_phases
        weld_phase, raw_legs = p.weld_phase, p.raw_legs

        # What the robot leaves a weld holding is what the transit out of it was solved
        # at, which is only known now.  The declared value seeded that search and is a
        # preference, not a commitment: writing it out unchanged would have the gun change
        # at the moment the robot starts moving, instead of while it stands still at the
        # weld -- the one place the change is deliberately not simulated, because there the
        # robot is stationary and the tip's own travel is clear by inspection.  The arriving
        # side needs nothing done to it: the transit into a weld carries its opening on its
        # own phases, and the next segment corrects that weld's phase the same way.  Held by
        # reference in the unrefined copy, so this lands on both at once.
        if weld_phase is not None and legs and legs[0][1] is not None:
            flown = float(legs[0][1])
            if abs(flown - weld_phase.gun_opening_mm) > 1e-9:
                self.log(f"    '{a.name}' leaves at {flown:g} mm rather than the "
                         f"{weld_phase.gun_opening_mm:g} mm declared, that being what the "
                         f"transit out of it was solved at")
            weld_phase.gun_opening_mm = flown

        for i, (runs, opening) in enumerate(legs):
            opening_mm = 0.0 if opening is None else opening
            for run in runs:
                # A linear run is the gun working its way over the panel rather than
                # crossing open space, so it is named for what it is in the run log.
                kind = "freespace" if run.motion == PTP else "traverse"
                phases.append(Phase(kind, run.motion, run.states, opening_mm, False))
            if raw_legs is not None and i < len(raw_legs):
                raw_phases.append(Phase("freespace", PTP, raw_legs[i], opening_mm, False))


        # The output is what the controller will execute, so check the reduced path rather
        # than trusting that reduction preserved what the planner found.  Checked per phase,
        # under that phase's own gun opening: a single sweep at one opening would validate a
        # tip position the robot never holds.
        for ph in phases:
            with self.cell.gun_opening(ph.gun_opening_mm):
                problem = validate(self.cell, ph.states, max_step=self.check_step,
                                   motion=ph.motion, zone=self.zone)
            if problem:
                raise PlanningError(f"planned {ph.kind} failed validation: {problem}")
        problem = self._validate_junctions(phases)
        if problem:
            raise PlanningError(f"planned path failed validation: {problem}")

        # Planning may have used a weld pose backed off from the panel; the program has to
        # name the weld where the study put it, so those waypoints go back.  Done after
        # validation because this last step is the gun deliberately closing on the part.
        # This only rewrites the weld phases, which the unrefined copy holds by reference
        # rather than by value, so it lands on both at once.
        self._restore_weld_poses(a, phases, qa)

        # A weld the tour ends on is never any segment's ``a``, so it never gets a phase of
        # its own and its imported pose would appear nowhere at all -- the run would stop on
        # the stand-off, a weld shift short of the weld it names.  Only the last segment
        # needs this: every other arriving weld is the next segment's departing one.  Built
        # after validation for the same reason as the restore above, so the short move onto
        # the panel is neither planned nor checked.
        if final and b.is_weld:
            q = self._imported_state(b, qb)
            if q is not None:
                closing = Phase("weld", LIN, [q], self._leave_opening(b), True)
                phases.append(closing)
                if self.keep_unrefined:
                    # By reference, as the opening weld phase is: nothing optimises it, so
                    # the two files describe the same motion here.
                    raw_phases.append(closing)
        return phases, raw_phases

    def _validate_junctions(self, phases: list[Phase]) -> str | None:
        """Check the handover between consecutive phases.

        By construction each phase begins at the state the previous one ended on, so a
        junction is normally the gun changing while the robot stands still -- deliberately
        not simulated.  Where the states are *not* identical the robot really does move
        across the boundary, and that move is checked at both openings, since which one is
        in force during it is a matter for the controller rather than this planner.
        """
        for first, second in zip(phases, phases[1:]):
            if not first.states or not second.states:
                continue
            end, start = first.states[-1], second.states[0]
            if np.allclose(end, start, atol=1e-9):
                continue
            for opening in {first.gun_opening_mm, second.gun_opening_mm}:
                with self.cell.gun_opening(opening):
                    if self.cell.segment_collides(end, start, max_step=self.check_step):
                        return (f"the move from {first.kind} into {second.kind} is not "
                                f"collision free with the gun at {opening:g} mm")
        return None

    def _imported_state(self, loc: Locator, seed: np.ndarray) -> np.ndarray | None:
        """Joint state standing on a weld's imported pose, or None if it cannot be reached.

        Seeded from the planned anchor, so this stays on the same arm configuration;
        collision checking is off because contact with the panel is the point.
        """
        if not loc.is_weld or loc.pose_world_import is None:
            return None
        q = self.cell.solve_pose(loc.export_pose, [seed],
                                 require_collision_free=False, branch_seeds=0,
                                 avoid_stop_band=True)
        if q is None:
            self.log(f"    ! cannot reach the imported pose of '{loc.name}'; "
                     f"leaving it at the shifted pose")
        return q

    def _restore_weld_poses(self, a: Locator, phases: list[Phase],
                            qa: np.ndarray) -> None:
        """Put the waypoint that sits *at* a weld back onto its imported pose.

        Only the departing weld has such a waypoint.  ``a`` is where this segment starts,
        and the ``weld`` phase holds the robot there while the gun closes, so that is the
        one state in the segment standing on the locator itself.  The arriving weld is
        reached by the transit, whose last state is the planned -- shifted -- anchor, and
        nothing here rewrites it: that stand-off is the gun clear of the panel, and it is
        half of the pair the weld sits between.
        """
        q = None if not a.is_weld else self._imported_state(a, qa)
        if q is None:
            return
        for ph in phases:
            if ph.kind == "weld":
                ph.states[0] = q
