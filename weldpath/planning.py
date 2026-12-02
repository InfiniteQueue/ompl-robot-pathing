"""Motion planning: freespace transits, linear motion near the parts, and path reduction.

Freespace transits go to the searches -- the sampling planner's slot, run by
:mod:`weldpath.jointtree` under ``--joint-tree`` (the default) or by OMPL, and the
Cartesian tree where the near-panel band is in force -- but only after a direct
joint-space move has been ruled out: most transits in a fixtured cell are clear, and a
single joint move is both faster to execute and cleaner on the controller than a sampled
path.

OMPL's default ``longest_valid_segment_length`` is 0.005 rad.  With convex collision
geometry a discrete check costs a few milliseconds, so that setting spends about a second
of collision checking per tree edge and the planner exhausts its time budget before it
finds anything.  Coarsening it to a few hundredths of a radian is what makes the sampling
planner usable here.  It is not inside the manifest's contact tolerance: at 0.025 rad one
sub-step can carry the tool tens of millimetres (see ``--segment-length-rad``), and what
the planner steps over is caught afterwards by this module's own finer check -- see
``_route_fault``.
"""
from __future__ import annotations

import ctypes
import struct
import time
from dataclasses import dataclass, field, replace

import numpy as np

from tesseract_robotics import tesseract_command_language as cl
from tesseract_robotics.tesseract_common import ProfileDictionary
from tesseract_robotics.tesseract_motion_planners import PlannerRequest
from tesseract_robotics.tesseract_motion_planners_ompl import (
    OMPLMotionPlanner, OMPLRealVectorMoveProfile)

from . import parallel
from . import stagetrace
from .cell import STOP_BAND_JOINT, Cell

try:                                        # not in every build of the bindings
    from tesseract_robotics.tesseract_collision import (
        CollisionEvaluatorType_LVS_CONTINUOUS as _LVS_CONTINUOUS)
except ImportError:                         # pragma: no cover - binding dependent
    _LVS_CONTINUOUS = None

OMPL_NAMESPACE = "OMPLMotionPlanner"


class PlanningError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# path post-processing
# ---------------------------------------------------------------------------
class MotionModel:
    """Which profile governs a move, and what that profile forbids and costs.

    The profile is **not** stored against a waypoint.  It is derived from the two states a
    move runs between: the move is linear when either end is inside the panel band and its
    ends agree on every joint's turn number -- see :meth:`motion`.  That
    is what makes it survive the optimisation passes -- shortcut and polish move points
    around, and a waypoint relocated out of the band changes the profile of its own two
    moves with it, with nothing to invalidate and no bookkeeping to get wrong.

    It also gives the marking the output wants for free.  A waypoint is reached by exactly
    one move, and that move is linear if the waypoint is in the band or the one before it
    was, the turn rule permitting -- "ends in the region, or was moved to from a point in
    the region".

    With no zone in force every move is ``PTP`` and every method here reduces to the plain
    joint-space one it wraps, so the un-zoned path through the planner is unchanged.

    ``pinned`` is the one exception to the derivation, for the one caller that is not
    deciding profiles but reading them: ``_retune_opening`` holds a leg whose runs have
    already been split, and their profiles are what ``_plan_pair`` will emit and what the
    controller will execute.  Deriving there would re-ask a settled question of a cell the
    gun has been moved in -- ``near`` measures a clearance the tip is part of, so the same
    state reads differently at a different opening -- and price a leg the robot will not
    fly.  Pinned, every method here follows the profile the run really carries, which is
    the same property the class has unpinned: one derivation point, and everything else
    reading it.
    """

    def __init__(self, cell: Cell, *, max_step: float, zone: "LinearZone | None" = None,
                 pinned: str | None = None):
        self.cell = cell
        self.max_step = max_step
        self.zone = zone if (zone is not None and zone.enabled) else None
        self.pinned = pinned
        # One clearance query per distinct state: the query loads a joint state into the
        # state solver, which costs far more than everything else these passes do.
        self._near: dict[bytes, bool] = {}
        # The same, read against the wider introduce limit rather than the band.
        self._reach: dict[bytes, bool] = {}
        # Replacements turned away for reaching in from outside the limit, so a run can
        # say whether the rule bit at all rather than leaving it to be inferred.
        self.overreach_refusals = 0
        # The same, for replacements that would have turned the tool too far in one
        # straight move.
        self.reorient_refusals = 0
        # Which joints have a turn number at all.  Fixed for the cell, and read once
        # because ``motion`` asks per candidate move.
        self._revolute = getattr(cell, "_revolute", None)
        # The tool's orientation at a state, for the reorientation cap.  See ``_rotation``.
        self._rot: dict[tuple[float, bytes], np.ndarray] = {}

    @property
    def tool_step(self) -> float:
        """How far the tool may move between two samples, in manifest units.

        The same figure for both profiles, and deliberately so.  A joint move is checked by
        ``segment_collides``, which subdivides wherever the tool travels further than
        ``Cell.tcp_check_mm`` between samples.  A linear move is checked in two stages --
        stations placed along the Cartesian line, then those same joint gaps between them
        -- and until this was shared the first stage ran on its own, coarser number.  That
        let the finer one be gated by the coarser: an 87 mm move took stations at 0%, 50%
        and 100%, the gaps between them were checked densely on the joint chord, and a
        fixture that the *line* entered from 16% to 34% was never sampled at all.

        Zero means the tool-space criterion is switched off, which this reads literally:
        the stations collapse onto the two ends and a linear move is then checked exactly
        as a joint move is, by ``--check-step-deg`` alone.  That is the same reduction
        turning it off already causes for joint moves, rather than a hidden default that
        would keep a promise the setting says is no longer being made.
        """
        step = float(getattr(self.cell, "tcp_check_mm", 0.0))
        return step if step > 0.0 else float("inf")

    # -- which profile ------------------------------------------------------
    def near(self, q: np.ndarray) -> bool:
        if self.zone is None:
            return False
        key = np.asarray(q, dtype=float).tobytes()
        hit = self._near.get(key)
        if hit is None:
            hit = _reads_near(self.cell, q, self.zone.near_mm)
            self._near[key] = hit
        return hit

    def motion(self, a: np.ndarray, b: np.ndarray) -> str:
        """Which profile this move is flown under.  The one derivation point.

        The band proposes; the turn rule disposes.  A move whose two ends sit in different
        turn sectors is not a linear move that happens to be unwanted -- it is a move no
        controller will fly straight at all -- so it is a *joint* move here, rather than a
        linear one that some pass is asked to refuse, and everything downstream reads it
        as one: the fill that samples it, the check that proves it clear, the price it is
        compared at, and the split that emits it.  :meth:`crosses_turn` holds the rule and
        the measurement behind it.

        Deciding it here is the whole of the enforcement, which is why it is here.  A cut
        whose merged move changes a turn is a joint move by this rule, so where the stretch
        it replaces held any near point :meth:`demotes` refuses it unprompted -- the guard
        that was already there, doing what it was written to do.  The pair of states
        straddling the boundary therefore survives every reduction and the crossing rides
        its own short joint move.  No pass had to be told, and the ones that never ask
        ``refuses`` at all -- ``_densify_marked``, ``_split_runs``, ``_verify_runs`` -- are
        covered by the same stroke.

        This is what a gate in ``simplify`` could not do, and the reason it is written
        this way.  That gate compared a candidate cut against the stretch it replaced and
        stood aside where the stretch already carried the fault; but ``shortcut`` densifies
        before it cuts, and a fill point's profile is derived afresh from where it sits, so
        a crossing that rode a joint move in the route arrived re-labelled as riding a
        linear one and the gate stood aside.  Measured on Path 1's second segment: the leg
        reached refinement with its crossing on a PTP move, densifying put eighteen
        consecutive fill points inside the band, and the sub-move carrying the crossing
        read LIN.  A rule about the profile cannot be enforced anywhere but at the profile.

        The reorientation cap is *not* here, and that asymmetry is deliberate: see
        :meth:`reorients`.
        """
        if self.pinned is not None:
            return self.pinned
        if not (self.near(a) or self.near(b)):
            return PTP
        if self.crosses_turn(a, b):
            return PTP
        return LIN

    def demotes(self, a: np.ndarray, b: np.ndarray, replaced) -> bool:
        """Would replacing ``replaced`` with the move a->b drop it out of the profile?

        The optimisation passes exist to delete waypoints, and deleting is nearly always
        quicker: every retained hop pays its own pair of ramps, so a chord across twenty
        dense points beats them on time before the clearance penalty is even consulted.
        Left alone they would therefore dissolve exactly the near-panel stretches this is
        here to create, and hand back a single long move whose two ends sit outside the
        band -- which by the endpoint rule is joint motion, sweeping an arc through the
        very region the linear profile was chosen for.

        So a replacement that takes points out of the band without inheriting the band
        itself is refused.  Everything else the passes want to do is still allowed,
        including reshaping and thinning the stretch, since a chord between two points
        that are themselves in the band stays linear and stays checked as one.
        """
        if self.zone is None or self.motion(a, b) == LIN:
            return False
        return any(self.near(q) for q in replaced)

    def within_reach(self, q: np.ndarray) -> bool:
        """Whether a linear move newly introduced out at ``q`` is allowed to start there.

        The same measurement ``near`` makes, read against ``--linear-introduce-mm``
        instead of the band, and cached the same way.  A saturated reading is "nothing
        within the probe", which is further out than the limit and so not within reach --
        the probe is sized past the limit by ``ToolpathPlanner`` for exactly that reason.

        This is deliberately a yes-or-no and not a distance.  Beyond the probe every state
        reads the same, so a rule that ranked one overreach against another would be
        comparing two readings that are both just "out of range".
        """
        if self.zone is None or self.zone.reach_mm <= 0.0:
            return True
        key = np.asarray(q, dtype=float).tobytes()
        hit = self._reach.get(key)
        if hit is None:
            hit = _reads_near(self.cell, q, self.zone.reach_mm)
            self._reach[key] = hit
        return hit

    def _overreaches(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether this one move is linear motion reaching in from outside the limit."""
        return (self.motion(a, b) == LIN
                and not (self.within_reach(a) and self.within_reach(b)))

    def overreaches(self, a: np.ndarray, b: np.ndarray, replaced) -> bool:
        """Would replacing ``replaced`` with a->b start linear motion too far out?

        The counterpart to :meth:`demotes`, and needed for the same reason read the other
        way round.  The endpoint rule makes a move linear when *either* end is in the
        band, which says nothing about where the other end is: a pass that cuts from a
        state 900 mm clear straight to one against the panel produces a single linear move
        whose line has to have collision-free inverse kinematics for its whole length, and
        which the robot flies under the tool speed cap all the way in.  Linear motion is
        wanted where the tool is working, not for the approach to it.

        So a replacement is refused when it is linear and an end of it sits beyond
        ``--linear-introduce-mm`` -- unless the stretch it replaces already had a move
        doing the same thing.  That exemption is what keeps this a limit on *introducing*
        linear motion.  A route that already reaches in from far out, because the band
        gate labelled it that way or a Cartesian route was recut there, may still be
        shortened, thinned and relocated; the passes simply cannot create the reach where
        it was not there before.

        Off by default in the sense that matters: with no limit set, or with none of the
        three states measured beyond it, this is the constant False it was before.
        """
        if self.zone is None or self.zone.reach_mm <= 0.0:
            return False
        if not self._overreaches(a, b):
            return False
        chain = [a, *replaced, b]
        if any(self._overreaches(x, y) for x, y in zip(chain, chain[1:])):
            return False
        self.overreach_refusals += 1
        return True

    def crosses_turn(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether this move changes a joint's turn number.

        A joint's turn number is which ``2 * pi`` sector it sits in, and a controller
        carries it as part of the configuration a move is flown in.  Changing it over a
        joint move is nothing: the joint is interpolated and the counter follows it.
        Between the two ends of a straight move it is a configuration change the move
        itself has no way to express -- the controller interpolates the tool pose and
        solves as it goes, carrying one configuration -- so :meth:`motion` flies such a
        move on the joint chord instead.

        No per-station rule sees this, and that is why it needed its own.
        ``Cell.wrap_towards`` puts each station of a line on its nearest turn to the
        station before it, so once a chain is past a boundary it keeps walking rather than
        coming back, and every step of the crossing is a small legal one that
        ``LINE_JUMP_RAD`` passes.  Measured on Path 1: joint 6 crossed -180 deg inside one
        881 mm LIN move carrying 157 deg of wrist travel, in steps of some 1.5 deg, having
        crossed the same boundary in a PTP move of 2.9 deg before the route was reduced.

        **The two ends, and only those, which is the right reading rather than a limit.**
        A line whose stations leave a sector and come back has both ends in one sector and
        is not caught here.  Nor should it be: what the controller cannot represent is a
        difference between the configurations of the two states it is commanded with, and
        an excursion that returns is flown by the same continuous solve that flies the rest
        of the line.  An earlier note here called this a hole to be closed by reading the
        chain ``linear_chain`` builds; it is not, and reading the chain would instead
        reject ordinary moves whose ends sit within a station of a boundary -- which on
        these cells, where a weld pose can sit at -200 deg on joint 6, is not rare.
        """
        return bool(turn_crossings(a, b, self._revolute))

    def _rotation(self, q: np.ndarray) -> np.ndarray:
        """The tool's orientation at a state, remembered.

        Forward kinematics here is not a matrix multiply: it pushes the joints into the
        state solver and rebuilds every link transform, the same load a collision test
        pays.  So this is cached exactly as ``near`` is, and keyed by the gun opening as
        well as the joint vector, since the tip the tool centre point sits on swings with
        it -- the same reason ``Cell.tcp_at`` keys its own cache that way.
        """
        key = (self.cell.gun_value, np.asarray(q, dtype=float).tobytes())
        hit = self._rot.get(key)
        if hit is None:
            hit = np.array(self.cell.fk(q)[:3, :3], dtype=float)
            self._rot[key] = hit
        return hit

    def tool_turn_rad(self, a: np.ndarray, b: np.ndarray) -> float:
        """How far the tool turns between two states, in radians.  See ``rotation_angle``."""
        return rotation_angle(self._rotation(a), self._rotation(b))

    def over_reorients(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether the tool turns further between these two states than the cap allows.

        Says nothing about the profile: :meth:`reorients` is what asks this of a move that
        would be flown straight, and a joint move's reorientation is nobody's concern.

        The free bound comes first.  Measuring this is forward kinematics at both ends,
        which loads a joint state into the state solver, while ``rotation_bound_rad`` is
        arithmetic on the two joint vectors and settles every move whose joints barely
        move -- which on a densified route is nearly all of them.  It can only err towards
        measuring, never towards passing a move it has not measured.
        """
        if self.zone is None or self.zone.reorient_rad <= 0.0:
            return False
        cap = self.zone.reorient_rad
        if rotation_bound_rad(a, b, self._revolute) <= cap:
            return False
        return self.tool_turn_rad(a, b) > cap

    def reorients(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether this move is a straight one that turns the tool further than allowed.

        A refusal, not a demotion, and that is the whole difference between this and
        :meth:`crosses_turn`.  A turn change is something a straight move cannot do, so
        the profile has to say so.  Turning the tool 165 deg over 763 mm is something a
        straight move does perfectly well and that nobody wants: it is a preference, it
        belongs in :meth:`refuses` with the other preferences, and it is enforced by
        refusing the replacements that build such a move rather than by handing the robot
        the joint chord between its ends.  Demoting it would reroute a move that currently
        ships onto a different curve, which nothing has checked and which may well be
        blocked, and turn a working leg into a verification failure.

        Refusing is enough because this fault is *created*, every time.  A route arrives
        from the solvers in small steps; the long reorienting move is what a reduction
        makes of them.  Measured on Path 1's second segment: the solver's 78 states moved
        2.86 deg at most, ``simplify`` reduced a 110-point stretch to 7 and made one move
        of 773 mm carrying 142.9 deg of tool rotation, and ``polish`` then relocated its
        ends out to 165.9 deg.  Refuse the replacements and the waypoints that make the
        reorientation gradual are kept, which is the wanted outcome and not a second best.

        No exemption, unlike :meth:`overreaches`.  That rule exempts a stretch that
        already reached in from far out, because reaching in can be a property of where the
        route legitimately has to go.  There is no matching case here: the cap bounds one
        move's own content, so a stretch that already exceeds it is precisely a stretch
        whose points must not be merged any further.

        Off entirely with no cap set, where it is the constant False it was before.
        """
        if self.zone is None or self.zone.reorient_rad <= 0.0:
            return False
        if self.motion(a, b) != LIN:
            return False
        if not self.over_reorients(a, b):
            return False
        self.reorient_refusals += 1
        return True

    def refuses(self, a: np.ndarray, b: np.ndarray, replaced) -> bool:
        """Whether the profile rules forbid replacing ``replaced`` with the move a->b.

        The one question the optimisation passes ask.  Three preferences about linear
        motion, none of them about cost, so all three are settled before the move is
        checked or priced: :meth:`demotes` stops a near-panel stretch being dissolved into
        a joint chord through it, :meth:`overreaches` stops a linear one being grown
        outward into the approach, and :meth:`reorients` stops one being grown into a
        sweep that turns the tool further than a straight move should.

        The turn rule is deliberately absent.  It is not a preference about linear motion
        but a statement that a given move *is not* linear motion, so it lives in
        :meth:`motion` and reaches the passes through the profile rather than through here
        -- which is also how it reaches ``_densify_marked``, ``_split_runs`` and
        ``_verify_runs``, none of which ask this.
        """
        return (self.demotes(a, b, replaced) or self.overreaches(a, b, replaced)
                or self.reorients(a, b))

    # -- what it forbids ----------------------------------------------------
    def blocked(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether this move is unusable, checked along the path it will really take."""
        if self.motion(a, b) == PTP:
            return self.cell.segment_collides(a, b, max_step=self.max_step)
        return not self.linear_ok(a, b)

    def check_and_cost(self, a: np.ndarray, b: np.ndarray, *, fa: float | None = None,
                       fb: float | None = None, stops: bool = False) -> float | None:
        """:meth:`blocked` and :meth:`cost` off one walk.  ``None`` when it is blocked.

        Every caller that costs a move has already had to ask whether it is usable, and
        asked separately the two questions load the same joint states twice over -- once
        to test contact, once to measure clearance.  Here the walk that answers the first
        keeps what the second needs.

        Both profiles share it.  A joint move hands over the factors on its joint grid; a
        linear move hands over the factors at the stations along the tool's line, which is
        the walk that proved it clear and the only curve it may be priced on.
        """
        if self.motion(a, b) == PTP:
            hit, facs = self.cell.segment_scan(a, b, max_step=self.max_step,
                                               factors=self.penalised)
            if hit:
                return None
        else:
            chain, facs = self.linear_chain(a, b, factors=self.penalised)
            if chain is None:
                return None
        return self.cost(a, b, fa=fa, fb=fb, stops=stops, facs=facs)

    def linear_chain(self, a: np.ndarray, b: np.ndarray, factors: bool = False):
        """The states the tool passes through running straight from ``a`` to ``b``.

        Returns ``(chain, factors)``, or ``(None, None)`` when it cannot get there: no
        inverse kinematics somewhere along the line, or a collision in the joint gaps
        between the samples.  ``factors`` asks for the penalty factor at each state of the
        chain, taken off the walk that proves the gaps clear rather than measured
        afterwards; unset, they come back as 1.0 and nothing is queried.

        Under a linear profile the controller drives the tool along the straight line and
        solves inverse kinematics as it goes, so that line -- not the joint chord between
        the same two states -- is what has to be reachable and clear.  A joint-space check
        here would be checking a path the robot does not take, and for the long chords the
        shortcut pass proposes the two are nowhere near each other.

        The chain is returned rather than reduced to a verdict because a caller that
        installs the interior of a move needs the points on *this* curve.  Interpolating
        the joint chord instead would verify one path and commit another.
        """
        try:
            chain = plan_linear(self.cell, self.cell.pose_mm(a), self.cell.pose_mm(b), a,
                                step_mm=self.tool_step, step_rad=self.max_step)
        except PlanningError:
            return None, None               # no inverse kinematics somewhere along it
        if _line_end_fault(chain, a, b) is not None:
            return None, None               # the line does not arrive at ``b``
        # Inverse kinematics returns the solution nearest its seed rather than the state
        # asked for, so pin the ends back before checking the gaps between the samples.
        chain[0] = np.asarray(a, dtype=float)
        chain[-1] = np.asarray(b, dtype=float)
        hit, facs = _chain_scan(self.cell, chain, self.max_step,
                                factors=factors and self.penalised)
        if hit:
            return None, None
        return chain, (facs if facs is not None else [1.0] * len(chain))

    def linear_ok(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Can the tool run straight from ``a`` to ``b``?"""
        return self.linear_chain(a, b)[0] is not None

    def clear_path(self, a: np.ndarray, b: np.ndarray, factors: bool = False):
        """The interior points of this move, or ``None`` if the move is unusable.

        :meth:`blocked` with the route kept instead of thrown away, for the one caller that
        installs that route rather than only asking whether the move is allowed.  The
        distinction is the whole point of it: a joint move follows the joint chord, which
        ``_resample`` describes exactly, but a linear move follows the Cartesian line, and
        filling that stretch with joint-space interpolation puts points on a curve the tool
        never passes through.

        Not used by :meth:`blocked` itself, which is asked tens of thousands of times a
        pass and wants a verdict without building a point list to reach it.

        Returns ``(points, factors)``, the factors being those of the interior points and
        no others; ``(None, None)`` when the move is unusable.  ``factors`` asks for them
        to be measured -- unset, they come back as 1.0 and nothing is queried, which is
        what a caller with the penalty switched off wants.

        Either way they come off the same walk that proved the move clear, though by
        different routes to it.  For a joint move ``_resample`` returns exactly the
        interior of the grid ``segment_scan`` steps along, so the states line up one for
        one.  A linear move's states come from inverse kinematics along the tool's line
        rather than from that grid, but the gaps between them are walked to prove them
        clear, and each such walk starts on a chain state -- so the factors are read there
        instead.  Neither pays a state load for them.
        """
        if self.motion(a, b) == PTP:
            blocked, facs = self.cell.segment_scan(a, b, max_step=self.max_step,
                                                   factors=factors)
            if blocked:
                return None, None
            points = _resample(self.cell, a, b, self.max_step)
            return points, (list(facs[1:-1]) if facs is not None
                            else [1.0] * len(points))
        chain, facs = self.linear_chain(a, b, factors=factors)
        if chain is None:
            return None, None
        return [np.asarray(q, dtype=float) for q in chain[1:-1]], list(facs[1:-1])

    # -- what it costs ------------------------------------------------------
    def _crosses(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether this move reaches into the band from outside it, or back out.

        Never, when the profile is pinned.  How many times a route enters the band is a
        property of the split that produced these runs, and a pinned model is reading that
        split rather than re-deciding it -- asking the band again would count the crossings
        of a route with different profiles from the one in hand.
        """
        if self.pinned is not None:
            return False
        return self.zone is not None and self.near(a) != self.near(b)

    def crossing_penalty(self, a: np.ndarray, b: np.ndarray) -> float:
        """A flat surcharge on a move that reaches into the band from outside it.

        Added, not scaled, and the same for every crossing however long the move is.  What
        that buys is a charge that prices the *number* of times a route enters the band
        and nothing else -- so a route that dips in and out repeatedly pays for each dip,
        while a decision that leaves the crossing count alone is left alone.

        That is the whole of it, and it is worth being clear about what it therefore does
        not do, because the setting it replaces tried to do it.  Deleting a waypoint from
        inside the band leaves the crossing count unchanged -- one crossing before, one
        after -- so this cancels exactly and the decision falls back to ordinary time,
        where one fewer stop is one fewer pair of ramps.  That is the intent: such a
        deletion does not move where linear motion begins, which stays at the last
        waypoint outside the band either way, and the pair of near-coincident vias it used
        to leave straddling the edge cost a stop apiece for nothing.

        What still holds the sweep back is the tool speed cap, and it does so for a
        structural reason rather than by being tuned to.  A deletion that grows the sweep
        outward converts a *joint* hop into a linear one, so the cap lands on one side of
        the comparison and not the other and does not cancel; a deletion inside the band
        moves no such boundary, and a straight line is never longer than the polyline it
        replaces, so the cap correctly stays out of it.  The old charge could not tell
        those two apart, because it read the crossing move's total length -- which grows
        under both -- rather than what the length was doing.

        The figure is used for costing and nothing else: the robot is never scheduled by
        it, and it never reaches the exported program.

        Deliberately not scaled by the clearance penalty.  That penalty is a multiplier on
        *time spent* near the parts; a fixed preference is not time, and compounding the
        two would make the charge depend on where the crossing happens to sit rather than
        on the fact that it happened.  Every caller therefore adds this outside its own
        factor arithmetic.
        """
        if self.zone is None or self.zone.crossing_penalty_s <= 0.0:
            return 0.0
        return self.zone.crossing_penalty_s if self._crosses(a, b) else 0.0

    def _time_floor(self, a: np.ndarray, b: np.ndarray) -> float:
        """Seconds this linear move is held to, over and above the joint limits.

        The tool speed cap and nothing else.  It is a prediction -- the same figure
        schedules the exported program -- so it belongs in the move's time, where a
        preference does not: :meth:`crossing_penalty` is added to the cost by the callers
        instead of raising the time here.

        This is also what actually resists a linear sweep growing outward.  Such a growth
        turns a joint hop into a linear one, so the cap applies to the replacement and not
        to what it replaced; a rearrangement wholly inside the band converts nothing, and
        a straight line is never longer than the polyline it replaces, so the cap has
        nothing to say about it.  The discrimination falls out of the profile rule rather
        than being tuned in.
        """
        if self.zone is None or self.motion(a, b) == PTP:
            return 0.0
        if self.zone.linear_speed_mm_s <= 0.0:
            return 0.0
        return _tcp_travel(self.cell, [a, b]) / self.zone.linear_speed_mm_s

    def cruise_time(self, a: np.ndarray, b: np.ndarray) -> float:
        return max(self.cell.cruise_time(a, b), self._time_floor(a, b))

    def move_time(self, a: np.ndarray, b: np.ndarray) -> float:
        return max(self.cell.move_time(a, b), self._time_floor(a, b))

    def _known_near(self, q: np.ndarray) -> bool | None:
        """``near(q)`` if it has already been measured, else None.  Never measures."""
        if self.zone is None:
            return False
        return self._near.get(np.asarray(q, dtype=float).tobytes())

    def bound_time(self, a: np.ndarray, b: np.ndarray) -> float:
        """A lower bound on the stop-to-stop cost, guaranteed not to measure clearance.

        Bounds ``cost(a, b, stops=True)`` specifically.  It is built on the full move time,
        ramps included, so it is *not* a bound on the cruise-only cost -- a caller
        comparing against cruise figures wants ``cell.cruise_time`` instead, which is what
        ``shortcut`` already uses.

        The optimisation passes draw candidates at random and most of them lose, so they
        reject on a bound before paying for the real thing.  For that to be worth doing the
        bound has to be cheap, and :meth:`move_time` is not: it asks :meth:`motion` which
        profile governs the move, and a state nothing has measured yet answers that with a
        contact test over every convex piece within the probe -- on a candidate that is
        about to be thrown away.

        So this asks only what is already known.  Every clearance factor is at least 1, so
        the joint-limit time alone is always a valid floor.  The tool speed cap can be
        added on top of it whenever one end is *known* to be near and the move does not
        change a joint's turn number: it is then linear whatever the other end turns out
        to be -- and in a cell where the route hugs the panels that is the common case, so
        the bound is usually as tight as the real one for nothing.  Where neither end has
        been measured the cap is left out rather than measured for: a looser bound rejects
        fewer candidates, which is a cost, but a wrong one would reject a candidate that
        should have won.  The turn test is free, being arithmetic on the two joint vectors,
        so it is asked rather than assumed away -- without it a near-ended move that
        ``motion`` flies as a joint move would be charged a tool speed cap it never pays,
        and the bound would stop being one.

        The crossing penalty is always left out.  ``_crosses`` compares both ends and so
        cannot be answered from one of them, and since it only ever raises the cost,
        omitting it keeps this below the true figure.  It is applied in full by
        :meth:`cost`, on the candidates that get that far.
        """
        base = self.cell.move_time(a, b)
        if self.zone is None or self.zone.linear_speed_mm_s <= 0.0:
            return base
        if not (self._known_near(a) or self._known_near(b)):
            return base
        if self.crosses_turn(a, b):
            return base
        return max(base, _tcp_travel(self.cell, [a, b]) / self.zone.linear_speed_mm_s)

    def cost(self, a: np.ndarray, b: np.ndarray, *, fa: float | None = None,
             fb: float | None = None, stops: bool = False,
             facs: list[float] | None = None) -> float:
        """Penalised time, with the tool speed cap folded in.

        The cap raises the base time; the clearance penalty on top of it is unchanged, so
        the two are combined by scaling rather than by replacement.  Optimising without
        this would let the passes trade a joint move for a linear one that is quicker on
        the joint limits and slower once the tool speed governs it.

        The crossing penalty is added afterwards rather than folded into the floor, so it
        is not multiplied by the clearance factor: it is a fixed preference about how many
        times the route enters the band, not time spent anywhere.

        The clearance penalty is read along the path the move really takes.  For a joint
        move that is the joint grid, and ``facs`` are its factors.  For a linear move it is
        the tool's straight line, and ``facs`` are the factors at the stations along it,
        one per station, as :meth:`linear_chain` returns them; left unset they are measured
        here.  This used to sample the joint chord for both, so a long linear move was
        charged for a curve it never flies -- one that nothing collision checks and that
        can pass through the parts.  Measured on a 707 mm move whose line stood 3.6 mm
        clear at worst, the chord reached 64.5 mm inside the panel and priced the move at
        54.4 s where its line gave 3.6 s, and simplify and polish kept a 918 mm detour
        rather than take it.  A linear move with no reachable line has no price and
        costs infinity; every caller that installs a move has proved it clear first.
        """
        if self.motion(a, b) == LIN:
            raw = self.cell.move_time(a, b) if stops else self.cell.cruise_time(a, b)
            if not self.penalised or self.cell._pm is None:
                penalised = raw
            else:
                if facs is None:
                    chain, facs = self.linear_chain(a, b, factors=True)
                    if chain is None:
                        return float("inf")
                penalised = self.cell.price(raw, facs)
        else:
            penalised = self.cell.segment_cost(a, b, max_step=self.max_step,
                                               fa=fa, fb=fb, stops=stops, facs=facs)
        floor = self._time_floor(a, b)
        if floor > 0.0:
            raw = self.cell.move_time(a, b) if stops else self.cell.cruise_time(a, b)
            penalised = (max(penalised, floor) if raw <= 0.0
                         else penalised * max(1.0, floor / raw))
        return penalised + self.crossing_penalty(a, b)

    # -- pass-through -------------------------------------------------------
    def penalty_factor(self, q: np.ndarray) -> float:
        return self.cell.penalty_factor(q)

    @property
    def penalised(self) -> bool:
        return self.cell.penalty is not None and self.cell.penalty.enabled


def simplify(model: MotionModel, path: list[np.ndarray], log=None,
             keep: list[int] | None = None) -> list[np.ndarray]:
    """Reduce a path to the fewest waypoints that still traverse it without collision.

    From each kept waypoint, reach for the furthest later waypoint the robot can get to
    on a straight joint-space move, and drop everything in between.  Because the test is
    a collision check on the replacement move -- not a geometric deviation tolerance --
    the result is guaranteed to be traversable, which a Douglas-Peucker style reduction
    is not: dropping a point that merely lies close to the chord can cut the corner
    straight through an obstacle.

    **A cut that would carry a joint turn change into a straight move is refused, and
    this pass does not have to do anything about it.**  Such a merged move is a joint move
    by ``MotionModel.motion``, so where the stretch being cut holds a near point
    ``demotes`` turns the cut away as a profile demotion -- which is what it is.  The pair
    of states straddling the boundary therefore survives, and the crossing keeps its own
    short joint move.  ``MotionModel.crosses_turn`` holds the rule and the measurement.

    **A cut that would turn the tool further than one straight move should is refused too**,
    by ``MotionModel.reorients``, and that one this pass was measured creating: a
    110-point stretch reduced to 7 made a single 773 mm move carrying 142.9 deg of tool
    rotation.  The waypoints being deleted are exactly what made the sweep gradual.

    A sampled path wanders and the controller does not need the wandering, so this is
    also what keeps the output down to the handful of points a FANUC program wants.

    Every point kept is a point the robot comes to a full stop at, so the comparison is
    made in **penalised time under the real joint dynamics**: keeping ``i..j`` costs the
    sum of the individual bang-bang moves between them, against one move from ``i`` to
    ``j``.  Deleting is always the faster of the two -- the direct move is no further on
    any joint than the detour, and it pays one pair of ramps instead of many -- so what
    decides it is the clearance penalty.  Reductions that push the route nearer the parts
    are refused, which is what stops this pass, running after it, from quietly undoing the
    standoff the shortcut pass just bought: the chord across a corner the robot took wide
    is quicker, collision free, and hard against the panel.

    **A waypoint the robot may not stop at is paid to avoid.**  Reaching past a state in
    the joint 5 stop band is a preference while there is anywhere further to reach, but
    when nothing further qualifies the adjacent point used to be taken blind -- and a
    waypoint left in the band is what ``clear_stop_band`` has to remove or nudge, and what
    discards the whole route when it can do neither.  So the reach that was rejected purely
    on *cost* is remembered as it is made, and where the forced point is in the band the
    nearest of those is taken instead, dearer than the polyline though it is.  Nothing
    unsafe is accepted this way: every such reach has already passed ``refuses`` and
    ``check_and_cost``, which is what makes this a price rather than a risk, and the
    nearest is chosen so the cheapest alternative wins by construction.

    It costs no checking at all, the verdicts being the ones the downward walk already
    paid for.  What it may cost is time on the route, so the premium is logged: a single
    step of it overlaps with ``clear_stop_band``'s own removal, which accepts a cost
    increase too, and the case this adds that nothing else has is the *multi-step* skip --
    where the adjacent reach is refused or unpriceable rather than merely dear, so removal
    downstream would fail as well.  The log line is what will say which of the two is
    happening; nothing here assumes it.

    ``keep`` are points that may not be reached past, and it is rewritten in place to
    where they stand in the route returned.  The walk treats each as the end of the path
    it is reducing, which is what it would be if the route were cut there.
    """
    keep = keep if keep is not None else []
    if len(path) < 3:
        return [p.copy() for p in path]
    stops = sorted(k for k in set(keep) if 0 < k < len(path) - 1)
    placed: dict[int, int] = {}
    factors: dict[int, float] = {}

    def factor(k: int) -> float:
        if k not in factors:
            factors[k] = model.penalty_factor(path[k])
        return factors[k]

    def polyline_cost(i: int, j: int) -> float:
        # Each retained hop is its own stop-to-stop move.  The hops are short, so the
        # endpoint factors describe them well enough without sampling their interiors.
        # The crossing penalty is added outside the factor, exactly as ``cost`` adds it to
        # the chord: charged on the same footing on both sides or it would not cancel when
        # the two arrangements cross the band the same number of times, which is the one
        # thing it is supposed to do.
        return sum(model.move_time(path[k], path[k + 1]) * max(factor(k), factor(k + 1))
                   + model.crossing_penalty(path[k], path[k + 1])
                   for k in range(i, j))

    out = [path[0]]
    i = 0
    paid = paid_for = 0
    premium = 0.0
    while i < len(path) - 1:
        # The end of the stretch being reduced: the next kept point, or the path's own.
        last = next((k for k in stops if k > i), len(path) - 1)
        j = last
        # Reaches that are legal and priceable and merely cost more than the polyline,
        # recorded as the walk makes them, nearest ``last`` first.  Only read when the
        # walk runs out on a state the robot may not stop at, and then they are the whole
        # of what is on offer: a reach rejected for the band is the thing being avoided,
        # and one rejected by ``refuses`` or by an unpriceable line is not legal at all.
        dearer: list[tuple[int, float, float]] = []
        while j > i + 1:
            # Not a stop the robot may make.  Reached past in preference to anything
            # nearer; forced only when nothing legal is left, below.
            if j < last and model.cell.in_stop_band(path[j]):
                j -= 1
                continue
            # Ahead of the pricing, so a reach recorded in ``dearer`` has passed it too:
            # that list is read when the walk runs out on a state the robot may not stop
            # at, and a reach taken from it is taken without being re-tested.
            if model.refuses(path[i], path[j], path[i + 1:j]):
                j -= 1
                continue
            chord = model.check_and_cost(path[i], path[j],
                                         fa=factor(i), fb=factor(j), stops=True)
            if chord is None:
                j -= 1
                continue
            # Once: ``polyline_cost`` sums ``move_time`` over the stretch, and that settles
            # each move's profile, which reads the band -- cached per state on the cell, but
            # there is no reason to ask twice.
            plain = polyline_cost(i, j)
            if chord > plain + 1e-9:
                dearer.append((j, chord, plain))
                j -= 1
                continue
            break
        if (j == i + 1 and j != last and dearer
                and model.cell.in_stop_band(path[j])):
            # The walk has run out on a state the robot may not stop at, so pay for the
            # nearest reach past it.  ``dearer`` is filled from ``last`` downward, so its
            # final entry is the nearest and therefore the cheapest alternative there is;
            # the end of the path is exempt, being the locator the leg runs to.
            j, chord, plain = dearer[-1]
            paid += 1
            paid_for += j - i - 1
            premium += chord - plain
        out.append(path[j])
        placed[j] = len(out) - 1
        i = j
    keep[:] = [placed.get(k, k) for k in keep]
    if log and paid:
        log(f"      simplify: paid {premium:.2f} s to reach past {paid_for} waypoint"
            f"{'' if paid_for == 1 else 's'} the robot may not stop at, over {paid} "
            f"reach{'' if paid == 1 else 'es'}")
    return out


@dataclass
class Relocation:
    """How ``polish`` draws a relocation: how far, shaped how, and how many at least.

    Carried on this object rather than threaded as its own argument because it reaches
    every caller of ``polish`` already, and because it describes the same sampling loop
    the distances do.

    Distances are approximate tool travel in the manifest's units, not joint angles: the
    step is normalised through ``Cell.weights``, which is TCP travel per radian measured
    at the start pose, so a draw of 30 means "move the tool about 30 mm" whichever joints
    happen to carry it.

    ``exponent`` shapes the draw between the two, as ``min + (max - min) * x ** e`` for x
    uniform on [0, 1).  At 1 that is the flat draw this pass has always used, where a 5 mm
    nudge and a 150 mm shove are equally likely.  Above 1 it crowds towards ``min``, which
    is what a route already near its answer wants: most attempts then probe around the
    point instead of throwing it across the cell.  Below 1 it crowds towards ``max``.

    ``shortcut_attempts`` and ``polish_attempts`` are how many attempts each refinement
    pass makes before it stops -- cuts tried for ``shortcut``, relocations drawn for
    ``polish`` -- in place of their seconds, so a route has had the same refinement on any
    machine and under any load.  Carried here for the reason the rest is: this object
    already reaches every refinement.  The seconds still decide whether a pass runs at
    all, since 0 there is ``--no-shortcut`` or a leg whose refinement is deferred, not a
    short budget.  The defaults are the median rate measured over the study logs on
    2026-11-30 -- 1.33 cuts a second over 23 shortcut passes, 0.54 relocations a second
    over 21 polish passes -- times the 60 s and 240 s they replace.  0 times that pass by
    its seconds instead.
    """
    min_mm: float = 5.0
    max_mm: float = 150.0
    exponent: float = 1.0
    min_attempts: int = 20          # polish is the only pass that relocates
    shortcut_attempts: int = 80     # cuts tried before shortcut stops; 0 times it instead
    polish_attempts: int = 130      # relocations drawn before polish stops; 0 times it

    def limits_note(self, shortcut_seconds: float, polish_seconds: float) -> str:
        """``"80 attempts shortcutting then 130 attempts polishing"``, or the seconds.

        A pass whose seconds are 0 does not run at all, whatever its attempts, and is named
        after the one that does: ``"130 attempts polishing, without shortcutting"``.  Read
        after "up to", as every caller puts it.
        """
        def one(attempts: int, seconds: float, doing: str) -> str:
            return f"{attempts} attempts {doing}" if attempts > 0 else f"{seconds:g}s {doing}"

        cut = one(self.shortcut_attempts, shortcut_seconds, "shortcutting")
        pol = one(self.polish_attempts, polish_seconds, "polishing")
        if shortcut_seconds <= 0 < polish_seconds:
            return f"{pol}, without shortcutting"
        if polish_seconds <= 0 < shortcut_seconds:
            return f"{cut}, without polishing"
        return f"{cut} then {pol}"

    def draw(self, scale: float) -> tuple[float, float, float]:
        """``(low, span, exponent)`` in scene units, ready for the sampling loop."""
        lo = max(self.min_mm, 0.0) * scale
        hi = max(self.max_mm, self.min_mm) * scale
        return lo, hi - lo, max(self.exponent, 1e-6)


def polish(model: "MotionModel", path: list[np.ndarray], *, time_budget: float = 5.0,
           rng: np.random.Generator | None = None,
           relocate: Relocation | None = None,
           keep: list[int] | None = None,
           holds: list | None = None,
           log=None) -> list[np.ndarray]:
    """Remove and relocate waypoints of the reduced path, judged on penalised time.

    The passes before this one work on a densified path, where a point is a sampling
    artefact and the honest measure of a change is cruise time.  Here every point is one
    the robot will really stop at, so the measure is the full stop-to-stop time, ramps
    included -- and a waypoint that buys nothing is now visibly expensive rather than free.
    Two moves, applied to interior waypoints only, since the endpoints belong to the
    locators either side:

    * **remove** -- drop a waypoint when going straight past it is quicker under the
      penalty than stopping at it.  Ignoring the penalty this is always true, so what it
      really tests is whether the corner was bought for clearance or is just left over.
    * **relocate** -- displace a waypoint and keep it if the pair of moves through it gets
      quicker.  This is the move that can unpick a cluster the removal test alone cannot:
      shifting a point away from a panel can be what makes its neighbour droppable, so a
      removal sweep follows every accepted relocation.  How far it displaces, and how
      that distance is drawn between the bounds, is ``relocate``.

    ``simplify`` already applies the same removal test greedily, so this is a second,
    non-greedy opinion on it rather than the first -- what is new here is the relocation,
    and the sweep that follows it.  Every replacement is collision checked before it is
    kept, so the result stays traversable.

    ``Relocation.min_attempts`` is a floor on the sampling loop that outlasts the clock:
    the pass keeps drawing until it has made that many attempts however long they take.
    A relocation is a random draw, so a budget that expires early does not return a route
    judged and kept -- it returns one barely sampled, and on a slow leg, where each
    attempt costs a collision check along a Cartesian line, that is exactly where the
    clock runs out first.  The floor is what stops the pass being quietly skipped on the
    legs that most need it.

    What it does not override is a caller declining the pass.  ``time_budget <= 0`` is not
    a clock that ran out; it is ``--no-shortcut``, or a leg during the search, whose
    refinement is deferred until every segment has been searched and which may yet be
    discarded.  Those return untouched, and the leg that is kept meets the floor when it is
    really refined, by ``_refine_runs``.

    ``keep`` are waypoints that may be relocated but never removed -- flexible vias -- and
    it is rewritten in place to where they stand in the route returned.  They are drawn
    for relocation like any other interior waypoint, and this is the one pass that moves
    them.  ``holds`` is a test per kept point, or ``None``: a relocation of one that fails
    it is not offered, which keeps a via taught a configuration in it.
    """
    keep = keep if keep is not None else []
    if len(path) < 3 or time_budget <= 0:
        return [np.asarray(p, dtype=float).copy() for p in path]
    kept = list(keep)
    holds = list(holds or [])

    cell = model.cell
    rng = rng or np.random.default_rng(1)
    # Hoisted out of the loop: this draws tens of thousands of times against a budget
    # measured in seconds, and a flat draw should not pay for a power that does nothing.
    relocate = relocate or Relocation()
    low, span, exponent = relocate.draw(cell.man.scale)
    floor = max(0, int(relocate.min_attempts))
    # Attempts in place of the clock where set; the floor still holds if it is the larger.
    limit = max(0, int(relocate.polish_attempts))
    flat = abs(exponent - 1.0) < 1e-9
    pts = [np.asarray(p, dtype=float).copy() for p in path]
    fac = [model.penalty_factor(p) for p in pts]
    # Stop-to-stop, ramps included: every point here is one the robot really stops at.
    costs = [model.cost(pts[i], pts[i + 1], fa=fac[i], fb=fac[i + 1], stops=True)
             for i in range(len(pts) - 1)]
    before = sum(costs)
    started = time.time()
    deadline = started + time_budget
    dropped = moved = moved_kept = tried = 0
    progress: list[tuple[int, float, float]] = []
    # Waypoints already shown not worth removing, by the three states the question is
    # about.  A sweep follows every relocation that is kept and asks it of every interior
    # point, but a relocation moves one point and so changes the answer for at most three
    # of them -- the one moved and its neighbours.  The rest are the same three states,
    # the same check along the same curve and the same comparison as last time, and each
    # is a whole move swept end to end to be told so again.
    keeps: set[tuple[bytes, bytes, bytes]] = set()

    def unfinished() -> bool:
        """Whether the pass may keep working: the floor outranks the clock."""
        if limit > 0:
            return tried < max(limit, floor)
        return tried < floor or time.time() < deadline

    def drop_sweep() -> None:
        nonlocal dropped, kept
        k = 1
        # Under the same rule as the sampling loop, so that a relocation accepted past
        # the deadline still gets the removal sweep the pass promises follows every one.
        # Counting attempts, every sweep runs to the end: it is bounded by the points, and
        # the attempt that earned it has already been counted.
        while k < len(pts) - 1 and (limit > 0 or unfinished()):
            if k in kept:
                k += 1
                continue
            triple = (pts[k - 1].tobytes(), pts[k].tobytes(), pts[k + 1].tobytes())
            if triple in keeps:
                k += 1
                continue
            if model.refuses(pts[k - 1], pts[k + 1], [pts[k]]):
                keeps.add(triple)
                k += 1
                continue
            direct = model.check_and_cost(pts[k - 1], pts[k + 1], fa=fac[k - 1],
                                          fb=fac[k + 1], stops=True)
            if direct is None or direct >= costs[k - 1] + costs[k] - 1e-9:
                keeps.add(triple)
                k += 1
                continue
            del pts[k], fac[k]
            costs[k - 1:k + 1] = [direct]
            dropped += 1
            kept = [m - 1 if m > k else m for m in kept]
            # Deliberately not advancing: the point that has just moved into k is now next
            # to a different neighbour and deserves its own test.

    drop_sweep()
    if dropped:
        progress.append((0, time.time() - started, sum(costs)))
    while unfinished() and len(pts) > 2:
        tried += 1
        k = int(rng.integers(1, len(pts) - 1))
        # Drawn in joint space but scaled through the cell's joint weights, so an attempt
        # moves the tool about as far whichever joints it happens to use.
        direction = rng.normal(size=len(pts[k]))
        reach = float(np.linalg.norm(direction * cell.weights))
        if reach <= 0.0:
            continue
        x = float(rng.random())
        step = low + span * (x if flat else x ** exponent)
        candidate = np.clip(pts[k] + direction * (step / reach),
                            cell.lower, cell.upper)
        if not cell.within_limits(candidate) or cell.in_stop_band(candidate):
            continue
        if k in kept:
            i = kept.index(k)
            if i < len(holds) and holds[i] is not None and not holds[i](candidate):
                continue
        # Unpenalised time is a lower bound on penalised time, so this rejects most
        # candidates before paying for a collision check or a clearance query.  It has to
        # be ``bound_time`` rather than ``move_time`` to keep that promise: the latter
        # settles the move's profile, which measures the candidate's clearance -- the
        # dearest query there is, spent on a point that is usually about to be discarded.
        budget = costs[k - 1] + costs[k]
        if (model.bound_time(pts[k - 1], candidate)
                + model.bound_time(candidate, pts[k + 1])) >= budget - 1e-9:
            continue
        if (model.refuses(pts[k - 1], candidate, [pts[k]])
                or model.refuses(candidate, pts[k + 1], [pts[k]])):
            continue
        f = model.penalty_factor(candidate)
        first = model.check_and_cost(pts[k - 1], candidate, fa=fac[k - 1], fb=f,
                                     stops=True)
        if first is None:
            continue
        second = model.check_and_cost(candidate, pts[k + 1], fa=f, fb=fac[k + 1],
                                      stops=True)
        if second is None:
            continue
        if first + second >= budget - 1e-9:
            continue
        pts[k], fac[k] = candidate, f
        costs[k - 1], costs[k] = first, second
        moved += 1
        moved_kept += k in kept
        drop_sweep()
        progress.append((tried, time.time() - started, sum(costs)))

    keep[:] = kept
    stagetrace.note(_progress_note("polish", before, progress, tried,
                                   time.time() - started))
    if log:
        after = sum(costs)
        gain = 100.0 * (1.0 - after / before) if before > 0 else 0.0
        over = time.time() - deadline
        held = (f", held past its {time_budget:g}s budget by {over:.1f}s to reach the "
                f"{floor}-attempt floor" if over > 0.05 and floor and not limit else "")
        # ``dropped`` counts waypoints and ``moved`` counts moves, so one noun cannot
        # carry both: a point is deleted once and gone, while the index to relocate is
        # drawn afresh every attempt and the same point is improved again and again.
        # This read "relocated 20 waypoints" of a four-point route, which has two
        # interior points to draw from.  Phrased as kept-from-attempts to match
        # ``shortcut``, which counts the same way.
        of_kept = (f" ({moved_kept} of a flexible via)" if kept else "")
        log(f"      polish: dropped {dropped} waypoints and kept {moved} "
            f"relocations{of_kept} from {tried} attempts, penalised time "
            f"{before:.2f} -> {after:.2f} s "
            f"({gain:.0f}% better), {len(pts)} points{_last_gain(progress)}{held}"
            + (f", {time.time() - started:.1f}s" if limit else ""))
    return pts


# How far past the edge of the stop band ``clear_stop_band`` tries putting joint 5, in
# degrees, nearest first.  The first clears the edge by enough not to read as inside it
# after rounding; the others are there for when the move off the edge is blocked.
STOP_BAND_NUDGES_DEG = (0.5, 5.0, 15.0)


def clear_stop_band(model: "MotionModel", path: list[np.ndarray],
                    log=None, keep: list[int] | None = None,
                    holds: list | None = None) -> list[np.ndarray]:
    """Take every interior waypoint out of the joint 5 stop band, or refuse the route.

    The band constrains where the robot may **stop**, not where it may travel, so the
    searches and the dense fill never hear of it and this runs on the reduced path, where
    every point is a stop.  ``simplify`` and ``polish`` already avoid choosing one inside
    the band; this is for the ones they could not avoid.  The ends belong to the locators
    either side and are left alone.

    Each offender gets two repairs, and the cheaper of those that work is kept:

    * **remove** -- go straight past it, if the move is clear and ``refuses`` allows it.
      Unlike ``polish``'s removal this is kept even when it costs time.
    * **nudge** -- set joint 5 just outside the band, on the side it is already on first,
      and keep its other joints.  Both moves through it are checked and costed along the
      path their profile gives them, and a nudge ``refuses`` rejects is not offered.

    Neither working is a ``PlanningError``, which the caller treats like any other failed
    route: the next gun opening, the next fallback pose.

    ``keep`` are flexible vias, rewritten in place to where they stand in the route
    returned.  One in the band may be nudged but not removed, and where it cannot be
    nudged it stays where it is rather than refusing the route: as a fixed locator it would
    have been an end, which this pass leaves alone, and being flexible should not make a
    route worse off than that.  ``holds`` is a test per kept point, or ``None``, and a
    nudge of one that fails it is not offered -- a via taught a configuration stays in it,
    and in the band if no nudge keeps it there.
    """
    keep = keep if keep is not None else []
    cell = model.cell
    if cell.stop_band_rad <= 0.0 or len(path) < 3:
        return path
    pts = [np.asarray(p, dtype=float).copy() for p in path]
    kept = list(keep)
    holds = list(holds or [])
    removed = nudged = held = 0
    k = 1
    while k < len(pts) - 1:
        q = pts[k]
        if not cell.in_stop_band(q):
            k += 1
            continue
        a, b = pts[k - 1], pts[k + 1]
        fa, fb = model.penalty_factor(a), model.penalty_factor(b)
        hold = None
        if k in kept:
            i = kept.index(k)
            hold = holds[i] if i < len(holds) else None
        options = []                            # (cost, replacement or None to remove)
        if k not in kept and not model.refuses(a, b, [q]):
            direct = model.check_and_cost(a, b, fa=fa, fb=fb, stops=True)
            if direct is not None:
                options.append((direct, None))
        side = 1.0 if float(q[STOP_BAND_JOINT]) >= 0.0 else -1.0
        for sign in (side, -side):
            found = None
            for extra in STOP_BAND_NUDGES_DEG:
                candidate = q.copy()
                candidate[STOP_BAND_JOINT] = sign * (cell.stop_band_rad
                                                     + np.deg2rad(extra))
                if not cell.within_limits(candidate):
                    break                       # further out on this side is no better
                if hold is not None and not hold(candidate):
                    continue
                if (model.refuses(a, candidate, [q])
                        or model.refuses(candidate, b, [q])):
                    continue
                f = model.penalty_factor(candidate)
                first = model.check_and_cost(a, candidate, fa=fa, fb=f, stops=True)
                if first is None:
                    continue
                second = model.check_and_cost(candidate, b, fa=f, fb=fb, stops=True)
                if second is None:
                    continue
                found = (first + second, candidate)
                break
            if found is not None:
                options.append(found)
                break                           # the nearer side worked
        if not options and k in kept:
            held += 1
            k += 1
            continue
        if not options:
            raise PlanningError(
                f"waypoint {k} of {len(pts)} stops with joint 5 at "
                f"{np.rad2deg(float(q[STOP_BAND_JOINT])):.1f} deg, inside the "
                f"+/-{np.rad2deg(cell.stop_band_rad):g} deg stop band, and can neither "
                f"be removed nor moved out of it")
        _, replacement = min(options, key=lambda o: o[0])
        if replacement is None:
            del pts[k]
            kept = [m - 1 if m > k else m for m in kept]
            removed += 1                        # the point now at k is tested next
        else:
            pts[k] = replacement
            nudged += 1
            k += 1
    keep[:] = kept
    if log and (removed or nudged or held):
        log(f"      stop band: removed {removed} and moved {nudged} waypoints holding "
            f"joint 5 within {np.rad2deg(cell.stop_band_rad):g} deg of zero, "
            f"{len(pts)} points"
            + (f"; {held} flexible via{'' if held == 1 else 's'} left in it, being "
               f"impossible to move out" if held else ""))
    return pts


# What the stand-off pass tries, as (how much wider the gun is opened, what share of that
# increase is taken out of the tool's own approach).  A share of 0 spends the whole
# increase on the moving electrode and leaves the fixed one where the panel had it; 1
# spends all of it on the fixed electrode and leaves the moving one where it was; 0.5 opens
# the gap symmetrically about the weld, which is usually what the geometry wants.
#
# Written as a share rather than as a distance so the two stay coherent once the opening is
# put on the ``--gun-opening-round-mm`` grid: an increase that lands at 3 mm rather than 5
# is still split evenly at 1.5 mm.  On the grid, where a declared opening normally sits,
# the four read as +5/0, +5/2.5, +5/5 and +10/5 mm.
STAND_OFF_TRIALS: tuple[tuple[float, float], ...] = (
    (5.0, 0.0), (5.0, 0.5), (5.0, 1.0), (10.0, 0.5))

# How far a waypoint's joints may travel for the few millimetres its tool is asked to.
# Inverse kinematics is a local solve from the state itself, so a solution this far off it
# is another arm or wrist branch rather than the same pose backed off, and installing one
# would put a reconfiguration in the middle of a route that has already been checked.
STAND_OFF_JUMP_RAD = 0.1


@dataclass
class StandOff:
    """Settings for the pass that buys air around the tool with a wider gun.

    Carried as an object rather than as loose arguments for the same reason ``gun`` and
    ``relocate`` are: it rides through four functions untouched, and ``None`` is how a
    caller declines the pass altogether.
    """
    enabled: bool = True
    round_mm: float = 0.0
    trials: tuple[tuple[float, float], ...] = STAND_OFF_TRIALS


def _open_axis(man) -> np.ndarray | None:
    """Unit vector in the TCP's own frame along which the moving electrode opens.

    The gun joint and the TCP are both rigid to the flange, so this is a constant of the
    gun rather than of the pose, and it is read off the manifest's captured state.  A
    revolute gun swings its electrode about the joint axis, so the direction at the TCP is
    the tangent there -- ``axis x (tcp - anchor)``, signed by whichever way the limits
    allow travel -- and a prismatic one slides along the axis itself.

    Derived rather than assumed so that a gun mounted another way needs no code change.
    Measured on the supplied cell it comes out as the tool's own +z to within 1.2e-4, which
    is the axis ``--weld-shift-mm`` already backs a weld off along; that agreement is worth
    knowing but it is not something to rely on.

    ``None`` where there is no gun joint, or where the TCP sits on the joint axis and so
    has no tangent to open along, which leaves the caller to skip the pass rather than
    retreat in a direction nothing chose.
    """
    j = man.gun_joint
    if j is None:
        return None
    T = np.array(man.tcp_world_pose, dtype=float)
    axis = j.unit_axis * j.open_sign
    if j.is_prismatic:
        world = axis
    else:
        world = np.cross(axis, T[:3, 3] - np.array(j.anchor_world, dtype=float))
    norm = float(np.linalg.norm(world))
    if norm <= 0.0:
        return None
    return T[:3, :3].T @ (world / norm)         # world -> tool frame


def _retreat_path(cell: Cell, path: list[np.ndarray], mm: float, axis: np.ndarray
                  ) -> tuple[list[np.ndarray], int]:
    """``path`` with every waypoint but its two ends backed off ``mm`` along ``-axis``.

    The ends do not move.  They are the locators the leg runs between, and one of them is
    usually the weld itself: the pose it was placed at is the one the study asked for, and
    the stand-off it already has is ``--weld-shift-mm``'s to give.

    A waypoint whose retreated pose has no solution, or whose solution is further than
    ``STAND_OFF_JUMP_RAD`` from the state it came from, keeps the state it had.  The
    candidate is validated and priced as one whole path either way, so a route that is
    mostly backed off is still a real route and worth scoring; dropping the trial over one
    waypoint at a reach limit would throw away the air gained at the other forty.  Called
    with the trial's own opening already in force, so the collision screen inside
    ``solve_pose`` reads the tip where the trial puts it.

    **Solved with ``avoid_stop_band``**, which is what that flag is for: every point this
    touches is a waypoint, and a waypoint is a stop.  Without it a band solution won on
    nearness like any other, so this was the one pass that could move an existing waypoint
    *into* the band -- ``polish`` refuses such a relocation outright, and ``shortcut`` only
    installs interior states ``simplify`` may decline to anchor.  The reason the flag is
    left off elsewhere does not apply here: that is for a solve tracking a line, whose
    stations have to stay on the branch they started on, where this retreats each waypoint
    on its own.  It is a preference and not a guarantee -- ``solve_pose`` still returns a
    band solution when it finds nothing else -- and it cannot make a trial fail: a
    non-band solution further from the seed simply trips ``STAND_OFF_JUMP_RAD`` and the
    waypoint keeps the state it had, which is the same fallback as a pose that will not
    solve at all.  ``clear_stop_band`` remains the gate; this stops feeding it work.
    """
    out = [np.asarray(path[0], dtype=float)]
    held = 0
    for state in path[1:-1]:
        q = np.asarray(state, dtype=float)
        T = cell.pose_mm(q)
        T[:3, 3] -= mm * (T[:3, :3] @ axis)
        got = cell.solve_pose(T, [q], avoid_stop_band=True)
        if got is None or float(np.max(np.abs(got - q))) > STAND_OFF_JUMP_RAD:
            held += 1
            out.append(q)
            continue
        out.append(got)
    out.append(np.asarray(path[-1], dtype=float))
    return out, held


def _stand_off(cell: Cell, path: list[np.ndarray], *, opening: float | None,
               settings: "StandOff | None", gun: "GunPreference | None",
               zone: "LinearZone | None", check_step: float,
               deadline: "Deadline | None" = None, log=print
               ) -> tuple[list[np.ndarray], float | None]:
    """Trade a wider gun and a little tool stand-off for air around the whole route.

    Run after the route has been shortened and reduced and **before it is polished**,
    which is the last pass that will reshape it.  A trial moves every interior waypoint at
    once and changes the gun under all of them, so putting it here means polish judges the
    route as it will really be flown rather than one the gun has since moved out from
    under.  Nothing before this point is wasted either: the trials are offered the reduced
    route, so they are not re-deciding cuts that are already settled.

    Each trial opens the gun wider and takes some share of that increase out of the tool's
    approach -- see ``STAND_OFF_TRIALS``.  The two halves are one movement of the gap: the
    opening backs the moving electrode off the panel, and the retreat backs the fixed one
    off, so a half share opens the gap about the weld and a full one leaves the moving
    electrode where it already was.

    **What decides between them is the number every other candidate in this program is
    ranked on**: ``_path_cost`` with the gun's own weight applied.  So the air bought is
    priced by the clearance penalty, the wider gun is charged by ``GunPreference``, and a
    trial is kept only where the first outweighs the second.  That is also what makes the
    pass self-limiting: a transit in open air has no clearance penalty to reduce, every
    trial costs it the gun weight and nothing else, and the route it was planned with wins
    by construction.

    Against the defaults, the trade is worth making where a route really does run close.
    The curve in force is :class:`SteppedPenalty`, ``--stepped-penalty`` being on by
    default, so a state at 5 mm is charged 4.50x and the same state 2.5 mm further out
    1.41x -- 69% off the time spent there, against the 1.5% the gun weight adds for 5 mm of
    a 164 mm travel.  (Recomputed 2026-11-26 for the stepped defaults set on 2026-11-05;
    the 5.43x and 3.79x quoted here before were the curve as it stood until then.)  The
    power curve spreads its range over 100 mm, where the stepped one spends all of it
    inside 10.

    Returns the route to carry on with and the opening to fly it at.  The opening is part
    of the answer: the retreat and the opening are one trade, and shipping the backed-off
    route at the opening it was planned at would put the tip back where it started and
    leave a route priced on a geometry it is not flown in.
    """
    if settings is None or not settings.enabled or opening is None:
        return path, opening
    if len(path) < 3 or not cell.gun_joint_name:
        # Two points have no interior waypoint to retreat, and a cell with no gun joint has
        # no opening to widen and no moving electrode to back away from.
        return path, opening
    axis = _open_axis(cell.man)
    if axis is None:
        return path, opening
    if deadline is not None and deadline.expired:
        # There is a valid route in hand and this only improves it, so it is dropped whole
        # rather than clamped -- a trial that is not priced against the others proves
        # nothing, and the pass has no budget of its own to cut.
        log("      not standing the tool off: the segment clock has run out")
        return path, opening

    widest = float(cell.man.gun_opening_max)

    def price(states: list[np.ndarray], value: float) -> float | None:
        """This route flown at this opening: its cost, or ``None`` where it will not fly.

        Checked move by move under the profile the band gives it at *that* opening, which
        is the derivation ``_split_runs`` will make and ``_verify_runs`` will check.
        Deriving is right here and wrong in ``_retune_opening``: no split has happened yet,
        so there is nothing settled for a derived profile to contradict.

        A fresh ``MotionModel`` per opening, and not the caller's.  Its near and reach
        caches are keyed on the state alone, and the whole point of moving the gun is that
        a state reads differently with the tip somewhere else -- the cell's own caches are
        keyed on the gun value and need no such care, but this one would serve the answers
        it learned at the opening before.
        """
        with cell.gun_opening(value):
            model = MotionModel(cell, max_step=check_step, zone=zone)
            for a, b in zip(states, states[1:]):
                if model.blocked(a, b):
                    return None
            return _path_cost(cell, states, check_step, zone=zone,
                              gun=gun, opening=value)[0]

    t0 = time.time()
    was = price(path, opening)
    if was is None:
        # The route was verified at this opening as it was built, so this should not
        # happen.  Reported rather than raised: the route is the caller's to verify, and a
        # trial installed over one that does not stand up would hide where the fault is.
        log(f"      not standing the tool off: the route does not price at the "
            f"{opening:g} mm it was planned at")
        return path, opening

    best, best_cost, won = path, was, None
    tried, seen = 0, set()
    for extra, share in settings.trials:
        if deadline is not None and deadline.expired:
            break
        value = snap_opening(opening + extra, settings.round_mm, widest)
        gained = value - opening
        if gained <= OPENING_TOL_MM:
            continue                    # the gun has no travel left to give
        back = gained * float(share)
        key = (round(value, 6), round(back, 6))
        if key in seen:
            continue                    # two trials the cap or the grid has made one
        seen.add(key)
        with cell.gun_opening(value):
            states, held = ((path, 0) if back <= 0.0
                            else _retreat_path(cell, path, back, axis))
        cost = price(states, value)
        tried += 1
        if cost is None:
            continue
        if cost < best_cost:
            best, best_cost, won = states, cost, (value, back, held)

    note = (f"{tried} of {len(settings.trials)} trial"
            f"{'' if len(settings.trials) == 1 else 's'} in {time.time() - t0:.1f}s")
    if won is None:
        log(f"      keeping the route and the gun as planned: nothing cheaper than "
            f"{was:.2f} s over {note}")
        return path, opening
    value, back, held = won
    # ``held`` is both refusals together -- no solution and a branch flip -- since what
    # the reader needs is how much of the route really moved.
    stuck = f", {held} of them left where they were" if held else ""
    log(f"      standing the tool off: the gun at {value:g} mm rather than {opening:g}, "
        f"the approach backed off {back:.2f} mm over {len(best) - 2} waypoints{stuck}; "
        f"cost {best_cost:.2f} s against {was:.2f} s, over {note}")
    return best, value


def _stop_cost(model: "MotionModel", path: list[np.ndarray]) -> float:
    """What a polished route costs, stop to stop, under the penalty.

    The same sum ``polish`` itself works against, recomputed here so that several attempts
    can be ranked against one another on one measure rather than on each attempt's own
    report of itself.  It is arithmetic over the penalty factors and nothing is collision
    checked: every path offered here has already been checked by the attempt that built
    it, every replacement in it one at a time.
    """
    factors = [model.penalty_factor(p) for p in path]
    return sum(model.cost(path[i], path[i + 1], fa=factors[i], fb=factors[i + 1],
                          stops=True)
               for i in range(len(path) - 1))


def _refine(model: "MotionModel", path: list[np.ndarray], *, shortcut_seconds: float,
            polish_seconds: float, relocate: "Relocation | None" = None,
            anchors: list[int] | None = None,
            opening: float | None = None, stand_off: "StandOff | None" = None,
            gun: "GunPreference | None" = None,
            check_step: float | None = None,
            deadline: "Deadline | None" = None, seed: int = 0,
            keep: list[int] | None = None,
            holds: list | None = None,
            log=print) -> tuple[list[np.ndarray], float | None]:
    """The whole post-processing chain, in the order the passes need to run.

    Shortcutting reshapes the route while it is still dense, reduction picks which of those
    points are actually worth stopping at, and polishing then judges those stops under the
    time they really cost.

    Both budgets are zero on every leg during the search: the planner defers the shortcut
    and polish until every segment has been searched (``toolpath._refine_pending``), and a
    leg found during the search may yet be discarded for the next candidate.  The leg that
    ships is refined then, by ``_refine_runs``, so the pass is deferred rather than skipped
    -- and it says so, since "0s, both spent in full" reads as a budget that was consumed.

    ``_stand_off`` runs between reducing and polishing, and is the one pass here that can
    change what the leg is *flown* at as well as where it goes, so the opening comes back
    with the route.  It is gated on the polish budget rather than on its own switch alone:
    a leg deferring its refinement is one that may yet be discarded, and the trials are
    worth paying for once, on the leg that will ship.

    ``keep`` are waypoints of ``path`` that every pass must leave in the route -- the
    flexible vias of a route joined across them -- and it is rewritten in place to where
    they stand in the route returned.  ``polish`` may relocate them and the stand-off may
    back them off with the rest; nothing may delete them.  ``holds`` runs alongside it, one
    test or ``None`` per kept point, which the passes that move a kept point respect --
    see ``_refine_chain``.
    """
    keep = keep if keep is not None else []
    if shortcut_seconds <= 0 and polish_seconds <= 0:
        log(f"      leaving {len(path)} points unrefined for now: no budget at this "
            f"stage, and the route may yet be discarded")
    else:
        log(f"      refining {len(path)} points: up to "
            f"{(relocate or Relocation()).limits_note(shortcut_seconds, polish_seconds)}")
    # ``seed`` is what makes a second attempt at the same leg a different attempt.  Both
    # passes here draw -- shortcut picks the stretch to cut, polish the waypoint to move --
    # and both default to a fixed generator, so without this a repeat would walk the same
    # draws to the same answer and the caller would be ranking a route against itself.
    # 0 is what each pass uses on its own, so a single attempt is what it always was.
    improved = shortcut(model, path, time_budget=shortcut_seconds, anchors=anchors,
                        attempts=(relocate or Relocation()).shortcut_attempts,
                        rng=np.random.default_rng(seed), keep=keep, log=log)
    stagetrace.stage("shortcut", model, improved)
    reduced = simplify(model, improved, log=log, keep=keep)
    stagetrace.stage("simplify", model, reduced)
    chosen = opening
    if polish_seconds > 0:
        reduced, chosen = _stand_off(
            model.cell, reduced, opening=opening, settings=stand_off, gun=gun,
            zone=model.zone,
            check_step=model.max_step if check_step is None else check_step,
            deadline=deadline, log=log)
        if not _same_opening(chosen, opening):
            # The gun stays where the trial put it for the rest of the refinement: polish,
            # the stop-band clearing and the split all have to read the route as it will be
            # flown.  Set rather than entered as a context, because what has to outlive
            # this function is exactly the change -- the caller's own ``gun_opening`` block
            # is what puts the leg's opening back when the leg is done with.
            model.cell.set_gun_opening(chosen)
            # And a new model for it.  The near and reach caches are keyed on the state
            # alone, so the old one would answer the band's question with what it learned
            # at the opening before -- which is the whole thing the gun has just moved.
            fresh = MotionModel(model.cell, max_step=model.max_step, zone=model.zone,
                                pinned=model.pinned)
            # The caches go, which is the whole point of rebuilding.  The refusal tallies
            # are the run's own record of what the rules did and are not the gun's to
            # reset -- both passes that fill them have already run by this point, so
            # leaving them behind reported zero for a rule that had bitten.
            fresh.overreach_refusals = model.overreach_refusals
            fresh.reorient_refusals = model.reorient_refusals
            model = fresh
        stagetrace.stage("stand off", model, reduced)
    polished = polish(model, reduced, time_budget=polish_seconds, relocate=relocate,
                      rng=np.random.default_rng(seed + 1), keep=keep, holds=holds,
                      log=log)
    stagetrace.stage("polish", model, polished)
    # Outside the budgets on purpose: a route refined with none still ships its stops.
    cleared = clear_stop_band(model, polished, log=log, keep=keep, holds=holds)
    stagetrace.stage("stop band", model, cleared)
    if log and model.overreach_refusals:
        log(f"      {model.overreach_refusals} replacements refused for starting linear "
            f"motion beyond {model.zone.reach_mm:g} mm of clearance")
    if log and model.reorient_refusals:
        log(f"      {model.reorient_refusals} replacement"
            f"{'' if model.reorient_refusals == 1 else 's'} refused for turning the tool "
            f"past {model.zone.reorient_deg:g} deg in one straight move")
    if log:
        for line in _profile_notes(model, cleared):
            log(f"      {line}")
    return cleared, chosen


def _profile_notes(model: "MotionModel", path: list[np.ndarray]) -> list[str]:
    """What the two linear-motion rules left in a finished route, for the run log.

    Read off the route rather than tallied as the passes ran, and for opposite reasons.
    The turn rule is not a refusal at all -- it is part of the profile, so what it does
    shows up as the shape of the route and not as a count of candidates turned away, and
    the only honest way to report it is to look at what shipped.  The reorientation line
    is the other way about: a cap that is working reports nothing here, because every such
    move was refused as it was proposed, so a line here means one arrived with the route
    and no replacement was ever offered that would have removed it.
    """
    if model.zone is None:
        return []
    out: list[str] = []
    turned = sum(1 for a, b in zip(path, path[1:])
                 if (model.near(a) or model.near(b)) and model.crosses_turn(a, b))
    if turned:
        out.append(f"{turned} near move{'' if turned == 1 else 's'} flown as joint motion "
                   f"for changing a joint's turn number")
    if model.zone.reorient_rad > 0.0:
        over = sum(1 for a, b in zip(path, path[1:])
                   if model.motion(a, b) == LIN and model.over_reorients(a, b))
        if over:
            out.append(f"{over} straight move{'' if over == 1 else 's'} "
                       f"turn{'s' if over == 1 else ''} the tool past "
                       f"{model.zone.reorient_deg:g} deg; no replacement may create one, "
                       f"so it arrived with the route")
    return out


def _resample(cell: Cell, a: np.ndarray, b: np.ndarray, step: float) -> list[np.ndarray]:
    """Points strictly between a and b, spaced no further apart than ``step``."""
    n = max(1, int(np.ceil(float(np.max(np.abs(b - a))) / max(step, 1e-9))))
    return [a + (b - a) * (k / n) for k in range(1, n)]


def _thin(a: np.ndarray, points: list[np.ndarray], b: np.ndarray,
          step: float) -> list[np.ndarray]:
    """Enough of a chain to describe it at ``step``, and no more.

    ``plan_linear`` places a station every ``--check-step-mm`` of tool travel, which is
    far finer than the joint-space spacing the rest of the fill uses -- on a metre-long
    move, well over a hundred points against seven.  Handing all of them on would change
    how densely the route is sampled at the same time as changing which curve it is
    sampled along, and only the second is wanted here: what the passes were missing is
    candidate points that lie on the route, not more of them.

    So this applies ``_resample``'s own criterion -- largest joint delta since the last
    point kept -- walking the real curve instead of the chord.  A point within a step of
    the far end is dropped as well, so the fill cannot leave a step so short that it
    costs a stop for no distance.
    """
    out: list[np.ndarray] = []
    last = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    for q in points:
        q = np.asarray(q, dtype=float)
        if float(np.max(np.abs(q - last))) < step:
            continue
        if float(np.max(np.abs(b - q))) < step:
            continue
        out.append(q)
        last = q
    return out


def _fill(cell: Cell, model: "MotionModel | None", a: np.ndarray, b: np.ndarray,
          step: float) -> list[np.ndarray]:
    """Points strictly between ``a`` and ``b``, on the curve the robot will really fly.

    A joint move follows the joint chord and ``_resample`` describes it exactly.  A linear
    move does not: the tool runs a straight line in space and the joints come from inverse
    kinematics along it, so interpolating the chord puts the fill on a curve the route
    never passes through.

    That distinction was already respected everywhere a move is *checked* or *installed*,
    and nowhere the route is *sampled*, which left the optimisation passes drawing their
    candidate cut endpoints from states the robot does not visit.  Measured on a transit
    that withdrew 921 mm to cross between two welds 59 mm apart: cuts taken off the real
    line were clear and 46% cheaper than the route that shipped, and none of their
    endpoints existed in the chord-interpolated fill the pass was given.

    Falls back to the chord when the linear move will not validate.  Densifying is not the
    place to reject a route -- nothing here has ever done so, and ``_verify_runs`` sweeps
    the finished path along the path each move really takes -- so a stretch that cannot be
    flown linearly is filled as before and left to fail where failures are reported.

    The profile is asked of the model rather than taken from where the path came from,
    and the difference is the point.  Every solver's edges do have a known type -- OMPL
    only makes joint-space straight lines, and cannot make anything else -- but that is
    how the edge was *planned*, and ``_split_runs`` decides how it will be *flown* from
    where its ends sit.  An OMPL edge with both ends in the band ships linear.  On Path 1
    that is the whole route, and the edge in question has a blocked joint chord and a
    clear cartesian line: filling it on its provenance would sample a curve nothing can
    fly.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if float(np.max(np.abs(b - a))) <= step:
        # Nothing to fill in, so do not pay a chain to be told so.  This is the whole of a
        # cartesian-tree route, which arrives already dense -- its stations are one
        # ``--check-step-mm`` of tool travel apart, far inside one joint step -- and whose
        # states are the ones it validated.  Re-deriving them is what that planner keeps
        # its own edge states to avoid.
        return []
    if model is not None and model.motion(a, b) == LIN:
        points, _ = model.clear_path(a, b)
        if points is not None:
            return _thin(a, points, b, step)
    return _resample(cell, a, b, step)


def _densify_marked(cell: Cell, path: list[np.ndarray], step: float,
                    model: "MotionModel | None" = None
                    ) -> tuple[list[np.ndarray], list[int]]:
    """A solver's handful of states filled in, plus where the points it was given ended up.

    OMPL returns very few points -- four is typical -- and every pass downstream wants the
    route rather than the tree's nodes.  The spacing is the same ``--check-step-deg`` the
    checking uses, so consecutive points differ by less than anything here can resolve.

    The second return is the index in the dense list of each point of ``path``, in order.
    Those are the route's real waypoints; everything between them is fill.  Nothing
    downstream can tell the two apart from the geometry -- a filled point sits on the
    straight line between its neighbours, and so does a waypoint on a straight stretch --
    so a pass that needs to know has to be told here or not at all.

    ``model`` decides how each stretch is filled: given one, a move it judges linear is
    filled along the tool's line rather than the joint chord.  See :func:`_fill`.  Without
    one every stretch is a chord, which is what a caller with no profile in force wants.
    """
    out: list[np.ndarray] = [np.asarray(path[0], dtype=float)]
    marks = [0]
    for a, b in zip(path, path[1:]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        out.extend(_fill(cell, model, a, b, step))
        out.append(b)
        marks.append(len(out) - 1)
    return out, marks


def shortcut(model: "MotionModel", path: list[np.ndarray], *, time_budget: float = 2.0,
             rng: np.random.Generator | None = None,
             anchors: list[int] | None = None,
             attempts: int = 0,
             keep: list[int] | None = None,
             log=None) -> list[np.ndarray]:
    """Reshape a path to take less time, penalised for running close to the parts.

    ``simplify`` can only delete waypoints that a straight move already bypasses, so it
    never changes the route: a sampled path that swings the arm around the base to reach a
    point beside it keeps that swing.  This pass reshapes the route instead, by one move:

    * **cut** -- replace a stretch of path with the straight move between its ends, when
      that move is collision free and cheaper.  This is what removes gross detours.

    It used to offer a second move, **relocate**, which displaced one point of the dense
    path and kept it if the pair of steps through it got cheaper.  On a dense path that
    move cannot do the job it was there for, and the reason is the cost function rather
    than the geometry.  A step is charged at ``max`` of the factors at its two ends, so
    displacing a single point changes nothing unless that point is a *strict* local
    maximum of the penalty -- otherwise both maxima stay pinned by the neighbours it did
    not move, and the only effect is the extra travel of a detour out and straight back,
    which the triangle inequality guarantees loses.  The points are a collision-check step
    apart and clearance varies smoothly over that distance, so strict local maxima are
    rare and shallow.  Measured on a real leg it kept 1 of some 15 draws while cuts kept 8
    of 15, and each losing draw still paid for its collision checks.  ``polish`` keeps its
    own relocation, where the points are real stops far enough apart for one to move
    independently of its neighbours, and there it earns its place.

    Cost is **time**, under the same joint velocity limits the output is scheduled with, so
    a wide J1 excursion is cut before a wrist rotation that covers the same angle far
    faster; time spent near a panel is multiplied by the clearance penalty in force --
    :class:`~weldpath.penalty.SteppedPenalty` by default.

    The path is densified first, so changes can land between the planner's own waypoints
    instead of only at them -- which is also why this pass counts *cruise* time and leaves
    the ramps to :func:`simplify`.  A densified point is a sampling artefact, not a stop
    the robot will make, so charging it a full acceleration ramp would score the route by
    how finely it happened to be sampled and make every cut look good regardless of where
    it went.  Cruise time is unchanged by subdivision, so this pass judges the route's
    shape and ``simplify`` judges how many stops it needs.

    ``anchors`` says which entries of ``path`` are real waypoints rather than fill, for
    the caller that densified before calling.  It matters only under the penalty's
    ``whole_move`` rule, where the unit being charged is a move between waypoints and not
    a sub-step, so the pass has to know where one move ends and the next begins.  Left
    unset, the points handed in are taken to be the waypoints, which is what they are when
    nobody has densified yet.

    Work is bounded by ``attempts`` cuts tried where that is above zero, and otherwise by
    ``time_budget`` seconds, which also decides whether the pass runs at all; the result
    is always collision free, since every replacement is checked before it is kept.

    ``keep`` are points of ``path`` no cut may delete, and it is rewritten in place to
    where they stand in the route returned.  No cut spans one, so this pass never moves
    them either -- ``polish`` is the pass that may -- and the route on each side of one is
    shortened as though it were an end.  Each is a waypoint, so an anchor too.
    """
    keep = keep if keep is not None else []
    if len(path) < 3 or time_budget <= 0:
        return [np.asarray(p, dtype=float).copy() for p in path]

    cell = model.cell
    max_step = model.max_step
    if anchors is None:
        dense, marks = _densify_marked(cell, path, max_step, model=model)
        keep[:] = [marks[k] for k in keep]
    else:
        # Already dense: densifying again would be a no-op that invalidated the indices.
        dense = [np.asarray(p, dtype=float) for p in path]
        marks = sorted({0, len(dense) - 1, *(int(m) for m in anchors)})
    marks[:] = sorted({*marks, *keep})

    # One clearance query per waypoint, cached: the geometry query dominates, so scoring a
    # candidate has to be arithmetic over remembered factors rather than fresh queries.
    penalised = model.penalised
    fac = [model.penalty_factor(p) if penalised else 1.0 for p in dense]

    # Which unit the penalty is charged over.  Per sub-step the anchors are irrelevant and
    # the cost is a plain sum; per move they decide where one charge ends and the next
    # begins, and the pass has to respect the same division the emitted route will have.
    whole = penalised and bool(getattr(cell.penalty, "whole_move", False))

    def step_cost(x: np.ndarray, y: np.ndarray, fx: float, fy: float) -> float:
        # Outside the factor, on the same footing as everywhere else it is charged.
        return model.cruise_time(x, y) * max(fx, fy) + model.crossing_penalty(x, y)

    def move_cost(i: int, j: int) -> float:
        """dense[i..j] as one move: its worst state prices the whole of it."""
        cross = sum(model.crossing_penalty(dense[k], dense[k + 1]) for k in range(i, j))
        secs = sum(model.cruise_time(dense[k], dense[k + 1]) for k in range(i, j))
        return secs * max(fac[i:j + 1]) + cross

    def span_cost(i: int, j: int) -> float:
        """Cost of dense[i..j], divided into moves the way the anchors divide it.

        ``i`` and ``j`` are boundaries whether or not they are anchors, which is what lets
        a caller ask for the cost of a region it is about to cut at.
        """
        if not whole:
            return sum(step_cost(dense[k], dense[k + 1], fac[k], fac[k + 1])
                       for k in range(i, j))
        bounds = [i] + [m for m in marks if i < m < j] + [j]
        return sum(move_cost(u, v) for u, v in zip(bounds, bounds[1:]))

    rng = rng or np.random.default_rng(0)
    before = span_cost(0, len(dense) - 1)
    started = time.time()
    deadline = started + time_budget
    tried = cuts = 0
    # Spans tried and refused since the route last changed.  A cut is a function of the
    # route and its two ends and of nothing drawn -- the line is tracked from a fixed
    # seed -- so a span that failed fails again, and re-drawing it buys nothing.  The
    # draw was with replacement, so on a short route a pass spent its budget re-asking.
    # Emptied whenever a cut is kept, since that moves the indices and every cost they
    # stand for.
    refused: set[tuple[int, int]] = set()
    progress: list[tuple[int, float, float]] = []
    exhausted = False

    while (tried < attempts if attempts > 0 else time.time() < deadline) and len(dense) > 2:
        # Half the attempts are aimed at a stop-band crossing while there is one to aim
        # at, and the aim quietly stops costing anything once there is not -- ``_band_span``
        # then finds nothing and the draw is the uniform one again.  Half rather than all
        # because the pass has two jobs here and no reason to prefer either: a route whose
        # band crossings are all forced would otherwise spend its whole budget proving it.
        span = (_band_span(model.cell, dense, rng)
                if rng.random() < BAND_CUT_SHARE else None)
        if span is None or span in refused or _straddles(span, keep):
            span = _open_span(rng, len(dense), refused, keep)
            if span is None:
                # Every span there is has been tried on the route as it stands.  The
                # clock has nothing left to buy, so it is handed back rather than spent.
                exhausted = True
                break
        tried += 1
        was = len(dense)
        if _try_cut(model, dense, fac, marks, rng, penalised, whole, span_cost,
                    span=span):
            cuts += 1
            # Nothing kept lies inside the span, so everything past its start is past
            # its end too, and moves by what the cut took out.
            keep[:] = [k if k <= span[0] else k + len(dense) - was for k in keep]
            refused.clear()
            progress.append((tried, time.time() - started,
                             span_cost(0, len(dense) - 1)))
        else:
            refused.add(span)

    spent = time.time() - started
    stagetrace.note(_progress_note("shortcut", before, progress, tried, spent))
    if log:
        after = span_cost(0, len(dense) - 1)
        gain = 100.0 * (1.0 - after / before) if before > 0 else 0.0
        detail = "penalised cruise time" if penalised else "cruise time"
        log(f"      shortcut: {cuts} cuts kept from {tried} attempts, "
            f"{detail} {before:.2f} -> {after:.2f} s ({gain:.0f}% better)"
            + _last_gain(progress)
            + (f"; stopped {spent:.1f}s into its "
               + (f"{attempts} attempts" if attempts > 0 else f"{time_budget:g}s")
               + ", every span of the route having been tried since the last cut"
               if exhausted else "")
            + (f", {spent:.1f}s" if attempts > 0 and not exhausted else ""))
    return dense


def _straddles(span: tuple[int, int], keep) -> bool:
    """Whether a cut of ``span`` would delete one of the points in ``keep``."""
    i, j = span
    return any(i < k < j for k in keep)


def _open_span(rng, n: int, refused: set[tuple[int, int]],
               keep: list[int] | None = None) -> tuple[int, int] | None:
    """A span ``(i, j)`` of an ``n``-point route not yet refused, or ``None`` if none is left.

    Uniform over the spans a cut could apply to, those with at least one point between
    their ends, which is what drawing two indices and discarding the unusable pairs gave
    before -- so nothing about which cuts are proposed changes, only that one already
    refused is not proposed again.

    ``keep`` are points no cut may delete -- a flexible via, joined into the route it sits
    on (see ``toolpath._refine_pending``).  A span with one strictly inside is not a span a
    cut could apply to, so it is neither drawn nor counted, and the draw stays uniform over
    the ones that are: the spans lying wholly within one stretch between kept points.

    Drawn by rejection while most spans are open, which is nearly always: a dense route
    of 150 points has eleven thousand of them and a pass tries a few hundred.  Listed
    outright once fewer than half are, so the last few are found without drawing for them.
    """
    bounds = sorted({0, n - 1, *(k for k in (keep or ()) if 0 < k < n - 1)})
    total = sum((b - a) * (b - a - 1) // 2 for a, b in zip(bounds, bounds[1:]))
    if len(refused) >= total:
        return None
    if 2 * len(refused) < total:
        while True:
            i, j = sorted(int(v) for v in rng.integers(0, n, size=2))
            if j - i >= 2 and (i, j) not in refused and not _straddles((i, j), bounds):
                return i, j
    left = [(i, j) for a, b in zip(bounds, bounds[1:])
            for i in range(a, b - 1) for j in range(i + 2, b + 1)
            if (i, j) not in refused]
    return left[int(rng.integers(len(left)))]


def _last_gain(progress: list[tuple[int, float, float]]) -> str:
    """When a pass last improved its route, for the end of its log line.

    The budgets are wall clock, and both passes spend theirs in full unless the shortcut
    runs out of spans to try, so the one figure a log could not give was how much of a
    budget was still buying anything.  A pass whose
    last gain came 20 s into 240 is saying its budget is twelve times what it used.
    """
    if not progress:
        return ""
    attempt, seconds, _cost = progress[-1]
    return f", the last gain at attempt {attempt}, {seconds:.1f}s in"


def _progress_note(name: str, before: float, progress: list[tuple[int, float, float]],
                   tried: int, spent: float) -> str:
    """Every gain of a pass as ``attempt@seconds=cost``, for the stage trace.

    The stage trace records a route before and after each pass and nothing of how the
    pass got from one to the other.  This is the whole of that in one line: which
    attempts were kept, when, and what the route cost after each -- the convergence curve,
    which is what a budget should be sized against and what no log carried.
    """
    steps = " ".join(f"{a}@{s:.1f}={c:.3f}" for a, s, c in progress) or "none"
    return (f"{name} progress, {tried} attempts in {spent:.1f}s from {before:.3f}: "
            f"{steps}")


# What share of ``shortcut``'s attempts are aimed at a stop-band crossing rather than
# drawn uniformly.  Half, because the pass has two jobs and nothing says which matters
# more on a given route: the aim costs nothing once no crossing can be cut -- ``_band_span``
# returns ``None`` and the draw is the uniform one -- so the share is only ever spent where
# there is something to spend it on.
BAND_CUT_SHARE = 0.5


def _band_span(cell: Cell, dense: list[np.ndarray], rng) -> tuple[int, int] | None:
    """A span of ``dense`` whose two ends straddle a joint 5 stop-band crossing, or ``None``.

    A waypoint in the band is what ``clear_stop_band`` has to remove or nudge, and what
    discards the route when it can do neither.  ``shortcut`` is the pass that can make the
    band states *not exist*, by replacing the stretch holding them -- but it draws its
    spans uniformly, so on a dense route of hundreds of states it almost never draws one.

    **The ends have to sit on the same side of the band, and that is not a heuristic.**  A
    joint move is ``a + t*(b - a)``, so joint 5 runs monotonically from one end to the
    other: if both ends are outside the band on the same side, no state of the replacement
    can be inside it, and the removal is guaranteed rather than hoped for.  Where the two
    ends straddle zero the replacement must cross through, and the cut achieves nothing.
    A linear move's stations come from inverse kinematics along the tool's line and are
    not monotone in any joint, so there the guarantee does not hold and the ``_try_cut``
    comparison is all there is -- which is why this aims the draw and decides nothing.

    So returning ``None`` is itself the diagnosis of a forced crossing: where joint 5
    crosses zero once and stays on the far side, no same-sided span straddles it, and no
    cut of any kind can remove the band states.  That is the case ``--finish-attempts``
    exists to stop the planner chasing.

    The minimal span is returned -- out to the nearest state outside the band on each side
    -- being both the likeliest to be collision free and the cheapest to check.  Width is
    left to the uniform draw, which is still running on the other attempts.

    Indices are read off ``dense`` as it stands, not cached: ``_try_cut`` splices the list,
    which shifts every index past a kept cut.  It is a pure arithmetic test per state, so a
    walk of the whole list is nothing beside the collision check an attempt is about to pay.
    """
    inside = [cell.in_stop_band(q) for q in dense]
    band = [k for k, hit in enumerate(inside) if hit]
    if not band:
        return None
    k = int(band[rng.integers(len(band))])
    i = k - 1
    while i >= 0 and inside[i]:
        i -= 1
    j = k + 1
    while j < len(dense) and inside[j]:
        j += 1
    if i < 0 or j >= len(dense) or j - i < 2:
        return None                     # the crossing runs off one end of the route
    a = float(dense[i][STOP_BAND_JOINT])
    b = float(dense[j][STOP_BAND_JOINT])
    if (a >= 0.0) != (b >= 0.0):
        return None                     # straddles zero: the crossing is forced
    return i, j


def _try_cut(model: "MotionModel", dense, fac, marks, rng, penalised, whole,
             span_cost, span: tuple[int, int] | None = None) -> int:
    """Replace dense[i..j] with the straight move between the ends, if that is cheaper.

    ``span`` names the stretch to try instead of drawing one uniformly -- see
    ``_band_span``, which aims some of the attempts at a stop-band crossing.  It changes
    only which cut is *proposed*: the comparison below is the same cost test either way, so
    an aimed cut that is dearer is rejected exactly as a drawn one would be.  This pass
    therefore cannot be made to install a band removal that costs time, and does not try.

    The comparison is made over the whole region between the anchors either side of the
    cut, not over ``i..j`` alone.  Under the per-sub-step rule those outer stretches are
    identical on both sides and cancel, leaving exactly the ``i..j`` comparison this pass
    has always made.  Under the whole-move rule they do not: a cut that swallows an anchor
    merges two moves into one, and the merged move is charged at the worst state of both,
    which is a cost the middle alone does not show.

    **A cut does not create anchors.**  It is tempting to make its two ends waypoints,
    since it installs a real straight move between them, but under the whole-move rule
    that turns the pass into a waypoint generator: adding a boundary can only ever lower
    the cost, because a maximum over part of a move is never above the maximum over all of
    it.  Measured on a straight stub route where no cut changes the geometry at all, the
    pass took 6 of them and reported the route 50% cheaper -- entirely by re-dividing it.
    Where the waypoints go is ``simplify``'s decision, made on stop-to-stop time where an
    extra stop costs a pair of ramps; this pass may only reshape the route between them.
    """
    i, j = span if span is not None else sorted(rng.integers(0, len(dense), size=2))
    if j - i < 2:
        return 0
    # How wide the comparison has to be.  Under the whole-move rule a cut that swallows an
    # anchor merges two moves, and the merged move is charged at the worst state of both,
    # which cannot be seen from i..j alone -- so the region runs out to the anchors either
    # side.  Under the per-sub-step rule cost is a plain sum over steps, so
    #
    #     span_cost(lo, hi) = span_cost(lo, i) + span_cost(i, j) + span_cost(j, hi)
    #
    # the outer stretches appear identically on both sides of every test below and cancel.
    # Widening there would cost four passes over roughly twice the ground for an answer
    # already in hand, and each step of a pass prices a move -- which on a linear leg is
    # forward kinematics.
    if whole:
        lo = max([m for m in marks if m <= i], default=0)
        hi = min([m for m in marks if m >= j], default=len(dense) - 1)
    else:
        lo, hi = i, j
    before = span_cost(lo, hi)
    # A lower bound on what the region can cost once cut, used to reject cheaply.  Two
    # things make it a bound rather than the answer: every factor is at least 1, so the
    # unpenalised cruise time of the direct move is a floor under its middle; and cutting
    # the region at i and j can only lower it, since a maximum over part of a move never
    # exceeds the maximum over the whole.  The real figure is taken below, after the
    # replacement exists.
    outer = span_cost(lo, i) + span_cost(j, hi) if whole else 0.0
    if outer + model.cell.cruise_time(dense[i], dense[j]) >= before - 1e-9:
        return 0
    if model.refuses(dense[i], dense[j], dense[i + 1:j]):
        return 0
    # The interior is asked of the model rather than interpolated here.  Under a linear
    # profile the check above runs along the Cartesian line, and joint-space points would
    # not lie on it: the pass would verify one curve and install another, leaving moves
    # that claim to be straight lines nobody ever checked.
    points, factors = model.clear_path(dense[i], dense[j], factors=penalised)
    if points is None:
        return 0
    # Scored in full with or without the penalty.  The bound above is joint cruise time
    # alone, and without a penalty this used to be the whole test -- so a cut that turned
    # joint hops into a linear move held to the tool speed cap, or that added a crossing
    # of the band, was kept whenever the joints alone got there sooner.  The factors are
    # all 1.0 when the penalty is off, which reduces this to exactly that comparison.
    chain = [dense[i]] + points + [dense[j]]
    chain_f = [fac[i]] + factors + [fac[j]]
    secs = [model.cruise_time(x, y) for x, y in zip(chain, chain[1:])]
    cross = sum(model.crossing_penalty(x, y) for x, y in zip(chain, chain[1:]))
    if whole:
        middle = sum(secs) * max(chain_f) + cross
    else:
        middle = sum(s * max(fx, fy) for s, fx, fy
                     in zip(secs, chain_f, chain_f[1:])) + cross
    if outer + middle >= before - 1e-9:
        return 0

    old_points, old_factors = dense[i + 1:j], fac[i + 1:j]
    old_marks = list(marks)
    dense[i + 1:j] = points
    fac[i + 1:j] = factors
    shift = (i + 1 + len(points)) - j
    marks[:] = [m for m in marks if m <= i] + [m + shift for m in marks if m >= j]
    # Under the whole-move rule, score the region as it now really stands and put it back
    # if that was not an improvement.  Scoring in place rather than predicting: a cut that
    # swallowed an anchor leaves a move spanning further than i..j, and rebuilding that
    # arithmetic outside the list it applies to is how the two drift apart.  Per sub-step
    # there is nothing to re-score -- the region is i..j, and its cost after the cut is
    # `middle`, which the test above has already compared.
    if whole and span_cost(lo, hi + shift) >= before - 1e-9:
        dense[i + 1:i + 1 + len(points)] = old_points
        fac[i + 1:i + 1 + len(points)] = old_factors
        marks[:] = old_marks
        return 0
    return 1


# ---------------------------------------------------------------------------
# freespace
# ---------------------------------------------------------------------------
def _scored_points(cell: Cell, model: "MotionModel", path: list[np.ndarray],
                   step: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """``path`` to score the moves of, and a thinned copy to count its stops on.

    The two are not the same list and must not be, which is the whole of what this is for.

    *Moves* are scored on the route as it stands, filled in where it is coarser than
    ``step``.  Consecutive states of a route are the only pairs anything has validated:
    the Cartesian tree's guarantee is that each pair of its stations is a straight tool
    move it solved and swept, and a route of straight moves is a **polyline**, not a line.
    The straight line between two of its non-adjacent stations cuts the corner, was never
    checked, and frequently has no inverse kinematics at all -- which is the shape the tree
    exists to find.  Scoring such a span prices a route the candidate does not contain, and
    where its line will not solve ``MotionModel.cost`` rightly calls it infinite, which
    took the tree's route out of the ranking on exactly the transits it was winning.

    *Stops* are counted on a copy thinned back to ``step``, and have to be, because the
    point counts routes arrive with are facts about the searches rather than about the
    routes: OMPL stops at four or so nodes, the tree hands back every station it validated
    one ``tcp_check_mm`` apart.  Charging a ramp at each would rank the two searches on how
    each reports itself.  Thinning is sound for counting -- how many stops a route of this
    shape needs is a question about its geometry -- and unsound for pricing, which is the
    asymmetry this returns two lists to keep.
    """
    dense, _ = _densify_marked(cell, path, step, model=model)
    if len(dense) < 3:
        return dense, dense
    return dense, [dense[0], *_thin(dense[0], dense[1:-1], dense[-1], step), dense[-1]]


def _gun_factor(cell: Cell, gun: "GunPreference | None",
                opening: float | None) -> float:
    """``gun``'s multiplier for one opening, or 1 where there is no preference to apply.

    Every comparison this appears in is between routes at **different** openings, which is
    the only place it can change an answer.  Wherever the opening is held fixed -- inside
    ``_finish``, and so in shortcut, simplify and polish -- the factor is the same constant
    on both sides of every comparison and cancels exactly, which is why it is not threaded
    into ``MotionModel`` and why those passes are untouched.
    """
    if gun is None or opening is None:
        return 1.0
    return gun.factor(opening, cell.man.gun_opening_max)


def _path_cost(cell: Cell, path: list[np.ndarray], max_step: float,
               *, zone: "LinearZone | None" = None,
               pinned: str | None = None,
               gun: "GunPreference | None" = None,
               opening: float | None = None) -> tuple[float, float]:
    """Penalised stop-to-stop time for a whole path, and its plain time.

    Scored through the same ``MotionModel`` the refinement passes are scored through, so a
    stretch that will ship linear is costed under the tool speed cap, charged the crossing
    penalty, and has its clearance penalty read along the tool's own line rather than the
    joint chord.  This used to go straight to ``Cell.segment_cost``, which knows nothing of
    any of that, and so systematically undercharged the routes most likely to be capped --
    the Cartesian tree's, whose every edge is a straight tool move -- against phase one's,
    which mostly ship as joint motion and were priced about right.  The two now compete on
    every transit, so that asymmetry decided transits rather than merely misreporting them.

    Two terms, because the two questions have different right answers:

    * **Travel** is summed over the route's own moves in **cruise** time, which is additive
      under subdivision and so does not depend on how finely the route happens to be
      described.  This is where the cap, the crossing penalty and the clearance penalty
      along the real curve are charged.
    * **Stops** are the ramps a route of this shape would really pay, taken as the
      difference between the full move time and the cruise time over the thinned copy.
      That is the term ``--stop-time-weight`` acts in, and it is read off the joint
      dynamics alone -- no line is asked for, so a thinned span that cuts a corner cannot
      make the route unpriceable.

    The second figure returned is the same time without the clearance and crossing
    penalties -- real seconds, cap included -- so "cost against plain" still reads as what
    the penalties added.  Endpoint factors are threaded from one segment to the next so
    each waypoint costs one clearance query rather than two; they reach only the joint
    moves, a linear one being priced off the stations along its line.

    ``pinned`` prices every move of ``path`` under one profile instead of deriving it
    from the band -- see ``MotionModel``.  For a caller scoring a *candidate*, deriving is
    right: no split has happened yet and the band is what will decide.  For one scoring a
    leg whose runs are already split it is wrong, and ``_retune_opening`` pins.

    ``gun`` and ``opening`` add the gun's own weight, a flat multiplier on the whole
    penalised figure for the opening the route is to be flown at -- see
    :class:`weldpath.penalty.GunPreference`.  It is applied to the whole of that figure
    rather than to the part of it the clearance penalty added, because a transit that runs
    nowhere near the panels has no clearance penalty to scale: scaling nothing would make
    the widest opening free exactly where nothing else objects to it either, which is the
    case the preference exists for.  The plain figure is left alone, being real seconds.

    A move whose line will not price is charged as a joint move instead of costing
    infinity.  ``MotionModel.cost`` answers infinity because a pass must never *install* a
    move it cannot price, but ranking installs nothing, and a candidate dropped here is
    dropped before the passes have had their chance to move the waypoint that could not be
    reached.  ``_fill`` already takes this view of the same question -- it falls back to
    the chord rather than reject a route it is only sampling -- and leaves the verdict to
    ``_verify_runs``, which sweeps the finished path along the curve each move really
    takes and is where an unflyable route is supposed to die.
    """
    if len(path) < 2:
        return 0.0, 0.0
    model = MotionModel(cell, max_step=max_step, zone=zone, pinned=pinned)
    moves, stops = _scored_points(cell, model, path, max_step)
    if len(moves) < 2:
        return 0.0, 0.0
    penalised = cell.penalty is not None and cell.penalty.enabled
    total = plain = 0.0
    prev_f = cell.penalty_factor(moves[0]) if penalised else None
    for a, b in zip(moves, moves[1:]):
        next_f = cell.penalty_factor(b) if penalised else None
        priced = model.cost(a, b, fa=prev_f, fb=next_f)
        if not np.isfinite(priced):
            # No flyable line, so there is no linear price to read and no tool speed cap
            # to apply either -- what is charged is the joint move the states describe,
            # plus the crossing charge, which is about where the move goes and not how.
            priced = (cell.segment_cost(a, b, max_step=max_step, fa=prev_f, fb=next_f)
                      + model.crossing_penalty(a, b))
        total += priced
        plain += model.cruise_time(a, b)
        prev_f = next_f
    ramps = sum(cell.move_time(a, b) - cell.cruise_time(a, b)
                for a, b in zip(stops, stops[1:]))
    return (total + ramps) * _gun_factor(cell, gun, opening), plain + ramps


def _make_program(cell: Cell, qa: np.ndarray, qb: np.ndarray) -> cl.CompositeInstruction:
    program = cl.CompositeInstruction("DEFAULT")
    program.setManipulatorInfo(cell.manip_info)
    start = cl.MoveInstruction(
        cl.WaypointPoly_wrap_StateWaypoint(cl.StateWaypoint(cell.joint_names, qa)),
        cl.MoveInstructionType_FREESPACE, "DEFAULT")
    program.push_back(cl.InstructionPoly_wrap_MoveInstruction(start))
    goal = cl.MoveInstruction(
        cl.WaypointPoly_wrap_JointWaypoint(cl.JointWaypoint(cell.joint_names, qb)),
        cl.MoveInstructionType_FREESPACE, "DEFAULT")
    program.push_back(cl.InstructionPoly_wrap_MoveInstruction(goal))
    return program


# How long one OMPL solve may run.  Tesseract's own default, and what this used to be
# stuck with; see _set_planning_time for why changing it is awkward.
DEFAULT_PLANNING_TIME = 5.0
# How many of a transit's candidate routes may be offered to ``_finish`` before the
# transit is given up on -- see ``_finish_ranked``, which is where this is argued.  Here
# rather than beside that function because ``plan_freespace`` reads it as a default, and a
# default is evaluated where the ``def`` is.  Bounded rather than exhaustive because the
# failure it exists for is not always a property of the route: where the only way between
# the two ends takes joint 5 through zero, every candidate is refused for the same reason.
# An attempt is a densify, a reduction and a verification -- the shortcut and polish are
# deferred until every segment is searched -- so it is cheap, but not free.  Four is
# enough to get past a route whose shape happened to be unlucky and few enough that a
# forced crossing is found out inside one segment clock.
DEFAULT_FINISH_ATTEMPTS = 4
# How far apart the seed blocks of two gun openings are kept.  A run's seed used to be
# its position in one counter that ran across every opening, so which seed an opening got
# depended on how many seeds the openings before it had happened to spend -- which made a
# search reproducible only by reproducing the timing of every search before it, and is not
# a thing that can be true at all once openings run at once.  Each opening now draws from a
# block of its own, so opening k seed s is the same search whatever else ran, and
# ``--workers`` changes what a run costs rather than what it searches.  Wide enough that no
# opening could ever exhaust its block: a seed is a tree search of at least a fraction of a
# second, and this is thousands of them.
_SEED_BLOCK = 10_000

# The rest of OMPLSolverConfig's documented defaults, used to recognise the struct.
_SOLVER_SIGNATURE = (10, 0, 1)          # max_solutions, simplify, optimize
_planning_time_warned = False
_continuous_warned = False


@dataclass
class Deadline:
    """How long one segment's search may go on for, whatever it is doing.

    Every budget below this is a budget for a part of the search -- runs, seconds per run,
    gun openings, detour legs -- and they multiply.  A transit that fails everywhere spends
    its phase-one runs at each opening, then the Cartesian searches, then phase two, then
    the whole of that again through each fallback pose, then a solve for each ordered pair
    of openings at each of those poses.  Every one of those numbers is defensible on its
    own and the product of them is hours, on a segment that may simply have no route.

    So this is the figure that is actually about the operator's afternoon: past it the
    search stops where it stands and the segment is reported as one that found no route,
    which is what the run loop already does with a segment that fails outright -- it logs
    the reason, records it on the segment and goes on to the next.  Nothing part-built is
    kept, and nothing already found is thrown away: solutions in hand when the clock runs
    out are still ranked, refined and shipped.

    ``seconds <= 0`` never expires, which is what everything did before this existed.
    Measured on the monotonic clock, so it is unaffected by the system clock being set.
    """
    seconds: float = 0.0
    started: float = field(default_factory=time.monotonic)

    @property
    def unlimited(self) -> bool:
        return self.seconds <= 0.0

    @property
    def spent(self) -> float:
        return time.monotonic() - self.started

    @property
    def left(self) -> float:
        return float("inf") if self.unlimited else self.seconds - self.spent

    @property
    def expired(self) -> bool:
        return not self.unlimited and self.left <= 0.0

    def clamp(self, seconds: float) -> float:
        """``seconds``, cut to what is left.

        Applied to every per-run limit, so the last run of a segment stops at the deadline
        rather than a run's length past it.  A search asked for the time remaining and
        given none is not started at all -- see ``ran_out``.
        """
        return seconds if self.unlimited else max(0.0, min(seconds, self.left))

    def ran_out(self, log, what: str) -> bool:
        """Whether the clock has gone, saying so once at the point work stopped.

        The caller asks this where it is about to start something, rather than being
        interrupted partway: a run stopped halfway leaves nothing usable behind, so there
        is no value in cutting one short beyond not beginning it.
        """
        if not self.expired:
            return False
        log(f"      {self.seconds / 60:g} minutes spent on this segment, which is the "
            f"limit; giving up on {what}")
        return True


@dataclass
class OmplBudget:
    """How many sampling-planner runs a transit gets, and how long each may search.

    Two phases, because the two things a run can be for are not the same job.

    **Phase one is a choice between routes.**  RRTConnect returns the first path it finds
    and which homotopy class that lands in is luck; no later pass can move a route to the
    other side of an obstacle, so solving several times and keeping the cheapest is the
    only stage that can choose at all.  Every run is spent whether or not earlier ones
    succeeded -- stopping at the first success is exactly what this phase exists not to do.

    **Phase two is a search for any route at all.**  It is no longer a stage of a transit
    -- see the note on its fields -- and runs where ``_Sampler.solve`` asks for it, after a
    phase one that found nothing: the gap joins inside the Cartesian recut.  It stops at
    the first solution, there being nothing to choose between, and it
    carries its own per-run budget: a transit that beat phase one is usually one where
    restarting the tree is the problem, so the time that helps is a longer single search
    rather than another shake of the sampler.

    **A joint-tree run is bounded by samples, not seconds.**  ``phase_one_samples`` and
    ``phase_two_samples`` are how many samples one run of the joint tree draws before it
    is given up, and while either is above zero that phase's seconds do not bound the
    joint tree at all -- only the segment's own clock does.  The point is that a run
    abandoned has made the same attempt on any machine and under any load, which a time
    limit cannot say: the same 30 s drew 50 samples on one segment and 215 on another
    (2026-11-30).  The defaults are the current build's median rate, 5.9 samples a
    second over 67 runs that ended on the clock, times the seconds they replace, so a
    median run costs about what it did.  OMPL takes only a time, so it keeps the seconds.
    """
    phase_one_runs: int = 5
    phase_one_seconds: float = DEFAULT_PLANNING_TIME
    phase_one_samples: int = 180    # joint tree samples per phase-one run; 0 uses seconds
    phase_two_samples: int = 1400   # ...per phase-two run
    # Phase two is no longer a stage of a transit -- the detour through the fallback
    # poses took its place.  These are what ``_recut_outside_band`` still spends: a gap
    # inside a Cartesian route is a small join at one fixed opening, and "any route" with
    # one longer search is exactly the right question to ask of it.
    phase_two_max_runs: int = 15
    phase_two_seconds: float = DEFAULT_PLANNING_TIME

    def capped(self, runs: int) -> "OmplBudget":
        """This budget with each phase held to at most ``runs`` attempts.

        For the work a transit only reaches once its preferred answer has failed.  Phase
        one's expense buys a choice between homotopy classes, and that is worth paying on
        the route the transit is most likely to ship; by the third gun opening, or by a
        leg of a two-leg split that exists only because nothing else reached at all, the
        question has already collapsed to whether there is a route.  Spending the full
        budget there costs the great majority of the worst case and decides very little.

        ``runs <= 0`` leaves the budget alone, which is the old exhaustive behaviour.
        """
        if runs <= 0:
            return self
        return replace(self, phase_one_runs=min(self.phase_one_runs, runs),
                       phase_two_max_runs=min(self.phase_two_max_runs, runs))


def _set_planning_time(profile: OMPLRealVectorMoveProfile, seconds: float) -> bool:
    """Set the solver's per-run time limit.  Returns False if it could not be done.

    ``OMPLSolverConfig`` is **not wrapped** by these bindings.  ``profile.solver_config``
    comes back as a bare ``SwigPyObject`` -- a typed pointer with no members exposed -- and
    the module defines no constructor, accessor or factory for the type, so there is no
    supported way to reach ``planning_time`` from Python.  Nor is there a way round it:
    ``OMPLMotionPlanner.terminate()`` exists but only ever *shortens* a solve, and the
    binding's own warning says even that is unimplemented.

    So this writes the field through the pointer, and earns the right to by proving it is
    the right field first.  Rather than trusting a hard-coded offset, it scans for the
    documented default layout -- ``planning_time`` immediately followed by
    ``max_solutions=10``, ``simplify=false``, ``optimize=true`` -- and refuses to write
    unless exactly one candidate matches.  It then reads the value back.  A build that
    reorders the struct or changes its defaults produces no match, so the failure mode is
    "declines to act", not "corrupts the neighbouring field".
    """
    try:
        address = int(profile.solver_config)
    except Exception:
        return False

    blob = ctypes.string_at(address, 128)
    matches = []
    for offset in range(0, len(blob) - 16, 8):
        value = struct.unpack_from("<d", blob, offset)[0]
        if abs(value - DEFAULT_PLANNING_TIME) > 1e-12:
            continue
        rest = (struct.unpack_from("<i", blob, offset + 8)[0],
                blob[offset + 12], blob[offset + 13])
        if rest == _SOLVER_SIGNATURE:
            matches.append(offset)
    if len(matches) != 1:
        return False

    ctypes.memmove(address + matches[0], struct.pack("<d", float(seconds)), 8)
    # Re-fetch the pointer rather than reusing it: this also confirms the write landed on
    # the profile's own member and not on a temporary copy handed out by the getter.
    check = ctypes.string_at(int(profile.solver_config) + matches[0], 8)
    return abs(struct.unpack("<d", check)[0] - float(seconds)) < 1e-12


def _ompl_profile(segment_length: float,
                  planning_time: float = DEFAULT_PLANNING_TIME,
                  continuous_check: bool = False,
                  log=None) -> OMPLRealVectorMoveProfile:
    """The profile one OMPL run is made under.

    ``continuous_check`` swaps the collision evaluator from ``DISCRETE`` to
    ``LVS_CONTINUOUS``.  The default samples states along each edge and tests each one,
    which is what lets a move step over a fixture: the resolution is
    ``longest_valid_segment_length``, a single distance in **joint** space, and how far
    that carries the tool depends entirely on which joint moved.  At 0.02 rad it is 31 to
    42 mm on the arm joints against 14 to 21 mm at the wrist, at Path 1's start pose
    (computed 2026-11-26 from the manifest's kinematics), so one figure is either wasteful
    at the wrist or blind at the shoulder.  It is blind at the shoulder, and that is the
    ``move 0 -> 1`` rejection: our own check bisects wherever the tool travels more than
    ``--check-step-mm``, sees what the sampler stepped over, and refuses the route.

    OMPL cannot be asked to measure the tool instead.  It plans over an abstract state
    space and has no forward kinematics, so Cartesian displacement is not a quantity it
    can compute; the places one would inject it -- a custom ``MotionValidator``, or an
    override of ``StateSpace::validSegmentCount`` -- are not in these bindings, which
    export the planner, the configurators and this profile and nothing else of OMPL's.

    The continuous evaluator sidesteps the question rather than answering it: it sweeps
    each sub-step instead of sampling it, so there are no gaps to step over whatever the
    lever arm.  ``LVS_CONTINUOUS`` rather than ``CONTINUOUS`` because the sweep is a
    linear interpolation of link transforms while a joint move carries the link along an
    arc -- keeping the joint-space subdivision holds that approximation to a short step.

    Off by default.  It is dearer per test than sampling, and OMPL's budget is already
    what limits this cell, so it can buy fewer solutions found in exchange for fewer
    rejected -- which of those wins is a question about a cell and not one to guess at.
    """
    global _planning_time_warned, _continuous_warned
    profile = OMPLRealVectorMoveProfile()
    profile.collision_check_config.longest_valid_segment_length = segment_length
    if continuous_check:
        if _LVS_CONTINUOUS is None:
            if not _continuous_warned:
                _continuous_warned = True
                (log or print)(
                    "      ! this build of the bindings does not expose "
                    "CollisionEvaluatorType_LVS_CONTINUOUS; checks stay discrete")
        else:
            profile.collision_check_config.type = _LVS_CONTINUOUS
    if abs(planning_time - DEFAULT_PLANNING_TIME) > 1e-12:
        if not _set_planning_time(profile, planning_time) and not _planning_time_warned:
            _planning_time_warned = True
            (log or print)(
                f"      ! cannot set the OMPL time limit with this build of the bindings; "
                f"runs will use {DEFAULT_PLANNING_TIME:g}s, not {planning_time:g}s")
    return profile


def _extract(results) -> list[np.ndarray]:
    """Read joint states out of a planner's result program.

    Walks the instructions rather than going through ``toJointTrajectory``: indexing the
    returned JointTrajectory trips a binding bug in the SWIG wrapper for JointState.
    """
    out: list[np.ndarray] = []

    def visit(composite) -> None:
        for i in range(len(composite)):
            instr = composite[i]
            if instr.isCompositeInstruction():
                visit(cl.InstructionPoly_as_CompositeInstruction(instr))
                continue
            if not instr.isMoveInstruction():
                continue
            move = cl.InstructionPoly_as_MoveInstructionPoly(instr)
            wp = move.getWaypoint()
            if wp.isStateWaypoint():
                pos = cl.WaypointPoly_as_StateWaypointPoly(wp).getPosition()
            elif wp.isJointWaypoint():
                pos = cl.WaypointPoly_as_JointWaypointPoly(wp).getPosition()
            else:
                continue
            out.append(np.asarray(pos, dtype=float).reshape(-1))

    visit(results)
    return out


def _capture(record: list | None, path: list[np.ndarray]) -> list[np.ndarray]:
    """Note the route a leg started from, before any of it is optimised away.

    The refinement passes rewrite a route heavily -- shortcutting bows it away from the
    parts and reduction throws most of its waypoints out -- so the sampling planner's own
    answer is gone by the time anything downstream sees it.  Keeping it is what lets the
    two be compared.
    """
    if record is not None:
        record.append([np.array(q, dtype=float) for q in path])
    return path


def _silent(*_args, **_kwargs) -> None:
    """A log that says nothing, for a screening step whose lines belong to another pass."""


def _retune_opening(cell: Cell, runs: list[Run], opening: float | None, *,
                    named: list[float] | None, count: int, round_mm: float,
                    zone: "LinearZone | None", check_step: float,
                    gun: "GunPreference | None",
                    deadline: "Deadline | None" = None,
                    log=print) -> tuple[list[Run], float | None]:
    """The finished leg's gun opening re-chosen over the route it has, route unchanged.

    Everything upstream picks an opening in order to **find** a route.  The phases search
    at several and the cheapest answer ships whichever one it came from; the straight move
    is taken at the first opening that clears it and is never scored against any other at
    all.  Either way the opening is decided by what it did for the search, and the search
    is over.  The opening is still free -- the route is a list of robot joint vectors and
    the gun is not one of them -- and until now nothing has asked which of the openings
    that fly it is the one worth flying it at.

    So this asks, at the end of the search, once the leg is reduced and split.  The route
    is held and the gun is walked through the same preference order the search walks --
    the transit's
    own two openings, then closed, widest, half open, then bisections, by way of
    ``_opening_lists``, so this is the same list the search would have been given.  Each
    candidate is then **validated along the whole leg** and priced through ``_path_cost``,
    the gun's own weight included.

    Validating the whole leg and not just its ends is the point of doing this here rather
    than in the list: the tip is some 170 mm of swing and part of the machine that has to
    fit,
    so an opening both endpoints are clear at can still put the electrode through a
    fixture halfway along.  Upstream that is a route the search would simply have failed to
    find; here there is a route in hand and the only question is whether it survives the
    gun being moved under it.

    The incumbent is scored on the same terms and kept on a tie, so the leg changes hands
    only where a different opening is strictly cheaper.  ``count`` is how many further
    openings are offered, screened at the endpoints as the search screens them; a
    candidate that then fails the full validation is dropped and nothing is offered in its
    place, the expensive half of the test being the one being bounded.

    The route is **not** re-refined here.  Since refinement was deferred this runs on the
    reduced leg before the shortcut and polish do: those run afterwards, once every segment
    has been searched, at whichever opening this chose -- and the stand-off trials inside
    that refinement may move the opening again.

    Both halves of the test read the leg under the profiles it will really be flown
    under, run by run, ``_path_cost`` being pinned to each run's own.  Deriving them from
    the band instead -- which is right for a candidate, no split having happened yet --
    would be wrong here twice over.  The split is settled: ``_plan_pair`` emits
    ``run.motion`` and the controller executes it, so a derived profile prices a leg that
    will not be flown.  And the band moves with the gun, ``_reads_near`` measuring a
    clearance the tip is part of, so the same state reads differently at a different
    opening: the derivation would make the *profiles* a function of the opening and feed
    that back into the comparison as though it were a real difference between them.

    That is the shape of the whole pass.  The route is fixed, so travel, ramps, the tool
    speed cap and the crossing count are the same at every opening and cancel in the
    comparison; what genuinely varies is the clearance penalty, which reads the tip where
    the gun has put it, and the gun's own weight.  Anything else that varies with the
    opening is an artefact, which is what the pin removes.

    The cost is therefore internal to this pass.  Priced per run, it charges a stop at
    each run boundary -- which is what the robot does there, the boundary being a phase
    boundary -- where a candidate's cost is taken over its whole route at once, so the two
    numbers are not comparable and nothing compares them.
    """
    if opening is None or count < 1 or not runs or not cell.gun_joint_name:
        return runs, opening
    widest = float(cell.man.gun_opening_max)
    states = [q for run in runs for q in run.states]
    if widest <= 0.0 or len(states) < 2:
        return runs, opening
    if deadline is not None and deadline.expired:
        # There is already a valid answer; this pass only improves it.  Skipped rather
        # than clamped because it has no budget of its own to cut -- what it costs is one
        # validation and one scoring per opening, and half of them would prove nothing.
        log(f"      keeping the gun at {opening:g} mm: the segment clock has run out")
        return runs, opening

    def price(value: float) -> float | None:
        """This exact leg flown at ``value``: its cost, or ``None`` where it will not fly.

        Checked and priced run by run under that run's own profile, which is what
        ``_plan_pair`` will check it under and what ``_verify_runs`` checked it under at
        the opening it was found at.  A linear run is followed along the tool's line, so
        an opening that moves the tip into something is caught on the curve the robot
        really takes rather than on a joint chord it does not.
        """
        total = 0.0
        with cell.gun_opening(value):
            for run in runs:
                if validate(cell, run.states, max_step=check_step,
                            motion=run.motion, zone=zone) is not None:
                    return None
                total += _path_cost(cell, run.states, check_step, zone=zone,
                                    pinned=run.motion, gun=gun, opening=value)[0]
        return total

    t0 = time.time()
    was = price(opening)
    if was is None:
        # The leg was validated at this opening as it was built, so this should not
        # happen.  If it somehow does, the route is faulty and swapping its opening would
        # only move the fault somewhere _plan_pair's own check reports it less clearly.
        log(f"      keeping the gun at {opening:g} mm: the finished leg does not "
            f"validate at the opening it was planned at")
        return runs, opening

    ends = [("start", states[0]), ("goal", states[-1])]
    best, best_cost, scored = opening, was, 1
    for value in _opening_lists(cell, named, ends, main_count=count, extra_count=0,
                                round_mm=round_mm, log=_silent).main:
        if abs(value - opening) < OPENING_TOL_MM:
            continue                        # the incumbent, already scored as the baseline
        if deadline is not None and deadline.expired:
            break
        cost = price(value)
        if cost is None:
            continue
        scored += 1
        if cost < best_cost:
            best, best_cost = value, cost
    dt = time.time() - t0
    note = f"{scored} opening{'' if scored == 1 else 's'} in {dt:.1f}s"
    if abs(best - opening) < OPENING_TOL_MM:
        log(f"      keeping the gun at {opening:g} mm for this leg: nothing cheaper over "
            f"{note}")
        return runs, opening
    log(f"      flying this leg at {best:g} mm rather than the {opening:g} mm it was "
        f"planned at: cost {best_cost:.2f} s against {was:.2f} s, over {note}")
    return runs, best


def plan_freespace(cell: Cell, qa: np.ndarray, qb: np.ndarray, *,
                   ompl: OmplBudget | None = None, segment_length: float = 0.02,
                   check_step: float = 0.05, continuous_check: bool = False,
                   fallback_find=None,
                   fallback_runs: int = 0,
                   shortcut_seconds: float = 2.0, polish_seconds: float = 5.0,
                   planning_time: float = DEFAULT_PLANNING_TIME,
                   openings: list[float] | None = None,
                   main_openings: int = 5, extra_openings: int = 0,
                   opening_round_mm: float = 0.0,
                   gun: "GunPreference | None" = None,
                   stand_off: "StandOff | None" = None,
                   retune_openings: int = 0,
                   zone: LinearZone | None = None,
                   direct_clearance: float = 0.0,
                   finish_attempts: int = DEFAULT_FINISH_ATTEMPTS,
                   cartesian: "CartesianBudget | None" = None,
                   joint: "JointBudget | None" = None,
                   relocate: "Relocation | None" = None,
                   deadline: "Deadline | None" = None,
                   record: list | None = None,
                   log=print) -> list[tuple[list[Run], float | None]]:
    """Plan a transit, choosing a gun opening for it when the natural one will not do.

    Some destinations simply cannot be reached at the opening the robot arrives with: the
    tip is some 170 mm of swing, so an opening that clears a fixture on the way out fouls
    it on the way back.  ``openings`` names the two the transit's own ends ask for, departure
    first, and ``main_openings`` and ``extra_openings`` say how many in all to find --
    ``_opening_lists`` finds them, screens them against this transit's own poses, and
    splits them into the rotation phase one deals round and the reserve the detour walks.

    Returns one ``(runs, opening)`` leg per gun state.  A single leg is always preferred,
    and a two-leg answer is only produced when no single opening works: the gun then
    changes at the intermediate pose, where the robot is stationary and the change costs
    no motion.

    **The direct transit picks its own opening**, which is why it is one call here rather
    than one per opening.  Phase one deals its runs round the main list and keeps the
    cheapest solution of the whole set, so the choice between openings is made on what
    each one produced rather than on the order they were offered in.

    **A transit with no direct route is retried as a detour through both ends' fallback
    poses** -- ``w1 -> f1 -> f2 -> w2`` -- which is what runs where phase two used to.
    Each leg is planned on its own, by the solver that suits it and at the gun opening it
    is found to fly at, and a leg once solved is never solved again: see ``_plan_detour``.
    Consecutive legs sharing an opening come back as one leg of the output, so a detour the
    gun never changes on is one leg and not three.

    ``record``, if given, is extended with each leg's route as the sampling planner
    returned it, one entry per returned leg and in the same order.  Failed attempts leave
    nothing behind: only the openings that were actually used contribute.

    ``fallback_runs`` caps the sampling-planner budget for everything past the direct
    transit -- see ``OmplBudget.capped``.  That tail is where nearly all of the worst case
    sits, and it is also where the full budget buys least.

    ``deadline`` is the wall clock for this segment.  Every budget here is a budget for
    a part of the search and they multiply, so it is the one figure that bounds what a
    transit with no route can cost: past it nothing further is started, whatever is
    already in hand is still refined and shipped, and a transit with nothing in hand
    raises like any other failure -- the caller's loop records it and moves on to the next
    segment.

    ``fallback_find`` is either the poses to detour through, in route order, or a
    zero-argument callable returning them.  Each is read for a ``q`` -- the configuration
    -- and an ``end``, the name of the end of the transit whose fallback it is, which is
    how ``_plan_detour`` tells an extraction from a traverse; a bare array is accepted and
    read as neither.  Nothing here knows how they were found, which is
    :mod:`weldpath.fallback`'s business.  The callable form exists because finding them is
    a search of its own and most transits solve directly and never need one: it is called
    at most once, and only after the direct transit has failed at every opening, so a
    transit that solves pays nothing for the search it did not use.

    ``gun`` weights the opening itself in every score, and ``retune_openings`` is how many
    further openings each finished leg is re-priced at before it is returned -- see
    ``_retune_opening``.  Every leg goes through it, however it was found, because every
    leg is one route at one opening by the time it gets here.
    """
    ompl = ompl or OmplBudget()
    reduced = ompl.capped(fallback_runs)
    deadline = deadline or Deadline()

    def tuned(legs: list) -> list:
        """Every leg's opening re-chosen over its finished route.  See ``_retune_opening``.

        Applied per leg and not per transit, a leg being the unit that has one opening.
        Where a transit is split in two the halves are retuned independently, which is
        sound because they meet at a pose the robot is stationary at: the gun changes
        there whatever the two openings turn out to be, and a split whose halves retune
        onto the same opening is simply a phase boundary with nothing happening at it.
        """
        if retune_openings < 1:
            return legs
        return [_retune_opening(cell, runs, opening, named=openings,
                                count=retune_openings, round_mm=opening_round_mm,
                                zone=zone, check_step=check_step, gun=gun,
                                deadline=deadline, log=log)
                for runs, opening in legs]

    def gave_up(exc: PlanningError) -> PlanningError:
        """The failure to report, naming the clock where that is what stopped it.

        Worth distinguishing: a transit that ran out of time may well have a route, and
        the segment's log then reads as though none exists.
        """
        if not deadline.expired:
            return exc
        return PlanningError(
            f"gave up after {deadline.spent / 60:.0f} minutes, the limit for one "
            f"segment; the last failure was: {exc}")

    def lists(*poses) -> GunOpenings:
        return _opening_lists(cell, openings, list(poses), main_count=main_openings,
                              extra_count=extra_openings, round_mm=opening_round_mm,
                              log=log)

    direct = lists(("start", qa), ("goal", qb))
    if not direct.main:
        raise PlanningError("no gun opening leaves both ends of the transit clear")
    # Into a list of its own, and handed on only once the leg is one: an attempt that
    # captures its raw route and then fails to reduce it would otherwise leave an entry
    # behind for a leg that never shipped, and the caller pairs the two by position.
    raw: list = []
    try:
        runs, opening = _plan_direct(cell, qa, qb, ompl=ompl,
                                     segment_length=segment_length,
                                     check_step=check_step,
                                     continuous_check=continuous_check,
                                     shortcut_seconds=shortcut_seconds,
                                     polish_seconds=polish_seconds,
                                     zone=zone, direct_clearance=direct_clearance,
                                     cartesian=cartesian, joint=joint,
                                     relocate=relocate,
                                     openings=direct, gun=gun,
                                     stand_off=stand_off,
                                     finish_attempts=finish_attempts,
                                     deadline=deadline, log=log,
                                     record=raw)
        if record is not None:
            record.extend(raw)
        return tuned([(runs, opening)])
    except PlanningError as exc:
        log(f"      no direct route over {_openings_note(direct.all)}: {exc}")
        last = exc

    if deadline.ran_out(log, "this segment before looking for a fallback pose"):
        raise gave_up(last)
    poses = list((fallback_find() if callable(fallback_find) else fallback_find) or [])
    if not poses:
        raise last

    # Through the fallback poses, one leg per consecutive pair: w1 -> f1 -> f2 -> w2.
    # ``_plan_detour`` is where the shape of this is argued -- why the extractions and the
    # traverse get different solvers, why the extractions are settled first, and what a
    # leg commits to once it is solved.
    ends = [str(getattr(p, "end", "")) for p in poses]
    detour = lists(("start", qa),
                   *((f"{e or 'intermediate'} fallback", getattr(p, "q", p))
                     for e, p in zip(ends, poses)),
                   ("goal", qb))
    if not detour.all:
        # Screened against the fallback poses as well as the two locators, so this is a
        # stronger condition than the direct transit's and can fail where that passed.
        raise gave_up(PlanningError(
            "no gun opening leaves the transit's ends and its fallback poses clear"))
    cfg = _LegSettings(ompl=reduced, segment_length=segment_length,
                       check_step=check_step, continuous_check=continuous_check,
                       direct_clearance=direct_clearance, zone=zone,
                       cartesian=cartesian, joint=joint, relocate=relocate, gun=gun,
                       stand_off=stand_off, finish_attempts=finish_attempts,
                       deadline=deadline)
    # Into a list of its own and handed on only once every leg is in hand, for the reason
    # the direct attempt's is: the caller pairs raw routes with returned legs by position,
    # and a detour that captured two legs and then failed would leave entries behind for
    # legs that never shipped.
    raw_legs: list = []
    try:
        out = _plan_detour(cell, qa, qb, poses=poses, openings=detour, cfg=cfg,
                           shortcut_seconds=shortcut_seconds,
                           polish_seconds=polish_seconds, log=log, record=raw_legs)
    except PlanningError as exc:
        raise gave_up(exc) from None
    if record is not None:
        record.extend(raw_legs)
    return tuned(out)


@dataclass(frozen=True)
class _LegSettings:
    """What every leg of a detour is planned under, apart from its own ends and its gun.

    One object rather than a dozen arguments threaded through three functions.  Nothing
    held here varies from leg to leg; what does is the pair of states, the gun opening,
    and whether the leg is one the Cartesian tree owns.
    """
    ompl: OmplBudget
    segment_length: float
    check_step: float
    continuous_check: bool
    direct_clearance: float
    zone: "LinearZone | None"
    cartesian: "CartesianBudget | None"
    # Which planner the detour's traverse leg uses.  The two extractions have no sampling
    # planner at all -- the Cartesian tree is their only solver -- so this reaches one leg
    # of three, which is the same reach it has on a direct transit.
    joint: "JointBudget | None"
    relocate: "Relocation | None"
    gun: "GunPreference | None"
    stand_off: "StandOff | None"
    finish_attempts: int
    deadline: Deadline


def _same_opening(a: float | None, b: float | None) -> bool:
    """Whether two openings are the same command.  ``None`` is a cell with no gun joint."""
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < OPENING_TOL_MM


def _lead_with(values: list, leads: list) -> list:
    """``values`` reordered so ``leads`` come first, each opening appearing once.

    What this expresses is a preference for *not* changing the gun.  A leg flown at an
    opening a neighbouring leg is already committed to leaves a phase boundary with
    nothing happening at it, so those are tried before any opening that would add a gun
    change to the route.
    """
    out: list = []
    for value in [*leads, *values]:
        if not any(_same_opening(value, seen) for seen in out):
            out.append(value)
    return out


def _tree_leg(cell: Cell, qa: np.ndarray, qb: np.ndarray, *, opening: float | None,
              cfg: _LegSettings, what: str, log, record: list | None = None,
              seed_block: int = 0) -> list[Run]:
    """One leg joined by the Cartesian tree alone, at one gun opening.

    This is the leg between a locator and that locator's **own** fallback pose, which is
    the extraction from the pocket the locator sits in.  The tree is the only solver asked
    for it, on purpose: it steers along the tool's own straight line with orientations
    drawn near the endpoints', which is the shape a pull-back out of a pocket has.  OMPL
    samples the joint space uniformly and has nothing drawing it into the gap beside the
    fixture, so on this leg in particular it is both the slower solver and the one more
    likely to come back with a route that swings the gun across the panel on its way out.

    ``process_seconds`` is dropped to nothing.  That budget buys a *choice* between
    routes, and on this leg there is nothing to choose: it is short, its shape is forced by
    the pocket, and what the detour needs from it is that it exists at all.  The saving is
    worth having because this is paid per leg per gun opening tried.  ``gun_openings`` is
    moot here for the same reason it is not passed: this leg is pinned to one opening and
    the detour is what walks the others, a leg at a time.

    **This is the one caller that asks for the wide sampling box**, and the reasoning is
    the mirror of ``process_seconds``.  There is nothing to choose about getting out of a
    pocket, but there is everything to lose by not getting out: a transit's tree search
    failing costs a candidate, where this one failing at every opening ends the detour and
    so the segment.  A long detour round the fixture is exactly what that case needs and
    exactly what the endpoint box forbids, the box being a hard wall on where the tool may
    be put -- so the leg with no fallback is the leg that should be allowed to look
    further.  See ``_cartesian_solutions``, which escalates to it only after a seed has
    failed, so a leg that comes out of its pocket at the first attempt pays nothing.
    """
    if cfg.cartesian is None or not cfg.cartesian.enabled:
        # Guarded rather than assumed: _plan_detour hands these legs to every solver when
        # the tree is switched off, so reaching here would mean that decision was skipped.
        raise PlanningError(f"the cartesian tree is switched off, so nothing can plan "
                            f"{what}")
    # **``seed_block`` is why this leg does not re-run the same search at every opening.**
    # ``_cartesian_solutions`` gives opening *k* of the list it is handed the seed block
    # ``k * _SEED_BLOCK``, which is what keeps two openings of a direct transit apart --
    # but this hands it one opening, so that index is always 0 and every call would start
    # from the budget's own seed.  The caller knows which opening of the detour this is and
    # passes it, so the block names the opening rather than the position in a one-element
    # list.
    found = _cartesian_solutions(cell, qa, qb,
                                 replace(cfg.cartesian, process_seconds=0.0,
                                         seed=cfg.cartesian.seed
                                         + seed_block * _SEED_BLOCK),
                                 cfg.check_step, [opening], log,
                                 deadline=cfg.deadline, zone=cfg.zone, gun=cfg.gun,
                                 wide_box_mm=cfg.cartesian.wide_box_mm)
    if not found:
        raise PlanningError(f"the cartesian tree found no route for {what}")

    def finish(cand: _Solution, _first: bool) -> tuple[list[Run], float | None]:
        with cell.gun_opening(opening):
            # No refinement budget here.  A leg is refined once the whole detour is
            # settled, grouped with whichever neighbours share its opening -- refining it
            # now would spend the passes on a route the next leg may yet fail to continue.
            # The stand-off trials are part of that deferral and cannot fire without a
            # polish budget, so the opening that comes back is the one handed in and the
            # caller still owns it.  Nothing to clamp on a retry for the same reason.
            return _finish(cell, cand.route, zone=cfg.zone, relocate=cfg.relocate,
                           shortcut_seconds=0.0, polish_seconds=0.0,
                           check_step=cfg.check_step, log=log)

    # Offered the same ranked retry as a direct transit, and here it is nearly free: with
    # no refinement budget an attempt is a densify, a reduction and the stop-band pass, so
    # what a second one costs is not what it costs on a transit.  It is worth having for
    # the same reason -- this leg has no other solver, and a route the stop band refuses is
    # the end of an extraction and so of the whole detour.
    runs, _ = _finish_ranked(found, attempts=cfg.finish_attempts, finish=finish,
                             deadline=cfg.deadline, record=record, log=log)
    return runs


def _plan_detour(cell: Cell, qa: np.ndarray, qb: np.ndarray, *, poses: list,
                 openings: GunOpenings, cfg: _LegSettings,
                 shortcut_seconds: float, polish_seconds: float, log,
                 record: list | None = None
                 ) -> list[tuple[list[Run], float | None]]:
    """``w1 -> f1 -> f2 -> w2``: the transit routed through both ends' fallback poses.

    **This is what runs where phase two used to.**  Phase two asked the same sampling
    planner the same question again, longer and at a gun opening it had not reached; but a
    transit that has already beaten the straight chord, every phase-one run and the
    Cartesian tree is not one waiting for a longer look at the same space -- it is one
    whose two ends cannot see each other.  Breaking it into three legs is a different
    question, and the openings phase two would have walked are walked here per leg anyway.

    **Each leg has its own solver.**  A locator to its own fallback goes to the Cartesian
    tree alone -- see ``_tree_leg`` -- and the traverse between the two fallbacks goes to
    the joint solver, whichever search occupies that slot, on **phase two's** budget: the
    straight chord first, then the sampling runs ``--phase-two-max-runs`` and
    ``--phase-two-solve-seconds`` describe.  Phase two's job is what this function took
    over, so phase two's figures are the ones its legs spend; phase one's runs buy a choice
    between homotopy classes dealt round the gun openings, and a leg with one opening pinned
    has no such choice to make.  The two ends of the route are extractions and the middle is
    a traverse, and those want different solvers.

    **The traverse does not get the Cartesian tree, and that is the point of the split.**
    Two reasons, and the second is the one that decides it:

    * The tree's edge is a straight tool move, which earns its cost in the corridor beside
      a panel and nowhere else -- which is why ``_plan_direct`` gates it on the band at
      all.  A fallback pose is found by backing a locator out until it stands clear of the
      parts, so the traverse between two of them is open air by construction.  There is no
      corridor there to thread.
    * **A tool-line edge cannot turn a wrist.**  Every station of one is an inverse
      kinematics solve, refused past ``jump_rad`` however the solution was found, so the
      tree cannot cross from one inverse-kinematics branch to another -- the branch each of
      its two halves starts in is the branch it dies in.  A fallback pose is seeded from
      its locator's own solution and so inherits that locator's branch, and the two
      locators of a transit need not agree.  A joint edge has no such rule: it is already a
      joint path, and it turns a wrist as readily as it swings an elbow.

    Measured on Path 4's ``73052-11-R_2t -> 73052-06-R_2t``, whose two welds placed on
    opposite wrist branches: the tree's two halves met at the *same tool pose* 1824 times
    over and were refused at every one of them, J4 and J6 half a turn apart with the arm
    within 0.03 rad of itself, at eight gun openings and 120 s each.  The two extraction
    legs, whose ends share a branch, joined after 1 and 11 samples.  Sixteen minutes of
    that segment went on asking the one solver that could not answer.

    **Each leg chooses its own gun opening, and a solved leg is never re-solved.**  The
    legs out of the locators are settled first, both because they are the constrained ones
    -- the tip has to clear the pocket -- and because a failure there is attributable to
    one pose rather than to the detour as a whole.  Each leg then walks the openings in
    turn, led by those its neighbours already hold so that no gun change is introduced
    where one is not needed, and the first that carries it settles it.  Where neighbouring
    legs end up at different openings the gun changes at the pose between them, which is a
    pose the robot is stationary at.

    **A fallback pose inside the joint 5 stop band cannot change the gun.**  The robot
    stands still there and nothing downstream moves an endpoint, so the legs either side
    of such a pose are locked to one opening between them; the first of them to be solved
    chooses for both.  Two such poses lock the whole detour to a single opening.

    Returns one ``(runs, opening)`` leg per gun state, consecutive legs sharing an opening
    being joined and refined as one.
    """
    vias = [np.asarray(getattr(p, "q", p), dtype=float) for p in poses]
    ends = [str(getattr(p, "end", "")) for p in poses]
    points = [np.asarray(qa, dtype=float), *vias, np.asarray(qb, dtype=float)]
    names = ["the start locator",
             *(f"the {e or 'intermediate'} fallback pose" for e in ends),
             "the end locator"]
    n = len(points) - 1

    # Which legs the tree owns.  A leg joins a locator to *its own* fallback only at the
    # two ends of the route, and only where that end is the one the pose was found for: a
    # start locator that could not be backed out leaves the end locator's pose in the
    # first slot, and the leg into it is then a traverse like any other rather than an
    # extraction.
    tree = cfg.cartesian is not None and cfg.cartesian.enabled
    own = [False] * n
    if tree and ends and ends[0] == "start":
        own[0] = True
    if tree and ends and ends[-1] == "end":
        own[-1] = True
    if not tree:
        log("      the cartesian tree is switched off, so the legs out of the locators "
            "go to the joint solver too, like the traverse between the poses")

    # The traverse spends **phase two's** budget, not phase one's.  The detour took phase
    # two's job when it replaced it and went on spending phase one's runs, which was never
    # the figure governing this leg: phase one's runs buy a choice between homotopy classes
    # and are dealt round the gun openings, and a detour leg has one opening pinned and no
    # choice to make -- it needs a route to exist.  That is phase two's question, and
    # ``OmplBudget`` already says what the budget for it is for: "a transit that beat phase
    # one is usually one where restarting the tree is the problem, so the time that helps is
    # a longer single search rather than another shake of the sampler".
    #
    # It also decouples the leg from a phase one turned down to nothing, which left the one
    # solver that can cross an inverse-kinematics branch not merely unpreferred but unbuilt.
    traverse_ompl = replace(cfg.ompl,
                            phase_one_runs=cfg.ompl.phase_two_max_runs,
                            phase_one_seconds=cfg.ompl.phase_two_seconds,
                            phase_one_samples=cfg.ompl.phase_two_samples)

    # The tree is kept only where even that leaves nothing to search with.  Both budgets at
    # zero means there is no joint solver to hand the leg to, and the straight chord on its
    # own is a worse answer than the wrong solver.
    traverse = None
    if traverse_ompl.phase_one_runs <= 0:
        traverse = cfg.cartesian
        if traverse is not None and traverse.enabled:
            log("      no sampling runs in phase two's budget either, so the traverse "
                "between the poses keeps the cartesian tree for want of a joint solver")

    options = list(openings.all)
    if options and options[0] is None:
        # A cell with no gun joint: ``pinned(None)`` holds that None in both lists, so
        # ``all`` offers the same nothing twice.  There is one thing to try here.
        options = [None]

    def _seed_block(opening: float | None) -> int:
        """Which seed block an opening draws from, so two openings are two searches.

        **Every leg below is planned by its own call, and a seed counter is born with that
        call.**  ``_Sampler.joint_runs`` is reset per sampler and a sampler is built inside
        ``_plan_direct``, which is inside the opening loop -- so the mechanism that varies
        seeds sat one frame below the loop that needs them varied, and without this every
        opening a leg was offered re-ran the search the opening before it ran.  Measured on
        Path 1's ``73052-11-R_2t -> 73052-06-R_2t``, written 2026-11-16: eight openings
        tried on the traverse, and the first extend of all eight pointed at
        ``default_rng(0)``'s first drawn configuration to a cosine of 1.000000, the trees
        at 85 mm and 80 mm coming out identical node for node.  The gun changes where an
        extend stops, never what it was aiming at, so eight attempts cost eight clocks and
        asked one question.

        **Keyed on the opening, not on the order it was tried in.**  ``allowed`` is
        ``_lead_with``-reordered per leg so that a leg prefers the opening its neighbours
        hold, which means a position in it depends on what the legs before it committed to.
        Indexing that would make a search reproducible only by reproducing every leg before
        it, which is the fault ``_SEED_BLOCK`` exists to remove rather than to move.
        ``options`` is fixed for the segment, so opening *k* is block *k* whatever ran.

        Compared with ``_same_opening`` rather than by equality, as everything else here
        does, and anything not in ``options`` gets a block of its own past the end rather
        than silently sharing block 0.
        """
        for k, value in enumerate(options):
            if _same_opening(opening, value):
                return k
        return len(options)

    # Legs locked to one gun state.  The via between leg i-1 and leg i is ``points[i]``,
    # and a via inside the stop band is one the gun cannot change at, so those two legs
    # share an opening whatever it turns out to be.
    lock = [0] * n
    for i in range(1, n):
        frozen = cell.in_stop_band(points[i])
        if frozen:
            log(f"      {names[i]} holds joint 5 inside the stop band; the gun cannot "
                f"change there, so the legs either side of it fly at one opening")
        lock[i] = lock[i - 1] + (0 if frozen else 1)

    jointly = JOINTED if cfg.joint is not None else SAMPLED
    middle = STEERED if (traverse is not None and traverse.enabled) else jointly
    solvers = (f"the legs out of the locators by the cartesian tree, the rest by {middle}"
               if any(own) else f"every leg by {middle}")
    # Phase two's figures, since those are the ones the traverse now spends -- a line
    # quoting phase one's would not describe any leg of this.
    runs = traverse_ompl.phase_one_runs
    log(f"      detour: {n} legs through {', '.join(names[1:-1])} over "
        f"{_openings_note(options)}, {solvers}, at up to {runs} sampling run"
        f"{'' if runs == 1 else 's'} of "
        + _run_limit_note(cfg.joint is not None, traverse_ompl.phase_one_seconds,
                          traverse_ompl.phase_one_samples)
        + " per leg")

    solved: list[list[Run] | None] = [None] * n
    raws: list[list[np.ndarray]] = [[] for _ in range(n)]
    chose: list[float | None] = [None] * n
    locked: dict[int, float | None] = {}
    committed: list = []
    last: PlanningError | None = None

    # Extractions first, then the traverse.  The order is the point: a leg out of a pocket
    # is the one that fails, and settling it first means the opening the traverse is
    # offered is one the extraction has already been shown to fly at.
    for i in [k for k in range(n) if own[k]] + [k for k in range(n) if not own[k]]:
        what = f"{names[i]} to {names[i + 1]}"
        if lock[i] in locked:
            allowed = [locked[lock[i]]]
            log(f"      {what} is locked to the gun opening of the leg beside it")
        else:
            allowed = _lead_with(options, committed)
        for opening in allowed:
            if cfg.deadline.ran_out(log, f"this segment planning {what}"):
                raise PlanningError(
                    f"ran out of time planning {what}"
                    + (f"; the last failure was: {last}" if last else ""))
            log(f"      detour leg {i + 1}/{n}, {what}{_gun_note(opening)}")
            got: list[np.ndarray] = []
            # Both solvers get it: the extraction legs go to the Cartesian tree and the
            # traverse to the joint one, and each was restarting from its budget's own seed
            # at every opening.
            block = _seed_block(opening)
            try:
                if own[i]:
                    runs = _tree_leg(cell, points[i], points[i + 1], opening=opening,
                                     cfg=cfg, what=what, log=log, record=got,
                                     seed_block=block)
                else:
                    with cell.gun_opening(opening):
                        runs, _ = _plan_direct(
                            cell, points[i], points[i + 1], ompl=traverse_ompl,
                            segment_length=cfg.segment_length,
                            check_step=cfg.check_step,
                            continuous_check=cfg.continuous_check,
                            shortcut_seconds=0.0, polish_seconds=0.0,
                            zone=cfg.zone,
                            cartesian=(None if traverse is None else replace(
                                traverse, seed=traverse.seed + block * _SEED_BLOCK)),
                            joint=(None if cfg.joint is None else replace(
                                cfg.joint, seed=cfg.joint.seed + block * _SEED_BLOCK)),
                            direct_clearance=cfg.direct_clearance,
                            relocate=cfg.relocate,
                            finish_attempts=cfg.finish_attempts,
                            openings=GunOpenings.pinned(opening),
                            gun=cfg.gun, deadline=cfg.deadline, log=log, record=got)
            except PlanningError as exc:
                log(f"      no route for {what}{_gun_note(opening)}: {exc}")
                last = exc
                continue
            solved[i], chose[i], raws[i] = runs, opening, (got[0] if got else [])
            locked.setdefault(lock[i], opening)
            if not any(_same_opening(opening, seen) for seen in committed):
                # Appended rather than promoted: the first leg to commit is the one whose
                # opening every later leg is offered first, and that is the extraction,
                # which is the leg with the least room to be flexible about the gun.
                committed.append(opening)
            break
        if solved[i] is None:
            # Nothing is re-solved and no other pose is tried.  What is already in hand
            # was found at an opening that works for it, and discarding it to look again
            # would be paying twice for the half of the detour that was never the problem
            # -- which is the repeat this ordering exists to remove.  The leg that failed
            # is named, that being the diagnosis.
            raise PlanningError(
                f"the detour reaches {sum(1 for r in solved if r is not None)} of its "
                f"{n} legs, but no gun opening carries {what}"
                + (f"; the last failure was: {last}" if last else ""))

    return _join_detour(cell, solved, chose, raws, cfg=cfg,
                        shortcut_seconds=shortcut_seconds,
                        polish_seconds=polish_seconds, log=log, record=record)


def _join_detour(cell: Cell, solved: list, chose: list, raws: list, *,
                 cfg: _LegSettings, shortcut_seconds: float, polish_seconds: float,
                 log, record: list | None = None
                 ) -> list[tuple[list[Run], float | None]]:
    """The detour's legs grouped by gun opening, each group refined as one route.

    Consecutive legs at one opening are one leg of the output, and they are refined
    together rather than separately: the corner at the pose between them is exactly the
    kind the shortcut and polish passes exist to cut, and the split that follows is a
    reading of the finished route, so a phase boundary lands at a pose only where the
    geometry puts one there.  Legs at different openings cannot be joined -- the gun
    changes between them -- so each is refined with its own opening in force, every
    question those passes ask being a question about a cell with the tip in a particular
    place.
    """
    groups: list[tuple[list[int], float | None]] = []
    for i, opening in enumerate(chose):
        if groups and _same_opening(groups[-1][1], opening):
            groups[-1][0].append(i)
        else:
            groups.append(([i], opening))
    if log and len(groups) > 1:
        log(f"      the detour needs {len(groups)} gun states, changing at "
            f"{len(groups) - 1} of its poses: "
            + ", ".join(f"{'the gun as it stands' if o is None else f'{o:g} mm'}"
                        for _, o in groups))

    out: list[tuple[list[Run], float | None]] = []
    for legs, opening in groups:
        runs: list[Run] = []
        for i in legs:
            # Joining assumes each leg begins where the one before it ended, which is the
            # fallback pose both were planned to; flattening drops that state once on
            # exactly that assumption.  It holds -- both legs were handed the pose -- but
            # a leg that came back somewhere else would leave a move in the finished route
            # that nothing has ever checked, and that is worth a line of arithmetic rather
            # than a trust.
            if runs and not np.allclose(runs[-1].states[-1], solved[i][0].states[0]):
                raise PlanningError(
                    "a leg of the detour does not begin where the leg before it ended, "
                    "so the two cannot be joined")
            runs.extend(solved[i])
        raw: list[np.ndarray] = []
        for k, i in enumerate(legs):
            # Consecutive legs meet at a pose both hold, so the boundary is written once.
            raw.extend(raws[i] if k == 0 else raws[i][1:])
        _capture(record, raw)
        with cell.gun_opening(opening):
            # The opening comes back from the refinement rather than being paired with it
            # here: the stand-off trials run inside and may have traded this leg's opening
            # for air around the tool.  A leg that changes hands is still one leg of
            # output at one opening, and the gun still changes only at a pose the robot is
            # standing still at.
            out.append(_refine_runs(cell, runs, zone=cfg.zone, relocate=cfg.relocate,
                                    shortcut_seconds=shortcut_seconds,
                                    polish_seconds=polish_seconds,
                                    check_step=cfg.check_step, opening=opening,
                                    stand_off=cfg.stand_off, gun=cfg.gun,
                                    deadline=cfg.deadline, log=log))
    return out


def _gun_note(opening: float | None) -> str:
    """" with the gun at 40 mm", or nothing at all where the cell has no gun joint.

    ``_opening_lists`` holds ``None`` for a cell without one, and there is no opening to
    name in that case -- naming one anyway raised a TypeError out of the format string,
    turning a transit that merely failed into a crash.
    """
    return "" if opening is None else f" with the gun at {opening:g} mm"


# Two openings closer together than this are the same command as far as the machine is
# concerned: the gun is a mechanism with backlash, not a number.  Anything nearer is a
# rounding artefact -- widest/2 landing on a declared opening, or a bisection rounding onto
# its own neighbour -- and trying it twice buys a second identical failure at full price.
OPENING_TOL_MM = 1e-6


def opening_cap(widest: float, round_mm: float) -> float:
    """The widest opening on the grid: ``widest`` rounded **down** to a multiple.

    Down rather than to nearest because this one is a joint limit.  ``gun_opening_max`` is
    ``2 * arm * sin(limit / 2)``, so it is almost never a round number -- 164.158939 mm on
    the cell here -- and rounding it up would name an opening the gun cannot reach, which
    the endpoint screen would then reject for a reason that looks like geometry.

    What it costs is the last few millimetres of the gun's travel: nothing can be planned
    at 164.16 mm once 160 is the widest offered.  That is the trade the flag is, and
    ``--gun-opening-round-mm 0`` is how to decline it.  The value ships in the waypoints
    as process data -- somebody sets the gun to it -- so a number nobody can dial in is
    worse than four millimetres of swing.
    """
    if round_mm <= 0.0 or widest <= 0.0:
        return float(widest)
    return float(max(0.0, (widest // round_mm) * round_mm))


def snap_opening(value: float, round_mm: float, widest: float) -> float:
    """One opening of the program's own choosing, put on the grid and kept in range.

    For the program's choices only.  A weld's declared opening is process data from the
    study and passes through untouched: rounding it would silently plan a weld at an
    opening nobody asked for, which is the opposite of what this flag is for.
    """
    cap = opening_cap(widest, round_mm)
    value = float(value)
    if round_mm > 0.0:
        value = round(value / round_mm) * round_mm
    return float(min(max(value, 0.0), cap))


def unique_openings(values: list[float], limit: float | None = None) -> list[float]:
    """``values`` in order, without repeats, optionally clamped to ``0 .. limit``.

    Every list of openings that gets walked goes through here, so that "have we tried this
    one already" is answered the same way everywhere.  Order is preserved because these
    lists are preference orders: the first survivor of a duplicate pair is the one whose
    reason for being tried came first.
    """
    out: list[float] = []
    for value in values:
        value = float(value)
        if limit is not None:
            value = min(max(value, 0.0), limit)
        if not any(abs(value - seen) < OPENING_TOL_MM for seen in out):
            out.append(value)
    return out


@dataclass
class GunOpenings:
    """The gun openings one transit may be planned at, in the order they are tried.

    Two lists, because the two phases are asked different questions.  ``main`` is the
    rotation phase one and the Cartesian tree deal their runs round.  Every phase-one run
    is spent whether or not earlier ones solved, so spreading them over several openings
    costs nothing and buys a choice the old order could not make: there the whole
    phase-one budget went to one opening, and the next was reached only once that one had
    failed outright, by which time most of what the transit had to spend was gone.

    ``extra`` holds openings ``main`` does not, and **it is the detour's, not phase
    two's.**  It was phase two's while that was a stage of a transit: phase one had
    already had runs at everything in ``main``, and a longer search was the narrower bet
    spent somewhere new.  Phase two is no longer a stage -- ``_plan_detour`` runs where it
    used to -- and what walks both lists now is the detour, an opening at a time per leg.
    Holding some back is still worth doing for the reason it always was, which is that a
    wider rotation spread thin leaves no opening enough phase-one runs to choose a route
    with.  An empty ``extra`` -- the gun ran out of distinct openings, or none were asked
    for -- costs the detour its widest choice and nothing else.

    Both lists hold only openings the leg's own poses are clear at; see ``_opening_lists``.

    ``pinned`` is the degenerate case, and there are two of them.  A leg that has to fly at
    one opening throughout cannot rotate -- a route through a fallback pose is one leg of
    the output whose two halves are one gun state, and so is either half of a two-leg
    split -- and neither can a cell with no gun joint at all.  Both lists then hold that
    single value, so each phase spends its own runs on it, which is what every opening got
    before this rotation existed.
    """
    main: list[float | None] = field(default_factory=list)
    extra: list[float | None] = field(default_factory=list)

    @classmethod
    def pinned(cls, opening: float | None) -> "GunOpenings":
        """One opening for both phases: the gun is fixed for the whole leg."""
        return cls([opening], [opening])

    @property
    def all(self) -> list[float | None]:
        """Every opening, in preference order, for a caller that fixes one per attempt."""
        return [*self.main, *self.extra]


# Bisection stops splitting a range narrower than this where no rounding is in force.  The
# gun is a mechanism with backlash and some 170 mm of swing, so openings a fraction of a
# millimetre apart are the same command; without a floor the halving never ends.
OPENING_FLOOR_MM = 1.0


def _opening_stream(named: list[float] | None, widest: float, round_mm: float,
                    tried: list[float]):
    """Openings to consider, best first, for as long as the caller keeps asking.

    The named ones come first -- the transit's own two, then closed, widest and half open,
    which between them cover the useful shapes of the gun -- and after them bisections:
    the middle of the widest range nothing has been tried in yet, which is the choice that
    leaves the largest remaining hole as small as possible.  There is no geometry to
    reason from here.  The tip is some 170 mm of swing and which openings clear a fixture
    is not a function of the number, so these are chosen to cover the range rather than to
    be individually plausible.

    ``tried`` is the caller's own list and is read live, so an opening it rejects still
    shapes the gaps exactly as a kept one does -- nothing needs to be offered that value
    twice, whichever way it was turned down.  Rounding to ``round_mm`` keeps the values
    sayable on the shop floor, 45 mm rather than 43.7 mm, at the cost of the split being
    slightly off centre.

    **Everything this chooses is rounded, not only the bisections.**  ``widest`` is a joint
    limit through ``2 * arm * sin(limit / 2)`` and so is never round -- 164.158939 mm here,
    with 82.079469 mm for its half -- and both were yielded raw, which put both numbers
    into shipped waypoints where nobody could set the gun to either.  ``named`` is the one
    thing still passed through untouched, those being the study's own openings.
    """
    cap = opening_cap(widest, round_mm)
    for value in [*(named or []), 0.0, cap, snap_opening(cap / 2.0, round_mm, widest)]:
        yield float(value)
    floor = round_mm if round_mm > 0.0 else OPENING_FLOOR_MM
    while True:
        # Closed and widest bound the search whether or not either was kept, so the
        # bisections cover the gun's whole travel even where the named openings cluster.
        known = sorted({0.0, float(cap), *tried})
        gaps = sorted(zip(known, known[1:]), key=lambda g: g[1] - g[0], reverse=True)
        for lo, hi in gaps:
            if hi - lo < 2.0 * floor:
                return                      # the widest gap left is narrower than a step
            # Snapped and clamped against the *rounded* cap.  Clamping to the raw widest
            # was the other way an unroundable number got out: a bisection rounded past
            # the limit came back as the limit itself.
            mid = snap_opening((lo + hi) / 2.0, round_mm, widest)
            if any(abs(mid - seen) < OPENING_TOL_MM for seen in tried):
                continue                    # rounded onto a neighbour: try a wider gap
            yield mid
            break
        else:
            return


def _run_limit_note(joint: bool, seconds: float, samples: int) -> str:
    """What one sampling run is bounded by, for the log: its samples, or its seconds."""
    return f"{samples} samples" if joint and samples > 0 else f"{seconds:g}s"


def _openings_note(cycle: list[float | None]) -> str:
    """``3 gun openings``, for a log line that has to say how wide a rotation is."""
    if len(cycle) == 1:
        return "the gun as it stands" if cycle[0] is None else "one gun opening"
    return f"{len(cycle)} gun openings"


def _pose_block(cell: Cell, poses: list[tuple[str, np.ndarray]]) -> str | None:
    """Why one of these poses is unusable at the gun's current opening, or ``None``.

    The sampling planner discovers this for itself -- "Goal state is in collision", then a
    run spent failing to seed the goal tree -- but only after the whole time budget has
    gone, and every further run at that opening reaches the same answer just as slowly.
    Two contact queries settle it first.

    Every pose the leg is pinned to is worth checking, not just the goal.  A transit
    leaving a weld is planned at the opening the gun leaves with, and it is the *start*
    that the panel constrains there; a route through a fallback pose has a third.
    """
    for label, q in poses:
        if not cell.in_collision(q):
            continue
        touching = sorted(cell.contact_pairs(q).items(), key=lambda kv: kv[1])
        if touching:
            (first, second), distance = touching[0]
            return (f"the {label} pose has {first} {-distance / cell.man.scale:.1f} mm "
                    f"inside {second}")
        return f"the {label} pose is in collision"
    return None


def _opening_lists(cell: Cell, named: list[float] | None,
                   poses: list[tuple[str, np.ndarray]], *, main_count: int,
                   extra_count: int, round_mm: float = 0.0, log=print) -> GunOpenings:
    """The openings this leg can be planned at, screened and split into the two lists.

    An opening is kept only if it is a distinct value **and** every pose the leg is pinned
    to is clear with the gun held there.  An opening that puts the tip through the panel at
    one end is not a route waiting to be found, and nothing downstream can rescue it: the
    endpoints are where every route at that opening begins and ends.

    A skipped opening costs the lists nothing -- the stream is asked for another -- so the
    two counts are counts of openings that can be planned at.  That is the point of
    screening here rather than inside the run.  "Five openings" meaning "five proposals,
    two of them hopeless" is not a budget anyone can reason about, and under the old order
    the hopeless ones were paid for at full price, one wasted solve each.
    """
    if not cell.gun_joint_name:
        # Nothing to rotate through.  One entry in each list, so both phases run exactly
        # as they did before any of this existed.
        return GunOpenings.pinned(None)
    main_count = max(int(main_count), 1)
    extra_count = max(int(extra_count), 0)
    widest = float(cell.man.gun_opening_max)
    tried: list[float] = []
    kept: list[float] = []
    for value in _opening_stream(named, widest, round_mm, tried):
        if len(kept) >= main_count + extra_count:
            break
        value = float(min(max(value, 0.0), widest))
        if any(abs(value - seen) < OPENING_TOL_MM for seen in tried):
            continue                        # already offered, kept or not
        tried.append(value)
        with cell.gun_opening(value):
            blocked = _pose_block(cell, poses)
        if blocked:
            log(f"      not planning with the gun at {value:g} mm: {blocked}")
            continue
        kept.append(value)
    out = GunOpenings(kept[:main_count], kept[main_count:])
    if log:
        note = ", ".join(f"{v:g}" for v in out.main) or "none"
        extra = ", ".join(f"{v:g}" for v in out.extra)
        # Said "for phase two" until the reading of a log made the point: phase two has
        # not been a stage of a transit since ``_plan_detour`` replaced it, so that line
        # named a stage no run has, and the openings it describes are walked by the
        # detour.  A log line is where a stale name does the most damage -- it is what a
        # reader reasons about the program from.
        log(f"      gun openings: {note} mm for phase one"
            + (f", then {extra} mm held back for the detour" if extra
               else ", none held back for the detour")
            + (f" ({len(tried) - len(kept)} screened out)"
               if len(tried) > len(kept) else ""))
    return out


def _route_fault(cell: Cell, path: list[np.ndarray], check_step: float) -> str | None:
    """The first move of a raw planner route that is not clear here, or ``None``.

    A sampling planner validates its own route, but not under this criterion.  OMPL walks
    a uniform joint-space grid at ``--segment-length-rad``; ``segment_collides`` walks the
    same kind of grid and then bisects wherever the tool moves further than
    ``--check-step-mm``, which where the arm is long is several times finer.  So a route
    can be valid to the planner and blocked here.

    Nothing downstream re-establishes the difference.  ``_path_cost`` scores the route with
    ``segment_cost``, which says outright that it assumes the segment already known clear,
    and the refinement passes only ever check the moves they propose -- so a blocked
    stretch that no cut or relocation happened to land on is refined, split and shipped,
    and is caught, if at all, only by ``_verify_runs`` at the very end.

    Rejecting it here costs one sweep and hands the failure to the retries the caller
    already has: another run of phase one, phase two, the Cartesian tree, or the next gun
    opening.  A run that solves into a blocked route has not solved.

    **The refusal says which test made it**, because the two call for different remedies
    and the message used to name only the move.  The tool-space subdivision is a
    *resolution* disagreement, a state the planner's own joint-space step carried the tool
    across, and is what ``--segment-length-rad`` and ``--check-step-mm`` trade against each
    other.  The joint grid is neither, the cell's grid being the coarser of the two --
    contact there is a state the planner should have seen, and is worth knowing about for
    that reason.

    There used to be a third, and it was the common one: a *margin* disagreement, where
    the scoped weld clearance refused a state the planner's own margin allowed.  That was
    not a resolution problem and no resolution answered it -- counted over the shipped
    logs of seven studies, every one of 161 such refusals fell on the first or the last
    move of its route, where a route crossed a weld's radius and the cell's own floor came
    back, and a step-over has no reason to prefer the ends.  The scope is gone, so the
    planner and this check now work to one margin and only resolution can separate them.
    """
    counters = getattr(cell, "counters", None) or {}
    for k, (a, b) in enumerate(zip(path, path[1:])):
        subdivided = counters.get("subdiv_blocked", 0)
        if cell.segment_collides(a, b, max_step=check_step):
            # The scan stops at the first state it refuses, so a subdivision refusal
            # counted across this one move is that state and no other.
            if counters.get("subdiv_blocked", 0) > subdivided:
                why = (", in contact between two samples of the joint grid, where only "
                       "the tool-space check looks")
            else:
                why = ", in contact on the joint grid"
            return f"move {k} -> {k + 1} of {len(path)} points is blocked{why}"
    return None


# Which search a solution came from.  Reporting only: they are ranked on cost alone.
SAMPLED = "the sampling planner"
STEERED = "the cartesian tree"
JOINTED = "the joint tree"       # the sampling planner's slot, run by weldpath.jointtree


@dataclass
class _Solution:
    """A scored route: penalised cost, plain time, the states, and the gun it was found at.

    The opening travels with the route because the route is only valid at it -- the tip is
    part of the machine that has to fit through the gap -- and because the phases now
    solve at several of them, so which one a route came from is no longer something the
    caller can infer from the order it asked in.

    ``source`` is which search found it, and is reporting only.  Both searches now run on
    every transit and are ranked together, so the winning route no longer says which of
    them produced it -- and that is the one figure that says whether running both is
    buying anything.
    """
    cost: float
    plain: float
    route: list[np.ndarray]
    opening: float | None = None
    source: str = SAMPLED


def _cheapest(candidates: list[_Solution], log) -> _Solution:
    """The lowest-cost solution of a set, with the spread reported where there was one.

    Worth printing rather than just taking: it is the one number that says whether phase
    one's runs are buying anything.  A set whose best and worst are the same cost is a set
    that found the same route every time, and the budget spent sampling for a choice could
    have gone to the phases that search for one at all.

    Ties go to the earlier candidate, which is the earlier opening, the runs having been
    made in the rotation's order.  A route no better than one at the opening the robot
    already holds does not earn a gun change.

    Where the set holds routes from both searches the winner's is named.  The two are
    ranked on one number and the cheaper wins, but which one that was is the only evidence
    there is that the tree is worth the time it now spends on every transit.
    """
    best = min(candidates, key=lambda c: c.cost)
    if log and len(candidates) > 1:
        worst = max(c.cost for c in candidates)
        mixed = (f", from {best.source}"
                 if len({c.source for c in candidates}) > 1 else "")
        log(f"      keeping the best of {len(candidates)} solutions: cost "
            f"{best.cost:.2f} s against {worst:.2f} s for the worst"
            f"{_gun_note(best.opening)}{mixed}")
    return best


def _finish_ranked(candidates: list[_Solution], *, attempts: int, finish,
                   deadline: "Deadline | None" = None, record: list | None = None,
                   log=print) -> tuple[list[Run], float | None]:
    """The cheapest candidate route ``finish`` accepts, over at most ``attempts`` of them.

    ``_finish`` can refuse a route outright, and both of its refusals are properties of
    the route's shape rather than of the transit: ``clear_stop_band`` where a waypoint
    holds joint 5 inside the stop band and can be neither removed nor nudged out of it,
    and ``_verify_runs`` where the finished path will not fly.  So the next candidate is
    worth offering -- a different homotopy class, often at a different gun opening, found
    by a different seed or by the other search entirely.

    Taking only the cheapest threw every other candidate away unexamined, and did so on
    exactly the transits where the searches had found more than one to choose between.
    Measured on Path 3: ``73052-11-R_2t -> 73052-06-R_2t`` solved twice in phase one, at
    115 mm and at 140 mm, refined the cheaper of the two for 366 s, lost it to the stop
    band at waypoint 4 of 8, and went to the detour with the 327.71 s route never
    densified.  914 s of a 1777 s segment, and nothing kept from any of it.

    **What a retry costs depends on the budgets ``finish`` is handed.**  The planner
    defers the shortcut and polish until every segment has been searched, so they reach
    here as zero and an attempt is a densify, a reduction, the stop-band pass and the
    verification.  A caller that does hand over budgets gets them in full on the first
    attempt and clamped to the segment clock on a retry; the clock is asked before each
    retry rather than during one, a finish stopped halfway leaving nothing usable.

    The caller supplies ``finish`` because the two call sites finish differently: one
    passes the transit's own budgets and stand-off trials through, the other is a detour
    leg that defers all of that by construction.  It is passed the candidate and whether
    this is the first attempt, the latter being what lets a retry clamp its budgets to the
    clock while the first does not.

    ``record`` is appended to only for the candidate that succeeds.  A raw route is paired
    with a returned leg by position at the top of this module, so an attempt that captured
    its route and was then refused would leave an entry behind for a leg that never
    shipped -- the same reason ``plan_freespace`` keeps its own captures in a local list.
    """
    if not candidates:
        # Not reachable from either caller -- both raise on an empty set before they get
        # this far -- but guarded here rather than left to ``_cheapest``, whose ``min``
        # would answer an empty set with a ``ValueError``.  That is not a planning failure
        # and would not be caught as one anywhere up the stack.
        raise PlanningError("no candidate route to finish")
    best = _cheapest(candidates, log)
    pool = sorted(candidates, key=lambda c: c.cost)[:max(int(attempts), 1)]
    last: PlanningError | None = None
    for n, cand in enumerate(pool, 1):
        if n > 1:
            if deadline is not None and deadline.ran_out(
                    log, f"the next of {len(pool)} candidate routes"):
                break
            log(f"      offering candidate {n} of {len(pool)} instead: cost "
                f"{cand.cost:.2f} s against {best.cost:.2f} s for the cheapest"
                f"{_gun_note(cand.opening)}, from {cand.source}")
        mine: list = []
        _capture(mine, cand.route)
        try:
            out, flown = finish(cand, n == 1)
        except PlanningError as exc:
            last = exc
            log(f"      that route cannot be finished: {exc}")
            continue
        if record is not None:
            record.extend(mine)
        return out, flown
    if last is not None:
        # The last refusal, not a summary of them: it names the waypoint and the joint
        # value, which is the diagnosis, and the lines above have already said how many
        # were tried.
        raise last
    raise PlanningError("no candidate route to finish")


def _interleave(first: int, second: int) -> list[bool]:
    """``first`` of one kind and ``second`` of another, each kind evenly spread.

    True for the first kind.  Whichever kind is next is the one whose next turn falls
    earliest as a fraction of its own count, so three of one against two of the other come
    out as 1 2 1 2 1 rather than 1 1 1 2 2.  It matters because the phase these order
    stops at the first solution: queueing one kind behind the other would let the ordering
    decide which kind ever got a turn, rather than the clock.
    """
    out: list[bool] = []
    a = b = 0
    while a < first or b < second:
        if b >= second or (a < first and (a + 0.5) / first <= (b + 0.5) / second):
            out.append(True)
            a += 1
        else:
            out.append(False)
            b += 1
    return out


@dataclass
class _Sampler:
    """The two sampling-planner phases, asked of whichever pair of endpoints is wanted.

    ``_plan_direct`` asks them of the whole transit; ``_recut_outside_band`` asks them
    again of the stretches of a Cartesian route that lie outside the band.  Both want the
    same thing -- every phase-one run spent and the cheapest kept, then phase two only if
    nothing solved at all -- under the same budgets, the same profile settings and the
    same reporting.  Holding that here is what lets the recut use *the* phase one and
    phase two rather than a second copy of them that drifts as this one is tuned.

    ``openings`` is what the two phases draw the gun from: phase one deals its runs round
    ``main``, phase two walks ``extra``.  A caller whose route is already committed to one
    opening passes its own single-value rotation instead -- the recut does, its stretches
    belonging to a route that will be flown at one gun state whatever this finds for them.

    ``message`` is the planner's own words for the last failure.  It is left on the object
    rather than returned because only the last one is ever quoted, and threading it back
    out of every call to say the same thing is noise.
    """
    cell: Cell
    ompl: OmplBudget
    segment_length: float
    check_step: float
    # For scoring only.  Nothing here plans differently because of it: OMPL cannot produce
    # linear motion, so the zone says how the route it returns will be flown, not how it
    # is searched for.  See _path_cost.
    zone: "LinearZone | None" = None
    openings: GunOpenings = field(default_factory=lambda: GunOpenings.pinned(None))
    # For scoring only as well, and for the same reason: the gun's weight decides between
    # routes found at different openings, and nothing searches differently because of it.
    gun: "GunPreference | None" = None
    deadline: Deadline = field(default_factory=Deadline)
    continuous_check: bool = False
    # Set, every run here is the joint-space tree instead of OMPL -- ``--joint-tree``.
    # It sits on the sampler rather than beside it because what is being swapped is the
    # *solver for a pair of endpoints*, and every caller that wants one comes through
    # here: phase one, phase two, and the recut's gap joins.  Both budgets travel
    # together so a run can say which it used, and ``OmplBudget``'s run counts and
    # per-run seconds still bound the search -- it is the same question asked the same
    # number of times, by a different planner.
    joint: "JointBudget | None" = None
    log: object = print
    message: str = ""
    # **How many runs this sampler has spent on the joint tree, which is its seed.**  That
    # tree is deterministic in its seed and nothing was varying it, so every run of a phase
    # came back byte for byte the same: measured on one Path 4 leg, four runs of
    # ``phase_one`` at one opening returned the same 13-state route at the same cost to
    # four decimals, where six different seeds gave five distinct routes and one failure.
    # The repeat costs both halves of what a phase is for -- ``_cheapest`` has no choice to
    # rank, and a leg the first seed cannot solve is failed again once per run, at the full
    # per-run clock each time.  A counter rather than the run index because ``phase_one``,
    # ``phase_two`` and the recut's gap joins all reach ``_run`` and only two of them have
    # an index to offer; it is reset per sampler, so a transit is still reproducible.
    # OMPL needs none of this: its generator is its own and these bindings do not reach it,
    # which is why its runs already differ.
    joint_runs: int = 0
    # How many runs of this phase may be in the air at once, or ``None`` for the run's
    # own setting.  Only ever more than one where ``joint`` is set: see ``phase_one``.
    workers: int | None = None

    def phase_one(self, qa: np.ndarray, qb: np.ndarray,
                  label: str = "phase 1",
                  rotation: list | None = None) -> list[_Solution]:
        """Every run, spent whether or not earlier ones solved.  See ``OmplBudget``.

        The runs are dealt round the rotation, one opening each and back to the first when
        it runs out, so a transit that is hopeless at the opening it arrives with no longer
        spends its whole first phase proving it.  Nothing carries between runs -- each
        builds its own tree from scratch -- so the order decides only which openings get
        the odd extra run where the two counts do not divide.

        **That "nothing carries between runs" is what makes the phase parallel.**  Every
        run gets its own seed, its own opening and its own clock, and the phase keeps the
        set rather than stopping at the first that solves -- so running them at once
        changes what the phase costs and not what it finds.  ``phase_two`` is the opposite
        on both counts and is left alone: it stops at the first solution, so running its
        runs together would spend every one of them to find what one of them found.

        **Only where the joint tree is the planner.**  An OMPL run calls
        ``Cell.sync_env`` -- it has to, the planner being handed the environment and
        reading the gun opening off its current state -- and that writes to the one object
        every thread here shares.  Nothing in ``Cell.worker`` makes that safe and nothing
        could, short of a second environment per worker, which is the cost threads were
        chosen to avoid.  So a sampler running OMPL runs its phase one exactly as it did.
        """
        if self.ompl.phase_one_runs <= 0:
            return []
        cycle = list(rotation if rotation is not None else self.openings.main) or [None]
        runs = self.ompl.phase_one_runs
        threads = (parallel.threads(runs, self.workers) if self.joint is not None
                   else 1)
        seconds, samples = self._per_run(self.ompl.phase_one_seconds,
                                         self.ompl.phase_one_samples)
        limit = _run_limit_note(self.joint is not None, self.ompl.phase_one_seconds, samples)
        self.log(f"      {label}: {runs} runs of {limit} each over {_openings_note(cycle)}, "
                 f"keeping the cheapest that solves"
                 + (f", {threads} at once" if threads > 1 else ""))
        # Seeds are handed out here rather than drawn from the counter inside the run, so
        # that run n is the same search however many runs are in the air beside it.  The
        # counter still advances by the whole phase, so a later phase on this sampler
        # carries on past these rather than repeating them.
        first = self.joint_runs
        self.joint_runs += runs
        views = ([self.cell.worker() for _ in range(runs)] if threads > 1
                 else [self.cell] * runs)

        def attempt(index: int, view: Cell):
            def job(log) -> "_Solution | None":
                if self.deadline.expired:
                    return None
                return self._run(qa, qb, self.deadline.clamp(seconds),
                                 f"{label} run {index + 1}",
                                 cycle[index % len(cycle)],
                                 cell=view, seed=first + index, log=log, samples=samples)

            return job

        got = parallel.run([attempt(i, view) for i, view in enumerate(views)],
                           threads, self.log)
        if threads > 1:
            self.cell.absorb(*views)
        self.deadline.ran_out(self.log, label)
        return [one for one in got if one is not None]

    def phase_two(self, qa: np.ndarray, qb: np.ndarray,
                  label: str = "phase 2", rotation: list | None = None,
                  cartesian_runs: int = 0, cartesian_run=None) -> list[_Solution]:
        """Runs until one solves, there being nothing to choose between.

        Where phase one cycles the openings it was given, this walks the ones it was not:
        phase one has already had runs at everything in its own rotation, and a longer
        search where three short ones just failed is the narrower of the two bets on
        offer.  With nothing left to walk there is nothing here to do, and saying so is
        better than a run that repeats one.

        ``cartesian_run`` is the short Cartesian search, spread evenly through the
        sampling runs rather than queued behind them.  Either kind ends the phase by
        solving, so an order that ran one kind out first would decide by the ordering
        which kind ever got a turn.  Each kind walks the openings from the top of the
        list, so both spend their first and best attempt on the best opening left.
        """
        cycle = list(rotation if rotation is not None else self.openings.extra)
        if not cycle:
            self.log(f"      {label}: no gun opening left that phase one has not already "
                     f"had its runs at")
            return []
        ompl_runs = max(self.ompl.phase_two_max_runs, 0)
        tree_runs = max(cartesian_runs, 0) if cartesian_run is not None else 0
        if not ompl_runs and not tree_runs:
            return []
        seconds, samples = self._per_run(self.ompl.phase_two_seconds,
                                         self.ompl.phase_two_samples)
        limit = _run_limit_note(self.joint is not None, self.ompl.phase_two_seconds, samples)
        self.log(f"      {label}: up to {ompl_runs} runs of {limit} each over "
                 f"{_openings_note(cycle)}"
                 + (f", with {tree_runs} Cartesian search"
                    f"{'' if tree_runs == 1 else 'es'} spread through them" if tree_runs
                    else "")
                 + ", stopping at the first solution")
        used = tree_used = 0
        for is_ompl in _interleave(ompl_runs, tree_runs):
            if self.deadline.ran_out(self.log, f"{label} after {used + tree_used} runs"):
                return []
            if is_ompl:
                used += 1
                found = self._run(qa, qb, self.deadline.clamp(seconds),
                                  f"{label} run {used}", cycle[(used - 1) % len(cycle)],
                                  samples=samples)
            else:
                tree_used += 1
                found = cartesian_run(cycle[(tree_used - 1) % len(cycle)], tree_used)
            if found is not None:
                return [found]
        return []

    def solve(self, qa: np.ndarray, qb: np.ndarray, *,
              label: str = "", rotation: list | None = None) -> _Solution | None:
        """Both phases in order, cheapest solution or ``None``.

        For a caller that has nothing to insert between them.  ``_plan_direct`` does --
        the Cartesian tree goes there -- so it drives the two phases itself.
        """
        prefix = f"{label} " if label else ""
        candidates = (self.phase_one(qa, qb, f"{prefix}phase 1", rotation=rotation)
                      or self.phase_two(qa, qb, f"{prefix}phase 2", rotation=rotation))
        return _cheapest(candidates, self.log) if candidates else None

    def _per_run(self, seconds: float, samples: int) -> tuple[float, int]:
        """One run's limits: the joint tree's samples where set, otherwise its seconds.

        A joint-tree run with a sample limit has no time limit of its own -- it gets the
        segment's clock and nothing shorter, so what it is given up after is the number of
        samples it drew.  OMPL takes only a time, and a sample limit of 0 asks for the old
        behaviour, so both of those keep ``seconds`` and no sample limit.
        """
        if self.joint is not None and samples > 0:
            return float("inf"), int(samples)
        return seconds, 0

    def _run(self, qa: np.ndarray, qb: np.ndarray, planning_time: float,
             label: str, opening: float | None = None, *,
             cell: Cell | None = None, seed: int | None = None,
             log=None, samples: int = 0) -> _Solution | None:
        """One sampling-planner solve, scored and reported.  ``None`` when it did not solve.

        ``cell``, ``seed`` and ``log`` are what a run needs to be one of several in the
        air: the cell it may touch, the seed it must use rather than draw, and where its
        lines go.  All three default to the sampler's own, which is the sequential call
        this has always been.  Only the joint tree accepts them -- an OMPL run moves the
        environment and so is never one of several; see ``phase_one``.
        """
        if self.joint is not None:
            return self._run_joint(qa, qb, planning_time, label, opening,
                                   cell=cell, seed=seed, log=log, samples=samples)
        with self.cell.gun_opening(opening):
            # The gun is not an inverse-kinematics variable but it is very much a state
            # one, and the planner reads the state the environment is holding rather than
            # anything in the program it is handed.  Loading a pose here is what puts this
            # run's opening in front of it; before, the run inherited whatever the last
            # collision query happened to have left there.  ``sync_env`` rather than
            # ``set_state`` because collision checking no longer moves the environment
            # at all, and this is one of the few places that has to.
            self.cell.sync_env(qa)
            profiles = ProfileDictionary()
            profiles.addProfile(OMPL_NAMESPACE, "DEFAULT",
                                _ompl_profile(self.segment_length, planning_time,
                                              self.continuous_check, self.log))
            request = PlannerRequest()
            request.env = self.cell.env
            request.instructions = _make_program(self.cell, qa, qb)
            request.profiles = profiles
            t0 = time.time()
            response = OMPLMotionPlanner(OMPL_NAMESPACE).solve(request)
            dt = time.time() - t0
            note = _gun_note(opening)
            if not response.successful:
                self.message = str(response.message)
                self.log(f"      {label}{note}: {self.message} ({dt:.1f}s)")
                return None
            raw = _extract(response.results)
            fault = _route_fault(self.cell, raw, self.check_step)
            if fault is not None:
                self.message = (f"returned a route that is not clear under this cell's "
                                f"own check ({fault})")
                self.log(f"      {label}{note}: {self.message} ({dt:.1f}s)")
                return None
            cost, plain = _path_cost(self.cell, raw, self.check_step, zone=self.zone,
                                     gun=self.gun, opening=opening)
        self.log(f"      {label}{note}: solved in {dt:.1f}s ({len(raw)} raw points, "
                 f"cost {cost:.2f} s against {plain:.2f} s unpenalised)")
        return _Solution(cost, plain, raw, opening)

    def _run_joint(self, qa: np.ndarray, qb: np.ndarray, planning_time: float,
                   label: str, opening: float | None, *,
                   cell: Cell | None = None, seed: int | None = None,
                   log=None, samples: int = 0) -> _Solution | None:
        """:meth:`_run` through the joint-space tree -- ``--joint-tree``.

        ``samples`` above zero is how many samples the search may draw, in place of the
        tree's own ``max_iters``; see :meth:`_per_run`.

        The same question, the same budget and the same scoring, so a run of this is
        comparable with a run of OMPL on the figures in the log.  Three differences are
        deliberate and worth knowing when reading those figures:

        * **No ``sync_env``.**  That exists because OMPL is handed ``cell.env`` and reads
          the gun opening off the state the environment is holding.  This search reads the
          cell, which the ``gun_opening`` block above has already set, so moving the
          environment would be 2.6-4.6 ms of bookkeeping nobody then queries.
        * **``_route_fault`` is still asked**, although the tree validated every edge with
          exactly that call and so cannot fail it.  Keeping it means the two solvers are
          judged by one test rather than on trust, and a refusal here would be a real
          bookkeeping bug rather than a resolution disagreement.  It is nearly free: the
          states are one check step apart and the cell remembers a contact test per state.
        * **The route arrives dense**, every station the search validated, where OMPL
          returns four points typical.  ``_densify_marked`` hands a stretch already inside
          the spacing straight through, so this costs nothing downstream -- it is the same
          footing a Cartesian-tree route arrives on.
        """
        from .jointtree import plan_joint      # deferred: jointtree.py reads this module
        cell = self.cell if cell is None else cell
        log = self.log if log is None else log
        t0 = time.time()
        note = _gun_note(opening)
        # The configured seed is the *first* run's, so a single-run phase reproduces what
        # ``--joint-tree`` would give on its own and a multi-run phase walks on from there.
        # A caller running several at once hands the seed in instead, having dealt them
        # out before any of them started -- a counter read and bumped here would make a
        # run's seed depend on which other runs happened to reach this line first.
        if seed is None:
            seed = self.joint.seed + self.joint_runs
            self.joint_runs += 1
        else:
            seed = self.joint.seed + int(seed)
        # **It goes in every line this run prints.**  The search is deterministic in its
        # seed, so that is the one number saying whether two runs asked the same question,
        # and while nothing printed it four identical runs read as a planner with nothing
        # to offer rather than as a caller that had forgotten to vary anything.  It is also
        # what a reader needs to reproduce one run of a phase on its own.
        at = f"{note}, seed {seed}"
        # Every read and every write below is this run's own cell -- the sampler's where
        # it is running alone, a worker's where it is one of several.  Scoring happens
        # here, inside the run, rather than back at the caller: the cache that measured
        # the route is this cell's, and it is warm exactly here.
        with cell.gun_opening(opening):
            try:
                route = plan_joint(cell, qa, qb, max_step=self.check_step,
                                   label=f"{label}{note}",
                                   budget=replace(self.joint, seconds=planning_time,
                                                  seed=seed,
                                                  max_iters=(samples if samples > 0
                                                             else self.joint.max_iters)))
            except PlanningError as exc:
                self.message = str(exc)
                log(f"      {label}{at}: {self.message} "
                    f"({time.time() - t0:.1f}s)")
                return None
            dt = time.time() - t0
            fault = _route_fault(cell, route, self.check_step)
            if fault is not None:
                self.message = (f"the joint tree returned a route that is not clear under "
                                f"this cell's own check ({fault}), which is a bug rather "
                                f"than a resolution disagreement -- it validated every "
                                f"edge with that same call")
                log(f"      {label}{at}: {self.message} ({dt:.1f}s)")
                return None
            cost, plain = _path_cost(cell, route, self.check_step, zone=self.zone,
                                     gun=self.gun, opening=opening)
        log(f"      {label}{at}: solved in {dt:.1f}s ({len(route)} states, "
            f"cost {cost:.2f} s against {plain:.2f} s unpenalised)")
        return _Solution(cost, plain, route, opening, JOINTED)


def _plan_direct(cell: Cell, qa: np.ndarray, qb: np.ndarray, *, ompl: OmplBudget,
                 segment_length: float, check_step: float,
                 continuous_check: bool = False,
                 shortcut_seconds: float, polish_seconds: float,
                 zone: LinearZone | None = None,
                 direct_clearance: float = 0.0,
                 cartesian: "CartesianBudget | None" = None,
                 joint: "JointBudget | None" = None,
                 relocate: "Relocation | None" = None,
                 openings: "GunOpenings | None" = None,
                 gun: "GunPreference | None" = None,
                 stand_off: "StandOff | None" = None,
                 finish_attempts: int = DEFAULT_FINISH_ATTEMPTS,
                 deadline: "Deadline | None" = None, log=print,
                 record: list | None = None) -> tuple[list[Run], float | None]:
    """A route from ``qa`` to ``qb``, and the gun opening it is to be flown at.

    The opening comes back with the route because it is chosen here: the phases solve at
    several and the cheapest solution wins whichever one it came from, so the caller no
    longer knows it from the order it asked in.  What the caller decides is which openings
    are on offer, and a caller that has already fixed one passes ``GunOpenings.pinned``.

    ``direct_clearance`` is how much air the straight move has to keep, in mm, before it
    is taken in preference to searching for one.  0 asks nothing of it beyond the
    collision check.

    ``gun`` is the weight on the opening itself, which enters every candidate's score --
    see ``_path_cost``.  It reaches the searched routes and not the straight move, which
    is taken at the first opening that clears it rather than being scored against
    anything; ``plan_freespace``'s retune is where that choice is revisited.

    ``finish_attempts`` is how many of the candidate routes may be offered to ``_finish``
    before the transit is given up on -- see ``_finish_ranked``.  Ranking picks the route;
    this is what happens when the route that was picked cannot be reduced to one the
    robot may fly.  1 is the old behaviour, where the cheapest candidate was the only one
    ever densified.
    """
    openings = openings or GunOpenings.pinned(None)
    deadline = deadline or Deadline()

    # The clear straight line first, at each opening in turn.  It is normally the best
    # answer there is -- a sampling planner asked to improve on it can only return it
    # again -- and a collision sweep is nothing beside a phase of solves, so it is worth
    # asking of every opening before any of them is searched.
    for opening in openings.main:
        with cell.gun_opening(opening):
            if cell.segment_collides(qa, qb, max_step=check_step):
                continue
            if direct_clearance > 0.0:
                # Clear and roomy are different questions.  The collision margin says the
                # move does not touch; this says how much air it keeps, and a caller
                # asking for more than the margin gives is asking for the searches --
                # which can put the route somewhere else entirely, as no amount of
                # standing off a straight line can.  Measured over the same walk that
                # proved it clear, bisection included, so a dip between two grid samples
                # counts here exactly as it counts there.
                worst = cell.segment_clearance(qa, qb, max_step=check_step,
                                               floor=direct_clearance)
                if worst < direct_clearance:
                    log(f"      direct move is clear but comes within {worst:.1f} mm of "
                        f"the parts, under the {direct_clearance:g} mm asked of it"
                        f"{_gun_note(opening)}; searching for a route instead")
                    continue
            # "Clear" and "sensible" part company when the line grazes a panel, so when
            # the penalty says this one does, the same pass that stands other routes off
            # is given a chance to bow it away -- there is nothing for OMPL to do here,
            # but plenty for relocation.
            standing_off = False
            if cell.penalty is not None and cell.penalty.enabled and shortcut_seconds > 0:
                raw = cell.move_time(qa, qb)
                cost = cell.segment_cost(qa, qb, max_step=check_step, stops=True)
                standing_off = cost > raw * 1.05
                if standing_off:
                    log(f"      direct move is clear but runs close to the parts (cost "
                        f"{cost:.2f} s against {raw:.2f} s unpenalised)"
                        f"{_gun_note(opening)}; standing it off")
            try:
                # _finish fills the interior in, which a two-point path needs before
                # relocation has anything to move.
                runs, opening = _finish(
                    cell, [qa, qb], zone=zone, relocate=relocate,
                    shortcut_seconds=shortcut_seconds if standing_off else 0.0,
                    polish_seconds=polish_seconds if standing_off else 0.0,
                    check_step=check_step, opening=opening, stand_off=stand_off,
                    gun=gun, deadline=deadline, log=log)
            except PlanningError as exc:
                # Clear as a joint chord is not the same as flyable: with both ends in the
                # band the move ships linear, and _finish verifies it along the tool's
                # line.  This used to raise straight out and write the whole gun opening
                # off without a single sampling run, where a route round the obstacle may
                # well exist.  The search below covers the remaining openings as well, so
                # there is nothing lost in leaving the sweep here.
                log(f"      the direct move is clear as a joint move but not as planned"
                    f"{_gun_note(opening)} ({exc}); searching for a route instead")
                break
            _capture(record, [qa, qb])
            return runs, opening

    # RRTConnect returns the first path it finds, and which homotopy class that lands in
    # is luck -- one run goes over the fixture, the next threads behind it.  The
    # optimisation pass afterwards can shorten a route and stand it off, but it cannot move
    # it to the other side of an obstacle, so whichever class arrives here is the one that
    # ships.  Sampling several solutions and keeping the best-scoring one is therefore the
    # only stage that can make that choice at all -- and since the runs are being spent
    # anyway, dealing them round the openings makes the same choice over a wider set.
    sampler = _Sampler(cell=cell, ompl=ompl, segment_length=segment_length,
                       check_step=check_step, zone=zone, openings=openings, gun=gun,
                       deadline=deadline, continuous_check=continuous_check,
                       joint=joint, log=log)
    candidates = sampler.phase_one(qa, qb)

    tree = cartesian if (cartesian is not None and cartesian.enabled
                         and zone is not None and zone.enabled) else None
    if tree is not None and not deadline.expired:
        # Run whatever phase one did, and rank what it finds against phase one's own.
        #
        # The two searches do not differ in whether they succeed so much as in what they
        # come back with.  OMPL samples joint space uniformly and returns the first route
        # its seed leads it to, so beside a panel it usually returns the one that stands
        # well off it -- there is nothing drawing the search into the gap.  The tree
        # steers along the tool's own line with orientations drawn near the endpoints',
        # which concentrates it into exactly that corridor.  So a phase one that solved is
        # not evidence that the tree had nothing better to offer, and the only way to find
        # out is to run both and score them together, which _cheapest below does over the
        # whole set.  Before this the tree was a fallback and a transit phase one solved
        # never saw it, which meant the cheaper route of the two was never even costed.
        #
        # What that costs is the tree's full budget on every transit that reaches here
        # rather than only on the ones nothing else could reach, and that budget is per
        # gun opening: --cartesian-solve-seconds at each until it solves there and then
        # --cartesian-process-seconds looking for better ones, over
        # --cartesian-gun-openings of them, whether or not a route is already in hand.
        # The segment clock is what bounds the product.
        #
        # No stand-in for a joint-space search where nothing has been found: every route
        # the tree finds is also a joint-space route, so it searches a strict *subset* of
        # that space.  What follows a transit with no candidate is the detour -- below.
        # Still gated on the zone, because a route made of straight moves only earns its
        # cost where linear motion was wanted in the first place.
        found = _cartesian_solutions(cell, qa, qb, tree, check_step, openings.main, log,
                                     deadline=deadline, zone=zone, gun=gun)
        if found:
            # The best of the set is the only one recut: the recut runs the sampling
            # phases on every stretch outside the band, far too dear to spend on routes
            # that are then thrown away.  It is also what makes the tree's route
            # comparable with phase one's -- the stretches where it has no business being
            # a chain of straight moves are replanned before anything is scored.
            best = _cheapest(found, log)
            if tree.recut:
                best = _recut_solution(cell, best, zone=zone, sampler=sampler,
                                       check_step=check_step, gun=gun, log=log)
            candidates.append(best)

    if not candidates:
        # **No phase two here.**  What used to follow -- longer sampling runs, and short
        # Cartesian searches spread through them, at the gun openings phase one had not
        # reached -- is now the detour through the two fallback poses, which
        # ``plan_freespace`` runs when this raises.  The two were never alternatives of
        # the same kind.  Phase two asked the same solver the same question again from a
        # different seed at a different opening; a transit that has beaten the straight
        # chord, every phase-one run and the tree is not one waiting for a longer look at
        # the same space, it is one whose two ends cannot see each other.  And the
        # openings phase two would have walked are walked by the detour per leg, so
        # nothing that was on offer here has been given up -- see ``_plan_detour``.
        raise PlanningError(
            f"freespace transit failed after {max(ompl.phase_one_runs, 0)} sampling run"
            f"{'' if ompl.phase_one_runs == 1 else 's'}"
            + (" and the cartesian tree" if tree is not None else "")
            + (f": {sampler.message}" if sampler.message else ""))

    def finish(cand: _Solution, first: bool) -> tuple[list[Run], float | None]:
        # A retry is work this transit did not used to do, so it takes only the time that
        # is left; the first attempt keeps the budget it always had, or a long segment
        # would start finishing its routes differently for a flag about retries.
        with cell.gun_opening(cand.opening):
            # Shortcut before reducing: the dense path gives the cuts somewhere to land.
            return _finish(cell, cand.route, zone=zone, relocate=relocate,
                           shortcut_seconds=(shortcut_seconds if first
                                             else deadline.clamp(shortcut_seconds)),
                           polish_seconds=(polish_seconds if first
                                           else deadline.clamp(polish_seconds)),
                           check_step=check_step,
                           opening=cand.opening, stand_off=stand_off, gun=gun,
                           deadline=deadline, log=log)

    out, flown = _finish_ranked(candidates, attempts=finish_attempts, finish=finish,
                                deadline=deadline, record=record, log=log)
    log(f"      reduced to {sum(len(r.states) for r in out)} points in "
        f"{len(out)} run{'' if len(out) == 1 else 's'}{_gun_note(flown)}")
    return out, flown


def _cartesian_route(cell: Cell, qa: np.ndarray, qb: np.ndarray, budget: "CartesianBudget",
                     *, seconds: float, seed: int, opening: float | None,
                     check_step: float, label: str, log,
                     zone: "LinearZone | None" = None,
                     gun: "GunPreference | None" = None,
                     samples: int = 0, spent: list | None = None) -> _Solution | None:
    """One Cartesian search at one gun opening, scored as phase one scores its own.

    The gun is not a detail of the check here but part of the shape being steered around:
    a tip 150 mm open sweeps a corridor a tip closed never enters, and the tree's every
    edge is a straight move of that tool.  So a search that failed says something about
    the opening it ran at and nothing about any other.

    ``samples`` above zero is how many samples the search may draw, in place of the
    tree's own ``max_iters``.  A search that fails appends to ``spent`` how many it drew,
    at least one, so a caller counting an opening's samples always moves on.
    """
    from .cartesian import plan_cartesian    # deferred: cartesian.py reads this module
    t0 = time.time()
    with cell.gun_opening(opening):
        cell.set_state(qa)
        try:
            route = plan_cartesian(cell, qa, qb, max_step=check_step, log=log,
                                   label=f"{label}{_gun_note(opening)}",
                                   budget=replace(budget, seconds=seconds, seed=seed,
                                                  max_iters=(samples if samples > 0
                                                             else budget.max_iters)))
        except PlanningError as exc:
            if spent is not None:
                spent.append(max(1, int(getattr(exc, "samples", 0))))
            log(f"      {exc} ({label}{_gun_note(opening)}, {time.time() - t0:.1f}s)")
            return None
        cost, plain = _path_cost(cell, route, check_step, zone=zone,
                                 gun=gun, opening=opening)
    log(f"      {label}{_gun_note(opening)}: solved in {time.time() - t0:.1f}s "
        f"({len(route)} points, cost {cost:.2f} s against {plain:.2f} s unpenalised)")
    return _Solution(cost, plain, route, opening, STEERED)


def _recut_solution(cell: Cell, best: _Solution, *, zone: "LinearZone",
                    sampler: _Sampler, check_step: float, log,
                    gun: "GunPreference | None" = None) -> _Solution:
    """``best`` with its out-of-band stretches replanned, or ``best`` where none were.

    Held at the route's own opening throughout.  Every question the recut asks -- which
    states read near the panel, whether a chord between two cuts is clear, what a joining
    route costs -- is a question about a cell with the tip in a particular place, and the
    answers are being spliced into a route that will be flown with it there.
    """
    with cell.gun_opening(best.opening):
        route = _recut_outside_band(cell, best.route, zone=zone, sampler=sampler,
                                    check_step=check_step, opening=best.opening, log=log)
        if route is best.route:
            return best
        cost, plain = _path_cost(cell, route, check_step, zone=zone,
                                 gun=gun, opening=best.opening)
    log(f"      cartesian tree after the recut: {len(route)} points, cost {cost:.2f} s "
        f"against {plain:.2f} s unpenalised")
    return _Solution(cost, plain, route, best.opening, best.source)


def _wide_box(cell: Cell, clear_mm: float, log) -> tuple | None:
    """The panels and tooling, inflated ``clear_mm`` on every face, or ``None``.

    A sampling box for a search the endpoint box has already failed -- see
    ``cartesian._sample``, which samples the box enclosing both rather than replacing the
    endpoint box.  What
    it buys is room for a detour nobody could have predicted the shape of: the endpoint
    box is drawn round the straight line between the two ends and is the right guess
    almost always, and where it is wrong it is wrong by excluding the only way round.

    Drawn round the fixture rather than taken as a looser margin because the fixture is
    what a detour has to get round, and because that bounds it: the cell is a known size,
    where a margin large enough to cover an unknown detour has no natural figure.  Note
    what it does *not* do -- it is not a reach model, and much of this box is beyond the
    arm.  That is affordable only because a sample is a direction and not a destination; a
    steer moves ``extend_mm`` from a node it already has, so a target the arm could never
    stand at still costs one steer and no more than any other.

    ``None`` where the cell has no static geometry to measure, which is a cell with
    nothing to detour round.
    """
    box = cell.statics_bounds()
    if box is None:
        return None
    lo, hi = box[0] - float(clear_mm), box[1] + float(clear_mm)
    if log:
        log(f"      widening the sampling box to the panels and tooling "
            f"{clear_mm:g} mm clear: {np.round(hi - lo, 0)} mm "
            f"= {float(np.prod(hi - lo)) / 1e9:.2f} m^3")
    return (lo, hi)


def _cartesian_solutions(cell: Cell, qa: np.ndarray, qb: np.ndarray,
                         budget: "CartesianBudget", check_step: float,
                         rotation: list, log,
                         deadline: "Deadline | None" = None,
                         zone: "LinearZone | None" = None,
                         gun: "GunPreference | None" = None,
                         wide_box_mm: float = 0.0,
                         workers: int | None = None) -> list[_Solution]:
    """Cartesian-tree routes for one transit, each scored as phase one scores its own.

    **The budgets are per gun opening.**  Each opening in turn is searched from
    successive seeds until one solves or ``budget.samples`` samples have been drawn over
    all of them (``budget.seconds`` has passed, where ``samples`` is 0), at which point that
    opening is abandoned; once it has solved, further searches run until
    ``budget.process_seconds`` has passed *since that first route*.
    ``budget.gun_openings`` openings are attempted, taken in order from the same rotation
    phase one deals its runs round, or every opening offered where fewer than that exist.

    Per opening rather than per transit because a search that failed is evidence about the
    opening it ran at and about no other.  Before this both figures were counted from the
    first run of the transit, which made them one window shared by every opening: a single
    failing search spent the whole of it and the openings after it were never reached, so
    how many openings a transit saw fell out of how quickly the first one solved.  What it
    costs is that the budgets now multiply by the opening count, which is what
    ``gun_openings`` is for.

    A tree search, like RRTConnect, settles for whichever route its seed leads it to first,
    so more of them is the only way to have a choice.  Each search is given the time left
    in whichever window the opening is in, so a search that fails inside the process window
    consumes the rest of it, and no figure here is overrun by more than the search in hand
    takes to notice.

    Routes accumulate over every opening attempted and the caller ranks the whole set, so
    the opening a route was found at is chosen on what it produced.  There is no endpoint
    screen here: ``_opening_lists`` has already established that both ends are clear at
    every opening in the rotation, which is the one failure no further seed could change.

    Called on every transit, not only on the ones phase one failed, so these budgets are
    now spent whether or not a route is already in hand -- see ``_plan_direct``.

    **``wide_box_mm`` turns the sampling box into two, and only the detour's extractions
    ask for it.**  Where it is set, a seed that follows a failure at the same opening
    samples the panels and tooling inflated by that figure as well as the endpoint box --
    see ``_wide_box``.  It is an argument rather than read off the budget so that the
    decision stays at the call site: a direct transit has other solvers and a route from
    one of them to fall back on, while an extraction has neither, which is what makes a
    wider search worth its dilution there and not here.
    """
    rotation = list(rotation) or [None]
    deadline = deadline or Deadline()
    # A count above the openings offered is read as all of them.  There is no inventing an
    # opening to attempt: the rotation has already been screened, and the ones left out of
    # it are left out because they repeat another or leave a pose of the leg in collision.
    wanted = max(1, min(int(budget.gun_openings), len(rotation)))
    openings = rotation[:wanted]
    threads = parallel.threads(len(openings), workers)
    log(f"      cartesian tree: {_openings_note(openings)}, up to "
        + (f"{budget.samples} samples" if budget.samples > 0 else f"{budget.seconds:g}s")
        + f" on {'each' if wanted > 1 else 'it'} to find a route in "
        f"linear space and {budget.process_seconds:g}s more on better ones"
        + (f", {threads} openings at once" if threads > 1 else ""))
    # Primed here, where it is paid once, rather than inside an attempt, where every
    # opening would pay it: reading the panels' extent costs a pass over every prepared
    # OBJ -- 4.8 s on the cell this was built for -- and the answer is cached on the cell
    # the workers are copied from.  Only where a wide box can be asked for at all, which
    # is the detour's extractions and nothing else.
    if wide_box_mm > 0.0 and threads > 1:
        cell.statics_bounds()
    views = [cell.worker() for _ in openings] if threads > 1 else [cell] * len(openings)

    def attempt(index: int, opening, view: Cell):
        """One gun opening's whole seed loop, which is what runs on one thread."""

        def job(log) -> list[_Solution]:
            found: list[_Solution] = []
            began = time.time()
            solved: float | None = None
            seeds = 0
            wide: tuple | None = None
            spent: list[int] = []       # samples each failed seed drew, before a route
            while True:
                if solved is None and budget.samples > 0:
                    # Abandoned on samples drawn over every seed, not on the clock, so
                    # only the segment's clock bounds the searches until then.
                    samples = budget.samples - sum(spent)
                    if samples <= 0:
                        break
                    left = deadline.clamp(float("inf"))
                else:
                    samples = 0
                    left = deadline.clamp((began + budget.seconds if solved is None else
                                           solved + budget.process_seconds) - time.time())
                if left <= 0.0:
                    # Whether this was the opening's clock or the segment's, there is
                    # nothing more to do at this opening.  Which of the two it was is
                    # reported once by the caller, not once per opening.
                    break
                seeds += 1
                use = budget
                if wide_box_mm > 0.0 and seeds > 1 and solved is None:
                # The first seed at an opening gets the endpoint box, and only a seed
                # following a failure gets the wide one.  Escalation rather than a setting
                # because the two boxes are right in different cases and nothing can tell
                # which case a leg is beforehand: the endpoint box is the tighter search
                # and solves an ordinary extraction in a fraction of a second, while a
                # pocket deeper than it is a leg it cannot solve at all however long it
                # runs -- the box being a hard wall on where the tool may be put.  A
                # failed seed is the evidence, and it is the only evidence there is.
                #
                # Not offered once the opening has solved.  The seeds after that are
                # looking for a *better* route, and the box that produced one is not the
                # thing to change about the search that found it.
                    if wide is None:
                        wide = _wide_box(view, wide_box_mm, log)
                    if wide is not None:
                        use = replace(budget, box=wide)
                got = _cartesian_route(
                    view, qa, qb, use, seconds=left, zone=zone, gun=gun,
                    seed=budget.seed + index * _SEED_BLOCK + seeds - 1, opening=opening,
                    check_step=check_step,
                    label=f"cartesian tree opening {index + 1} run {seeds}"
                          + (" (wide box)" if use is not budget else ""),
                    log=log, samples=samples, spent=spent)
                if got is not None:
                    found.append(got)
                    if solved is None:
                        # Timed from the first route at this opening and not restarted by
                        # a second, or an opening that keeps solving would never be left.
                        solved = time.time()
            return found

        return job

    batches = parallel.run(
        [attempt(i, opening, view)
         for i, (opening, view) in enumerate(zip(openings, views))], threads, log)
    if threads > 1:
        cell.absorb(*views)
    deadline.ran_out(log, "the cartesian tree")
    # Concatenated in opening order rather than in the order attempts finished, so the
    # set handed to the ranking is the same set in the same order whatever the thread
    # count -- and a run with --workers 1 is indistinguishable from one before any of
    # this, bar the seeds.
    return [got for batch in batches for got in batch]


def _far_stretches(near: list[bool]) -> list[tuple[int, int]]:
    """Index pairs bounding each stretch of the route that reads outside the band.

    The bounds are the first and last state of the stretch itself, not the near states
    either side of it, which is what puts the cut *just outside* the band: the near
    stretches keep every state the tree validated for them, and what is given up is only
    what was already out of range.

    A stretch with nothing between its bounds is left out.  There is no route to replan
    there -- the two cuts are adjacent, the move between them is already the only move --
    and it is the shape the apex of a retract makes as it clips out of the band for an
    instant, so it would otherwise buy a full sampling search for no change at all.
    """
    return [(i, j) for i, j in _runs_of(near, False) if j - i >= 2]


def _runs_of(flags: list[bool], value: bool) -> list[tuple[int, int]]:
    """``(first, last)`` index of every maximal run of ``value`` in ``flags``."""
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(flags):
        if flags[i] != value:
            i += 1
            continue
        j = i
        while j + 1 < len(flags) and flags[j + 1] == value:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def _recut_outside_band(cell: Cell, route: list[np.ndarray], *, zone: LinearZone,
                        sampler: _Sampler, check_step: float,
                        opening: float | None = None, log=print) -> list[np.ndarray]:
    """Cut a Cartesian-tree route at the band boundary and re-plan what lies outside it.

    The tree searches linear space over the whole transit, band or no band, because a
    straight tool move is the only edge it has and it still has to reach the far endpoint.
    Only the near-panel half of what comes back was ever the point.  Outside the band a
    route made of straight tool moves is a route drawn from a strict subset of what the
    arm can do, and nothing recommends it there: the long withdrawal a transit makes
    between two welds a few millimetres apart is exactly the shape a joint move crosses
    directly, and the tree cannot produce that move because the tool would not travel in a
    straight line while it was made.

    So each stretch that reads far is handed back to the sampling planner -- phase one,
    and phase two where that finds nothing (``_Sampler.solve``).  The two ends of the
    stretch become waypoints of the finished route; every state between them is dropped,
    whatever profile it would have flown under, because a linear move outside the band is
    precisely what this is here to be rid of.

    Two things it declines to search rather than search badly:

    * **A stretch whose chord is already clear** is answered by that chord, with no run
      spent.  The straight joint move between two states is the quickest route there can
      be between them, so a planner asked to improve on it can only return it again --
      the same reasoning ``_plan_direct`` opens with.
    * **A route with no near states at all** is left alone entirely.  There would be
      nothing to keep, so the "stretch" is the whole transit, and that is the query phase
      one has just failed on. Asking it again with the same budget is the one thing here
      guaranteed to be a waste.

    A stretch the planner cannot join keeps its Cartesian states.  That is a route which
    is known to work, and a worse shape than a joint move is not a reason to have no route
    at all.

    ``opening`` is the gun state the route was found at, and the phases are pinned to it
    rather than left to rotate.  A joining route is spliced into this route, so one found
    with the tip somewhere else is not a route at all; it is two moves nothing has
    checked.  The caller holds the cell at that opening as well -- see ``_recut_solution``
    -- which is what the clearance reads and chord checks here are answered under.
    """
    if len(route) < 3 or not zone.enabled:
        return route
    if log and len(route) > 200:
        log(f"      recut: reading clearance at {len(route)} points to find where the "
            f"route leaves the {zone.near_mm:g} mm band")
    near = [_reads_near(cell, q, zone.near_mm) for q in route]
    if not any(near):
        log("      recut: no state of the route reads near the panel, so there is nothing "
            "to keep and nothing phase one has not already tried; leaving it as it is")
        return route

    cuts = _far_stretches(near)
    if not cuts:
        log("      recut: the route holds no stretch outside the band worth replanning")
        return route
    one = len(cuts) == 1
    log(f"      recut: the route leaves the band in {len(cuts)} "
        f"stretch{'' if one else 'es'}, {'which is' if one else 'each'} replanned as "
        f"joint motion")

    plans: list[tuple[int, int, list[np.ndarray]]] = []
    for n, (i, j) in enumerate(cuts, 1):
        dropped = route[i:j + 1]
        head = (f"      recut {n} of {len(cuts)}: points {i} to {j} of {len(route)}, "
                f"{_tcp_travel(cell, dropped):.0f} mm of tool travel")
        if not cell.segment_collides(route[i], route[j], max_step=check_step):
            log(f"{head}; the joint move between the cuts is clear, so it is the answer")
            plans.append((i, j, [route[i], route[j]]))
            continue
        log(f"{head}; searching for a joining route")
        found = sampler.solve(route[i], route[j], label=f"recut {n}",
                              rotation=[opening])
        if found is None:
            log(f"      recut {n}: no joining route, so this stretch keeps the Cartesian "
                f"one ({sampler.message})")
            continue
        cost, bridge = found.cost, found.route
        # The splice assumes the joining route begins and ends at the states it was asked
        # for.  It does -- the program is built from them -- but a route that did not
        # would leave two moves in the finished path that nothing has ever checked, and
        # that is worth a line of arithmetic rather than a trust.
        if not (np.allclose(bridge[0], route[i]) and np.allclose(bridge[-1], route[j])):
            log(f"      recut {n}: the joining route does not start and end at the cuts, "
                f"so it cannot be spliced in; keeping the Cartesian stretch")
            continue
        was, _ = _path_cost(cell, dropped, check_step, zone=zone)
        log(f"      recut {n}: joined with {len(bridge)} points at cost {cost:.2f} s, "
            f"against {was:.2f} s for the {len(dropped)} Cartesian points it replaces")
        plans.append((i, j, bridge))

    if not plans:
        return route
    # Spliced back to front so that the indices of the stretches still to come are the
    # ones they were found at.  Each bridge already begins and ends on the cut states, so
    # the slice it replaces includes them.
    out = list(route)
    for i, j, bridge in reversed(plans):
        out[i:j + 1] = bridge
    log(f"      recut: {len(plans)} of {len(cuts)} "
        f"stretch{'' if one else 'es'} replanned, {len(route)} points now {len(out)}")
    return out


# ---------------------------------------------------------------------------
# linear motion near the parts
# ---------------------------------------------------------------------------
PTP = "PTP"
LIN = "LIN"


@dataclass
class Run:
    """A stretch of one path that the robot executes under a single motion type."""
    motion: str                     # PTP | LIN
    states: list[np.ndarray]


@dataclass
class LinearZone:
    """Settings for turning the near-panel parts of a transit into linear motion.

    The band proposes every linear move and nothing larger: a move is linear when either
    of its ends reads within ``near_mm`` of the parts, asked of every move, and no leg has
    to qualify before any of its moves may be linear.  What the band proposes, one rule
    takes back -- a move whose ends disagree about a joint's turn number is flown on the
    joint chord, no controller having any way to fly it straight -- and ``reorient_deg``
    bounds what the optimisation passes may build out of what is left.
    """
    near_mm: float = 0.0            # clearance at or under which the route counts as near
    linear_speed_mm_s: float = 0.0  # tool speed cap; 0 leaves linear moves costed on joints
    crossing_penalty_s: float = 0.0  # flat costing-only surcharge on each move that
                                     # reaches into the band from outside it; 0 charges none
    introduce_mm: float = 0.0       # furthest clearance a refinement pass may introduce a
                                    # linear move from; 0 places no limit.  See reach_mm
    reorient_deg: float = 0.0       # furthest a refinement pass may let one straight move
                                    # turn the tool; 0 places no limit

    @property
    def enabled(self) -> bool:
        return self.near_mm > 0.0

    @property
    def reorient_rad(self) -> float:
        """``reorient_deg`` in radians, or 0 for no cap.  See ``MotionModel.reorients``.

        180 deg and above is no cap rather than a wide one, and says so here instead of
        leaving every caller to find out.  The measure is the geodesic angle between two
        orientations, which cannot exceed pi, so a figure at or above it can never bite.
        """
        if not 0.0 < self.reorient_deg < 180.0:
            return 0.0
        return float(np.deg2rad(self.reorient_deg))

    @property
    def reach_mm(self) -> float:
        """How far out a pass may introduce a linear move, in mm.  See ``overreaches``.

        Never under the band itself.  A move with both ends inside the band is linear by
        the endpoint rule wherever it runs, so there is nothing for a pass to introduce
        there; a limit tighter than the band would refuse the reshaping ``demotes``
        deliberately permits and leave the passes unable to touch a near-panel stretch at
        all.  0 switches the rule off.
        """
        return max(self.introduce_mm, self.near_mm) if self.introduce_mm > 0.0 else 0.0


def _flatten(runs: list[Run]) -> list[np.ndarray]:
    """The one point list a set of runs describes; consecutive runs share their boundary."""
    if not runs:
        return []
    out = list(runs[0].states)
    for run in runs[1:]:
        out.extend(run.states[1:])
    return out


def _refine_runs(cell: Cell, runs: list[Run], *, zone: "LinearZone | None",
                 shortcut_seconds: float, polish_seconds: float, check_step: float,
                 relocate: "Relocation | None" = None,
                 opening: float | None = None, stand_off: "StandOff | None" = None,
                 gun: "GunPreference | None" = None,
                 deadline: "Deadline | None" = None, seed: int = 0,
                 log=print) -> tuple[list[Run], float | None]:
    """Optimise an already-split route and split it again.

    Used wherever a leg was planned without a refinement budget and is refined afterwards:
    every leg, once every segment has been searched (``toolpath._refine_pending``), and
    each gun-state group of a detour as ``_join_detour`` assembles it -- each refined with
    its own opening in force.  The split is redone rather than
    preserved, since the passes move the waypoints and a move's profile follows its ends.
    """
    pieces, chosen = _refine_chain(
        cell, [runs], zone=zone, shortcut_seconds=shortcut_seconds,
        polish_seconds=polish_seconds, check_step=check_step, relocate=relocate,
        opening=opening, stand_off=stand_off, gun=gun, deadline=deadline, seed=seed,
        log=log)
    return pieces[0], chosen


def _refine_chain(cell: Cell, pieces: list[list[Run]], *, zone: "LinearZone | None",
                  shortcut_seconds: float, polish_seconds: float, check_step: float,
                  relocate: "Relocation | None" = None,
                  opening: float | None = None, stand_off: "StandOff | None" = None,
                  gun: "GunPreference | None" = None,
                  deadline: "Deadline | None" = None, seed: int = 0,
                  names: list[str] | None = None,
                  holds: list | None = None,
                  log=print) -> tuple[list[list[Run]], float | None]:
    """Refine consecutive legs as one route, and cut it back into legs where they met.

    Each piece is a leg as the search left it, and each ends where the next begins: at a
    flexible via, which is what lets them be one route here (see
    ``toolpath._refine_pending``).  The joins are kept through every pass -- ``polish`` may
    relocate one and the stand-off may back it off with the rest, but nothing deletes it --
    and the refined route is cut at wherever each ended up, so every piece still runs from
    one locator to the next and the segments either side still meet.  One piece is a leg
    refined on its own, which is all ``_refine_runs`` is.

    All of it is refined at one opening, so every piece has to be flown at the same one;
    a join where the gun changes is a fixed point, and the caller's to leave unjoined.

    ``names`` labels the joins, for the stage trace.

    ``holds`` is one entry per join, ``None`` or a test a state at that join must pass:
    a flexible via taught a configuration may move, but only within it.  ``polish`` and
    ``clear_stop_band`` refuse a move of the join that fails it, and the refined route is
    checked here too, so a pass that moved one some other way fails the attempt and the
    route it had stands.
    """
    pts = _flatten(pieces[0])
    keep: list[int] = []
    for piece in pieces[1:]:
        keep.append(len(pts) - 1)
        pts.extend(_flatten(piece)[1:])
    if len(pts) < 2:
        return pieces, opening
    model = MotionModel(cell, max_step=check_step, zone=zone)
    stagetrace.route("refining a leg planned earlier without a budget" if not keep else
                     f"refining {len(pieces)} legs planned earlier without a budget, as "
                     f"one route through flexible "
                     f"{'via' if len(keep) == 1 else 'vias'} "
                     + ", ".join(names or [str(k) for k in keep]))
    stagetrace.note(_trace_zone(zone))
    stagetrace.stage("input", model, pts)
    refined, chosen = _refine(model, pts, shortcut_seconds=shortcut_seconds,
                              polish_seconds=polish_seconds, relocate=relocate,
                              opening=opening, stand_off=stand_off, gun=gun,
                              check_step=check_step, deadline=deadline, seed=seed,
                              keep=keep, holds=holds, log=log)
    for i, k in enumerate(keep):
        test = holds[i] if holds and i < len(holds) else None
        if test is not None and not test(refined[k]):
            label = names[i] if names and i < len(names) else f"join {i + 1}"
            raise PlanningError(f"the refinement moved flexible via '{label}' out of its "
                                f"taught configuration")
    if not _same_opening(chosen, opening):
        # The stand-off moved the gun and left it there; the split and the verification
        # have to read the leg at the opening it will be flown at, not the one it was
        # planned at.  See ``_refine``.
        model = MotionModel(cell, max_step=check_step, zone=zone)
    cuts = [0, *keep, len(refined) - 1]
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        # Every pass is meant to keep these in order and apart; a route that has lost one
        # cannot be cut back into its legs, and is refused like any that fails its checks.
        raise PlanningError(f"refined route lost track of its flexible vias "
                            f"(cut at {cuts[1:-1]} of {len(refined)} points)")
    out = []
    for a, b in zip(cuts, cuts[1:]):
        runs = _split_runs(model, refined[a:b + 1])
        _traced_verify(model, runs, "refined leg", log=log)
        out.append(runs)
    return out, chosen


def _report_work(cell: Cell, before: dict[str, int], elapsed: float, log) -> None:
    """What the passes actually asked of the cell, and how much of it was avoided.

    The budgets are wall clock, so a pass that gets through five candidates in fifty
    seconds has spent them somewhere.  These are the primitives it can have spent them on,
    printed as a difference so each transit reports its own share.
    """
    counters = getattr(cell, "counters", None)
    if not log or not counters or before is None:
        return
    d = {k: v - before.get(k, 0) for k, v in counters.items()}
    asked = d["clearance"] + d["clearance_hits"]
    served = 100.0 * d["clearance_hits"] / asked if asked else 0.0
    fused = d.get("clearance_fused", 0)
    # What the shared walk saved, in the currency it saved it in: a fused query rode on a
    # state load the collision check had already paid for, so without it the loads would
    # have been this much higher.
    share = f", {fused} of them off a walk already made" if fused else ""
    # Which of the two resolutions a refused move was refused by.  Measured over 80
    # sampler solves it was always the tool-space bisection and never the joint grid, and
    # this counts that rather than repeating it -- it is also what says whether
    # --coarse-check-stride or --subdivide-coarsest-first is the one worth turning on.
    grid, sub = d.get("scan_blocked", 0), d.get("subdiv_blocked", 0)
    early = d.get("scan_blocked_early", 0)
    where = (f"; {grid} moves refused on the joint grid"
             + (f" ({early} in its sparse pass)" if early else "")
             + f" and {sub} by the tool-space subdivision" if grid or sub else "")
    # Which probe the queries actually went to, each threshold having its own manager.
    # The total alone cannot tell a 50 mm band read from a 120 mm reach read in a pass,
    # and the two differ about twofold in cost -- so without this there is no way to say
    # where a transit's clearance time went.
    widths = sorted(((k.split(":", 1)[1], v) for k, v in d.items()
                     if k.startswith("probe:") and v > 0), key=lambda kv: -kv[1])
    byprobe = ("; by probe " + ", ".join(f"{n} at {w} mm" for w, n in widths)
               if widths else "")
    # The contact test is remembered per state, as clearance is, and for a pass that is
    # mostly re-asking: a station on a tracked line is tested as the inverse kinematics'
    # answer and again as an end of the gap either side of it.
    tests = d["collision_tests"]
    wanted = tests + d.get("collision_hits", 0)
    remembered = (f" ({100.0 * (wanted - tests) / wanted:.0f}% of {wanted} served from "
                  f"cache)" if wanted > tests else "")
    log(f"      work: {d['clearance']} clearance queries ({served:.0f}% of {asked} served "
        f"from cache{share}), {tests} collision tests{remembered}, "
        f"{d['state_loads']} state loads, {d['fk']} forward kinematics, "
        f"in {elapsed:.1f}s{where}{byprobe}")


def _finish(cell: Cell, path: list[np.ndarray], *, zone: "LinearZone | None",
            shortcut_seconds: float, polish_seconds: float, check_step: float,
            relocate: "Relocation | None" = None,
            opening: float | None = None, stand_off: "StandOff | None" = None,
            gun: "GunPreference | None" = None,
            deadline: "Deadline | None" = None,
            log=print) -> tuple[list[Run], float | None]:
    """Densify a freshly planned route, optimise it, then split it by motion type.

    The route arrives as the handful of states the sampling planner happened to stop at,
    so it is filled in first: every pass below wants the route, not the tree's nodes, and
    a shortcut pass given four points has almost nothing to work with.

    Optimisation runs before the split, not after.  The passes are profile aware -- a move
    that will be executed linearly is costed under the tool speed cap and collision
    checked along the straight line the tool will really take -- so they can reshape a
    near-panel stretch without misjudging it.  The old order linearised first precisely
    because the passes could not do that, and then had to leave the result untouched.

    Which profile governs a move is decided per move, from where its two ends sit, so the
    split at the end is a reading of the finished path rather than a decision imposed on
    it.

    ``opening`` is the gun state the caller has in force, and it comes back because
    ``_stand_off`` may have traded it for air around the tool -- see ``_refine``.  A caller
    that passes none gets none back, which is a cell with no gun joint and a leg refined
    with no budget alike.
    """
    before, t0 = getattr(cell, "counters", None), time.time()
    before = dict(before) if before is not None else None
    # One sampling pass.  There were two while a per-leg gate stood here: the fill has to
    # follow the curve each move will really be flown along, which needs a model, and the
    # model could not be built until the gate had said whether the leg was to have a zone
    # at all -- so the route was sampled once along the chord to answer that, and again
    # along the real curves afterwards.  Nothing asks that question now.  The band answers
    # it per move through MotionModel.motion, so the model exists before anything is
    # sampled and the profile-aware fill is the only fill.
    model = MotionModel(cell, max_step=check_step, zone=zone)
    dense, anchors = _densify_marked(cell, path, check_step, model=model)
    refining = shortcut_seconds > 0 or polish_seconds > 0
    stagetrace.route("planned route, refinement budgets "
                     + ((relocate or Relocation()).limits_note(shortcut_seconds, polish_seconds)
                        if refining else
                        "none (unrefined for now: may be refined again later or discarded)"))
    stagetrace.note(_trace_zone(zone))
    stagetrace.stage("solver", model, path, sources=range(len(path)))
    stagetrace.stage("densify", model, dense, sources=anchors)
    refined, chosen = _refine(model, dense, shortcut_seconds=shortcut_seconds,
                              polish_seconds=polish_seconds, relocate=relocate,
                              anchors=anchors, opening=opening, stand_off=stand_off,
                              gun=gun, check_step=check_step, deadline=deadline, log=log)
    if not _same_opening(chosen, opening):
        # See ``_refine``: the gun has moved and stayed moved, so the split and the
        # verification need a model that has not already read the band at the old opening.
        model = MotionModel(cell, max_step=check_step, zone=zone)
    runs = _split_runs(model, refined)
    _traced_verify(model, runs, "planned route", log=log)
    _report_work(cell, before, time.time() - t0, log)
    if log:
        lin = sum(1 for r in runs if r.motion == LIN)
        if lin:
            moves = sum(len(r.states) - 1 for r in runs if r.motion == LIN)
            log(f"      {lin} linear runs over {moves} moves, "
                f"{len(runs) - lin} joint runs, {len(refined)} waypoints")
    return runs, chosen


def _trace_zone(zone: "LinearZone | None") -> str:
    """Which band is in force, as the stage trace reports it."""
    if zone is None or not zone.enabled:
        return "linear band: off, every move is PTP"
    cap = (f", cap {zone.reorient_deg:g} deg of tool rotation per straight move"
           if zone.reorient_rad > 0.0 else "")
    return (f"linear band: {zone.near_mm:g} mm, a move is LIN when either end reads "
            f"inside it and its ends share every joint's turn number "
            f"(reach {zone.reach_mm:g} mm{cap})")


def _traced_verify(model: "MotionModel", runs: list[Run], where: str, log=None) -> None:
    """:func:`_verify_runs`, with its verdict and the shipped split in the stage trace."""
    try:
        _verify_runs(model, runs, where, log=log)
    except PlanningError as exc:
        stagetrace.note(f"verify: FAILED, route discarded: {exc}")
        raise
    stagetrace.note("verify: passed; ships as " + ", ".join(
        f"{r.motion} x{len(r.states) - 1}" for r in runs))


def _verify_runs(model: "MotionModel", runs: list[Run], where: str, log=None) -> None:
    """Check a finished route along the path each of its moves will really take.

    The optimisation passes check the moves they *propose*, and only those.  ``shortcut``
    never offers an adjacent pair -- ``_try_cut`` returns early on ``j - i < 2`` -- and
    ``simplify``'s reach loop runs ``while j > i + 1``, so the pair it finally settles on
    is appended without a check.  A move that came out of ``_densify_marked`` and that
    nothing happened to replace therefore leaves here carrying only the guarantee the
    route arrived with.

    That guarantee is weaker than this module's.  A sampling planner validates a uniform
    joint-space grid at ``--segment-length-rad``; ``segment_collides`` lays down the same
    kind of grid and then bisects it again wherever the tool travels further than
    ``--check-step-mm``, which where the arm is long is several times finer.  So a route
    can be valid to the planner and blocked here.

    Both profiles are swept, each along the path it will really take: the Cartesian line
    for ``LIN``, the joint chord for ``PTP``.  Sweeping only the linear runs, as this once
    did, did not make the joint runs sound -- it only meant nobody had looked at them, and
    a blocked move landing in one left no trace at all.

    This is the check :func:`validate` makes in ``toolpath._assemble``, brought forward to
    where it can still be acted on.  Raised from ``_finish`` it is a ``PlanningError`` like
    any other, and the caller offers the next candidate, the next gun opening or a fallback
    pose; raised from ``_refine_runs`` the refinement attempt is dropped and the searched
    route stands; raised in ``_assemble`` it fails the segment.
    """
    for run in runs:
        linear = run.motion == LIN
        kind = "linear" if linear else "joint"
        for k, (a, b) in enumerate(zip(run.states, run.states[1:])):
            if not model.blocked(a, b):
                continue
            fault = (_linear_fault(model, a, b) if linear
                     else _joint_fault(model, a, b))
            how = ("in a straight line" if linear else "as a joint move")
            if log:
                log(f"      ! the finished route is not traversable {how} "
                    f"at move {k} -> {k + 1} of a {kind} run; discarding it")
                log(f"        {fault}")
            raise PlanningError(
                f"{where}: a {kind} run is not traversable at move {k} -> {k + 1} "
                f"({fault})")


def _joint_fault(model: "MotionModel", a: np.ndarray, b: np.ndarray) -> str:
    """Why this joint move is blocked, and whether a coarser check could have seen it.

    ``segment_collides`` is two tests at once: a uniform grid at ``--check-step-deg``, and
    a bisection of that grid wherever the tool moves further than ``--check-step-mm``
    between samples.  A move can pass the first and fail the second, and that is exactly
    the move a sampling planner hands over believing it valid -- OMPL checks a uniform
    joint-space grid and nothing else.

    Saying which of the two tripped separates a route that was never clear from one this
    module is merely the first to look at closely enough, and those want different fixes.
    """
    cell = model.cell
    travel = _tcp_travel(cell, [a, b])
    span = float(np.max(np.abs(np.asarray(b, dtype=float) - np.asarray(a, dtype=float))))
    head = (f"{travel:.0f} mm of tool travel over {np.degrees(span):.1f} deg of joint "
            f"motion, against a {model.tool_step:g} mm tool step")
    if _grid_blocked(cell, a, b, model.max_step):
        return f"{head}; blocked on the joint grid alone, so the route was never clear"
    return (f"{head}; clear on the joint grid alone -- only the tool-space subdivision "
            f"sees it, and that is finer than the sampling planner ever checked")


def _grid_blocked(cell: Cell, a: np.ndarray, b: np.ndarray, max_step: float) -> bool:
    """The uniform joint-space half of ``segment_collides``, without the tool bisection.

    Mirrors that method's base grid rather than calling it with the tool step turned off,
    which would mean writing to a field the whole cell shares.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    delta = b - a
    n = max(2, int(np.ceil(float(np.max(np.abs(delta))) / max_step)) + 1)
    return any(cell.in_collision(a + t * delta) for t in np.linspace(0.0, 1.0, n))


def _linear_fault(model: "MotionModel", a: np.ndarray, b: np.ndarray) -> str:
    """Why this move is not traversable in a straight line, said in enough detail to act on.

    "not traversable" covers three quite different faults, and they want different fixes.
    The move may be too coarse to have been checked as a line in the first place: below
    ``--check-step-mm`` of tool travel ``plan_linear`` places no station between the ends,
    so the linear test reduces to the joint one and the two cannot disagree -- a refusal
    therefore means the step carried the tool further than that, which is a property of
    how the route was spaced rather than of the geometry.  The line may have no inverse
    kinematics somewhere along it, which is a reachability problem.  Or it may be clear at
    every station and blocked in a gap between two of them, which is geometry.

    Whether the joint chord is clear separates the last case again: a chord that is also
    blocked means the route was never sound, while a clear one means the two curves have
    parted company over this step, and that is what densifying more finely would fix.

    Only ever called on a move that has already failed, so it re-does the work the verdict
    came from.  That is one repeat per discarded route, against the difference between
    knowing a route failed and knowing why.
    """
    cell = model.cell
    pa, pb = cell.pose_mm(a), cell.pose_mm(b)
    travel = float(np.linalg.norm(pb[:3, 3] - pa[:3, 3]))
    step = model.tool_step
    chord = ("clear" if not cell.segment_collides(a, b, max_step=model.max_step)
             else "also blocked")
    head = (f"{travel:.0f} mm of tool travel against a {step:g} mm linear step, "
            f"joint chord {chord}")
    try:
        chain = plan_linear(cell, pa, pb, a, step_mm=step, step_rad=model.max_step)
    except PlanningError as exc:
        return f"{head}; {exc}"
    ends = _line_end_fault(chain, a, b)
    if ends is not None:
        return f"{head}; {ends}"
    chain[0] = np.asarray(a, dtype=float)
    chain[-1] = np.asarray(b, dtype=float)
    gap = next((j for j, (x, y) in enumerate(zip(chain, chain[1:]))
                if cell.segment_collides(x, y, max_step=model.max_step)), None)
    if gap is None:                     # the verdict has changed under us; say so plainly
        return f"{head}; no fault found on a second look"
    return (f"{head}; clear at all {len(chain)} stations but blocked between "
            f"{gap} and {gap + 1}")


def _tcp_travel(cell: Cell, states: list[np.ndarray]) -> float:
    """Distance the tool centre point covers along a joint path, in manifest units.

    ``fk`` answers in environment units, which are metres, while every threshold this is
    measured against is quoted in the manifest's own units.  Converting here rather than at
    the caller keeps the two from being compared raw, which read a 1.8 m stretch as 1.8
    against a 250 mm threshold and so failed every length test there was.
    """
    points = [cell.tcp_at(q) for q in states]
    raw = float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))
    return raw / cell.man.scale


def _chain_scan(cell: Cell, chain: list[np.ndarray], check_step: float,
                factors: bool = False) -> tuple[bool, list[float] | None]:
    """Whether the joint gaps between a tracked line's stations are blocked, and the
    penalty factors read off the same walk.

    ``plan_linear`` clears the stations it places; this clears the gaps between them.

    The linear counterpart of :meth:`weldpath.cell.Cell.segment_scan`, and it exists for
    the same reason: a caller that installs this chain wants a factor at every point of
    it, and asking for them afterwards loads every state a second time to measure a
    clearance the contact test had the transforms for.  The gaps are walked here either
    way, so the second question is answered where the first one already is.

    The factors returned are those of the **chain points**, one per point, and not of the
    grid inside each gap.  The chain is what gets installed -- its points become path
    points and are what the cost is summed over -- while the grid inside a gap exists to
    prove the gap clear and is thrown away.  Returning the finer sampling would price a
    move by states that are nowhere in it.

    Each gap's scan reports both its ends, so the shared point between two gaps is read
    from the first of them and the last point from the final gap; taking both would be
    the same figure from the same cache, but the pairing would no longer be one for one
    with ``chain``, which is what the caller indexes by.
    """
    out: list[float] | None = [] if factors else None
    for a, b in zip(chain, chain[1:]):
        hit, facs = cell.segment_scan(a, b, max_step=check_step, factors=factors)
        if hit:
            return True, None
        if factors:
            out.append(facs[0])
    if factors:
        out.append(facs[-1] if len(chain) > 1 else cell.penalty_factor(chain[0]))
    return False, out


def _reads_near(cell: Cell, q: np.ndarray, near_mm: float) -> bool:
    """Whether ``q`` is within ``near_mm`` of the parts, as far as the clearance query knows.

    A reading saturates at the probe that took it, so a reading at the probe is "nothing
    seen" and not a distance, and it has to be kept out of an at-or-under test.  Compared
    as a distance it passed whenever the probe was no wider than the band: every state of
    every leg read as near, and nearly every move shipped linear.

    Both halves of that test, and the choice of a manager wide enough to make it, are
    ``Cell.clearance_within``'s now.  They moved because the test needs the probe the
    reading came off and this caller can no longer know it: each threshold gets a manager
    sized to itself, so ``near_mm`` is decided by a ``near_mm`` probe rather than by the
    widest one anything in the program asked for -- 81 ms a query against 180 at the
    145 mm that widest probe then was, measured on Path 4's cell.  Nothing about the
    answer changed.
    """
    return cell.clearance_within(q, near_mm)


def _split_runs(model: "MotionModel", pts: list[np.ndarray]) -> list[Run]:
    """Group a finished path into runs of one motion type.

    The type of a move is asked of the model, so it is decided by where the waypoints
    ended up rather than by where they started -- the passes move them.  Consecutive runs
    share their boundary point: it is the last waypoint of one and the first of the next,
    which is what makes a waypoint's own marking the move that arrives at it.
    """
    if len(pts) < 2:
        return [Run(PTP, list(pts))]
    runs: list[Run] = []
    start = 0
    current = model.motion(pts[0], pts[1])
    for k in range(1, len(pts) - 1):
        nxt = model.motion(pts[k], pts[k + 1])
        if nxt != current:
            runs.append(Run(current, pts[start:k + 1]))
            start, current = k, nxt
    runs.append(Run(current, pts[start:]))
    return runs



def validate(cell: Cell, path: list[np.ndarray], max_step: float = 0.05, *,
             motion: str = PTP, zone: "LinearZone | None" = None) -> str | None:
    """Re-check a finished path; returns a description of the first bad move, or None.

    ``motion`` is the profile the phase will be executed under, and it decides which path
    each move is checked along: the joint chord for ``PTP``, the straight line the tool
    really takes for ``LIN``.  Checking a linear move in joint space would be checking a
    curve the robot does not follow, which is the one thing a final validation must not do.
    """
    linear = motion == LIN and zone is not None and zone.enabled
    model = MotionModel(cell, max_step=max_step, zone=zone) if linear else None
    fault = "reachable in a straight line" if linear else "collision free"
    for k, (a, b) in enumerate(zip(path, path[1:])):
        bad = ((not model.linear_ok(a, b)) if linear
               else cell.segment_collides(a, b, max_step=max_step))
        if bad:
            return f"move {k} -> {k + 1} is not {fault}"
    return None


# ---------------------------------------------------------------------------
# linear (Cartesian) motion
# ---------------------------------------------------------------------------
def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Shortest rotation angle, in radians, taking ``Ra`` onto ``Rb``.

    The geodesic angle on SO(3): the single rotation about a single axis that takes one
    orientation to the other, which is the one reading of "how far the tool turned" that
    does not depend on how the orientation is parameterised.  Euler angles do -- a flip
    reads as anything between 0 and 540 deg depending on the convention and on which axis
    happens to be degenerate -- and summing joint deltas does not measure the tool at all.
    Takes either the 3x3 blocks or the whole 4x4 poses; the translation is ignored.

    Taken as ``atan2(2 sin(theta), 2 cos(theta))`` from the relative rotation's skew part
    and trace, not as ``arccos`` of the trace alone.  ``arccos`` is flat at 1, so it cannot
    resolve a small angle: a rotation compared with itself, whose trace is 3 give or take
    rounding, came back as anything up to 5.6e-8 rad -- above 1e-9 for 480 of 2000 random
    rotations.  The Cartesian tree decides its two halves have met on a turn under 1e-9,
    so a quarter of the time the test could not pass at all: the connect sat on the goal
    pose adding zero-length steps until the budget ran out, 3982 nodes from one sample on
    a 300 mm straight retract that joins in 6 once the angle reads true.

    The skew part is itself a difference of near-equal entries, but one that cancels to
    rounding error, so the angle it gives near zero is of that order rather than its
    square root.

    **Defined once.**  A second, ``arccos`` definition further down this module shadowed
    this one from 2026-11-23 to 2026-11-26, bringing the fault above back: 709 of 2000
    random rotations compared with themselves read over 1e-9.
    """
    R = np.asarray(Ra, dtype=float)[:3, :3].T @ np.asarray(Rb, dtype=float)[:3, :3]
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.arctan2(s, np.trace(R) - 1.0))


def interpolate_pose(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Linear in position, shortest-arc slerp in orientation."""
    out = np.eye(4)
    out[:3, 3] = a[:3, 3] + t * (b[:3, 3] - a[:3, 3])
    Ra, Rb = a[:3, :3], b[:3, :3]
    R = Ra.T @ Rb
    angle = rotation_angle(Ra, Rb)
    if angle < 1e-9:
        out[:3, :3] = Ra
        return out
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    norm = float(np.linalg.norm(skew))
    if norm > 1e-6:
        axis = skew / norm                  # |skew| = 2 sin(angle)
    else:
        # A half turn: the skew part vanishes and carries no axis.  R = 2 a a^T - I there,
        # so the axis is the largest column of (R + I), whichever sign it comes out with --
        # a half turn about a and about -a are the same rotation.
        M = R + np.eye(3)
        axis = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        axis = axis / np.linalg.norm(axis)
    th = angle * t
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    out[:3, :3] = Ra @ (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K))
    return out


# Most a joint may move between two stations of one straight tool move, and furthest a
# tracked line may end from the state it was asked to reach.  Measured on Path 1's linear
# moves the stations moved 0.031 rad at most and the ends landed within 1.1e-4 rad, so
# both leave wide headroom; what they catch is a branch flip or a whole extra turn, which
# the controller cannot make inside one straight move.
LINE_JUMP_RAD = 0.5
LINE_END_TOL_RAD = 1e-2


# A joint's turn number is which ``2 * pi`` sector it sits in, the boundaries falling on
# the odd multiples of pi, and a controller carries it as part of the configuration a move
# is flown in.  ``_TURN_SECTOR`` is that period.
#
# Deliberately not covered by ``LINE_JUMP_RAD``, and the two catch different things.  The
# jump rule tests the step between two stations, so it catches a turn that arrives as a
# *jump* -- the 2*pi gap ``cartesian.plan_cartesian`` refuses between its two trees.  A
# route that walks across a boundary in small steps passes the jump rule at every station,
# each one a legal continuous solve, and changes the turn number all the same.  Measured on
# Path 1: joint 6 crossed -180 deg inside one 881 mm LIN move carrying 157 deg of wrist
# travel, having crossed it in a PTP move of 2.9 deg before the route was reduced.
_TURN_SECTOR = 2.0 * np.pi

# How near a boundary a state may sit without being read as across it.  Joint 3's upper
# limit on these cells is exactly pi, so a state at its limit sits exactly on a boundary
# and which sector it belongs to is a matter of float luck; a move that merely touches one
# has not crossed it.
_TURN_EDGE_TOL_RAD = 1e-6


def _turn_sector(value: float) -> int:
    """Which ``2 * pi`` sector a joint value sits in; sectors break on odd multiples of pi."""
    return int(np.floor((float(value) + np.pi) / _TURN_SECTOR))


def turn_crossings(a, b, revolute=None) -> list[int]:
    """Indices of the joints whose turn number differs between the states ``a`` and ``b``.

    Revolute joints only.  A prismatic joint's value is a length, where a sector boundary
    at pi metres would mean nothing, so ``revolute`` is what says which are which; unset,
    nothing is checked rather than everything being guessed at.

    A pair on opposite sides of one boundary but within ``_TURN_EDGE_TOL_RAD`` of it at
    either end has not crossed it -- see the note on that tolerance.  Two or more
    boundaries apart is a crossing whatever the tolerance says.
    """
    if revolute is None:
        return []
    qa = np.asarray(a, dtype=float).reshape(-1)
    qb = np.asarray(b, dtype=float).reshape(-1)
    out: list[int] = []
    for i in range(min(len(qa), len(qb), len(revolute))):
        if not revolute[i]:
            continue
        sa, sb = _turn_sector(qa[i]), _turn_sector(qb[i])
        if sa == sb:
            continue
        if abs(sa - sb) == 1:
            edge = (2 * min(sa, sb) + 1) * np.pi
            if (abs(qa[i] - edge) <= _TURN_EDGE_TOL_RAD
                    or abs(qb[i] - edge) <= _TURN_EDGE_TOL_RAD):
                continue
        out.append(i)
    return out


def rotation_bound_rad(a, b, revolute=None) -> float:
    """An upper bound on how far the tool can turn between two states, for free.

    The tool's orientation is a product of one rotation per joint.  Composing rotations
    cannot move further on SO(3) than the sum of the angles composed -- the geodesic
    distance obeys the triangle inequality, and multiplying on either side is an isometry
    -- so the summed revolute joint deltas bound the reorientation above without the
    forward kinematics that measuring it needs.

    A prismatic joint is left out because it contributes no rotation; with no ``revolute``
    to say which are which every joint is counted, which can only make the bound looser.
    Used to skip a measurement and never to make a decision: under a cap this says the
    move is certainly within it, and over the cap it says nothing whatever.
    """
    qa = np.asarray(a, dtype=float).reshape(-1)
    qb = np.asarray(b, dtype=float).reshape(-1)
    if revolute is None:
        return float(np.sum(np.abs(qb - qa)))
    n = min(len(qa), len(qb), len(revolute))
    turning = np.asarray(revolute[:n], dtype=bool)
    return float(np.sum(np.abs(qb[:n] - qa[:n])[turning]))


def line_stations(pose_a: np.ndarray, pose_b: np.ndarray, step_mm: float,
                  step_rad: float = 0.0) -> int:
    """How many equal steps a straight tool move is divided into.

    Enough that no step carries the tool further than ``step_mm`` or turns it further than
    ``step_rad``.  Travel alone used to decide it, so a move that mostly turned the tool --
    a wrist reorientation on the spot -- got its two ends and nothing between them, and was
    checked only along the joint chord joining those.  An infinite ``step_mm`` is
    ``--check-step-mm 0``, which collapses the stations onto the ends; the turn is not
    allowed to bring them back, since that setting asks for the joint grid alone.
    """
    dist = float(np.linalg.norm(pose_b[:3, 3] - pose_a[:3, 3]))
    n = int(np.ceil(dist / max(step_mm, 1e-6)))
    if np.isfinite(step_mm) and step_rad > 0.0:
        turn = rotation_angle(pose_a[:3, :3], pose_b[:3, :3])
        n = max(n, int(np.ceil(turn / step_rad)))
    return max(1, n)


def _line_end_fault(chain: list[np.ndarray], a: np.ndarray, b: np.ndarray) -> str | None:
    """Why a tracked line is not the move from ``a`` to ``b``, or ``None`` if it is.

    ``plan_linear`` solves every station afresh, the two ends included, and callers pin
    the ends back onto ``a`` and ``b`` before checking the gaps.  Pinning without looking
    hid the case where tracking the line from ``a`` lands on another arm configuration, or
    on the same one a whole turn round, than ``b``: the last gap then held a wrist flip,
    checked as a joint chord and passed, in a move the controller drives as a line.
    """
    for label, got, want in (("starts", chain[0], a), ("ends", chain[-1], b)):
        off = np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float))
        if float(off.max()) > LINE_END_TOL_RAD:
            j = int(np.argmax(off))
            return (f"the line {label} on a different arm configuration, joint {j + 1} "
                    f"{np.degrees(off[j]):.1f} deg away")
    return None


def plan_linear(cell: Cell, pose_a: np.ndarray, pose_b: np.ndarray, seed: np.ndarray, *,
                step_mm: float = 50.0, step_rad: float = 0.0,
                allow_collision: bool = False) -> list[np.ndarray]:
    """Joint states following the straight Cartesian line from ``pose_a`` to ``pose_b``.

    Poses are world 4x4 in manifest units.  Stations are placed by :func:`line_stations`.
    A station further than ``LINE_JUMP_RAD`` from the one before it on any joint is a
    branch flip the controller cannot make mid-line, and is refused like a station with no
    solution -- the rule ``cartesian._steer`` already held its edges to.
    """
    n = line_stations(pose_a, pose_b, step_mm, step_rad)
    dist = float(np.linalg.norm(pose_b[:3, 3] - pose_a[:3, 3]))
    out: list[np.ndarray] = []
    current = np.asarray(seed, dtype=float)
    for k in range(n + 1):
        pose = interpolate_pose(pose_a, pose_b, k / n)
        # On-branch first, scattered seeds only if that finds nothing -- the pattern
        # ``cartesian._steer`` already holds its own line to.  ``solve_pose`` defaults to
        # eight extra seeds scattered across the joint ranges, which exist to expose the
        # *other* arm configurations; tracking a line is the one job that does not want
        # them, since the jump rule below refuses any station on a different branch than
        # the one before it.  Measured over 991 station solves of a real polish pass: not
        # once did a scattered seed find a station the seeded solve missed, and where it
        # found a nearer solution it was nearer by 2.7e-4 rad.  Paying for them at every
        # station cost 4x -- 87 ms against 21 ms on a 127 mm line -- and this is the call
        # under every linear check in the program.
        q = cell.solve_pose(pose, [current], require_collision_free=not allow_collision,
                            branch_seeds=0)
        if q is None:
            q = cell.solve_pose(pose, [current],
                                require_collision_free=not allow_collision)
        if q is None:
            raise PlanningError(
                f"no collision-free IK at {100.0 * k / n:.0f}% along a {dist:.0f} mm "
                f"linear move")
        if k and float(np.max(np.abs(q - current))) > LINE_JUMP_RAD:
            raise PlanningError(
                f"the arm changes configuration at {100.0 * k / n:.0f}% along a "
                f"{dist:.0f} mm linear move")
        out.append(q)
        current = q
    return out
