"""Serialisation of planned motion to the output waypoint file.

The schema is fixed by the consumer (``TesseractWaypoints.vb``), and two details of it are
easy to get wrong:

* ``joints`` is a name -> value map in the *planner's* angular units -- radians for
  revolute joints, millimetres for prismatic -- even though ``units`` reads ``"mm/deg"``.
  The values are the robot's *register* values rather than the planner's, which differ for
  joint 3, whose linkage holds it against the floor.  See
  :func:`weldpath.profile.commanded`.
* ``tcp_world_mm`` is the full 4x4 row-major world pose with the translation in
  millimetres in the fourth column, in the same frame as the manifest's
  ``locators[].pose_world``, so the consumer can place it back in the cell untransformed.

``is_weld`` marks the waypoints standing on a weld's imported pose.  There is exactly one
per weld in the study: the ``weld`` phase holds the robot still while the gun steps from
its arrive opening to its leave opening, and that phase's single waypoint is the only one
placed on the locator itself.  The waypoints either side of it are the stand-off the
transit was planned to, a ``--weld-shift`` clear of the panel.

``gun_opening_mm`` and ``contact_allowed`` belong to the phase: a phase is a run of
waypoints sharing one motion type and one gun state.  ``motion`` and ``gun_opening_mm``
are *also* written on every waypoint, repeating the phase's own values, so a consumer
walking a flat list of waypoints can see how each one is reached and where the gun has to
be without having to carry the enclosing phase along with it.  The phase members remain
the authority, and the two can never disagree because the waypoint copies are taken from
the phase.

``locator_id`` is the manifest's ``id`` for the locator a waypoint stands on, and null
on every other waypoint, or where the locator was given none.  It is how a flexible via
the refinement moved is matched back to the via it came from.  See :func:`_standing_on`
for which waypoints stand on a locator.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .cell import STOP_BAND_JOINT, Cell
from .manifest import Locator, Manifest
from .profile import JointDynamics, commanded
from .toolpath import LIN, Segment

OUTPUT_NAME = "waypoints.json"
UNREFINED_NAME = "waypoints-unrefined.json"

# Cartesian speed cap on LIN moves. The joint limits in weldpath.profile govern every move;
# this is an additional commanded ceiling on tool speed, not a second dynamics model.
DEFAULT_LINEAR_SPEED_MM_S = 250.0


class Timing:
    """Schedules waypoints under the robot's real per-joint velocity and acceleration.

    Every waypoint is a full stop, so each move is its own bang-bang profile and the times
    simply accumulate -- unlike the old model, which spread one profile across a whole phase
    and therefore made a move's duration exactly linear in its distance. That linearity is
    why splitting a move used to cost nothing; it now costs a real ramp, which is what makes
    surplus waypoints expensive.

    A ``LIN`` move is additionally capped by the commanded tool speed. No Cartesian
    acceleration is modelled, because the manifest supplies none -- the cap is a floor on
    the move's duration, and the joint profile still governs whenever it is slower.
    """

    def __init__(self, dynamics: JointDynamics,
                 linear_speed_mm_s: float = DEFAULT_LINEAR_SPEED_MM_S):
        self.dynamics = dynamics
        self.linear_speed = max(linear_speed_mm_s, 1e-6)

    def phase_times(self, motion: str, states: list[np.ndarray],
                    positions: list[np.ndarray]) -> list[float]:
        if len(states) < 2:
            return [0.0] * len(states)
        times = [0.0]
        for i in range(len(states) - 1):
            dt = self.dynamics.move_time(states[i], states[i + 1])
            if motion == LIN:
                travel = float(np.linalg.norm(positions[i + 1] - positions[i]))
                dt = max(dt, travel / self.linear_speed)
            times.append(times[-1] + dt)
        return times


def _joint_scales(cell: Cell, man: Manifest) -> np.ndarray:
    """Factor turning each joint's planner value into the unit the output is written in.

    Revolute joints are written in radians, as planned, which the consumer expects despite
    ``units`` reading ``"mm/deg"``.  Prismatic ones are planned in metres and written in the
    manifest's own length unit, so those do get converted.
    """
    prismatic = {j.name: j.is_prismatic for d in man.devices for j in d.joints}
    return np.array([1.0 / man.scale if prismatic.get(name) else 1.0
                     for name in cell.joint_names], dtype=float)


def _pose_rows(cell: Cell, q: np.ndarray) -> list[list[float]]:
    """World TCP pose as 4x4 row-major, translation in manifest units (mm)."""
    return [[round(float(v), 6) for v in row] for row in cell.pose_mm(q)]


def _standing_on(source: Locator | None, target: Locator | None, weld_phase: bool, *,
                 first: bool, last: bool):
    """The ``id`` of the locator a waypoint stands on, or None.

    A segment's first waypoint stands on its ``from`` locator and its last on its ``to``,
    the two segments either side of a via meeting on the same state -- and for a flexible
    via that is wherever the refinement left it, so this is what matches a moved via back
    to the one the study gave.  A weld is stood on by its ``weld`` phase alone, the same
    waypoint ``is_weld`` marks: the transit arriving at a weld ends on the stand-off, a
    ``--weld-shift-mm`` short of it, which is not the weld.  With no shift there is no
    stand-off, and the transit ends on the weld itself.
    """
    def on(loc: Locator | None):
        if loc is None:
            return False
        if not loc.is_weld:
            return not weld_phase
        return weld_phase or loc.pose_world_import is None

    if first and on(source):
        return source.id
    if last and on(target):
        return target.id
    return None


def build_document(cell: Cell, man: Manifest, segments: list[Segment],
                   timing: Timing, unrefined: bool = False) -> dict:
    """Serialise the planned motion.

    ``unrefined`` writes each segment's raw phases instead -- the sampling planner's own
    output, before shortcutting and waypoint reduction -- in the same schema, so the two
    files can be diffed or replayed against each other.
    """
    out_segments = []
    scales = _joint_scales(cell, man)
    by_name = {loc.name: loc for loc in man.locators}

    for seg in segments:
        phases = []
        source, target = by_name.get(seg.source), by_name.get(seg.target)
        written = seg.raw_phases if unrefined else seg.phases
        for p, ph in enumerate(written):
            # The ``weld`` phase is the one waypoint in a segment that stands on a locator's
            # imported pose; every other copy of that locator is the stand-off the transit
            # was planned to.  Marking the phase rather than a position in the list is what
            # keeps the count honest: one phase per weld, so one mark per weld.
            weld_phase = ph.kind == "weld"
            poses = [_pose_rows(cell, q) for q in ph.states]
            positions = [np.array([r[0][3], r[1][3], r[2][3]]) for r in poses]
            times = timing.phase_times(ph.motion, ph.states, positions)
            opening = round(float(ph.gun_opening_mm), 6)
            waypoints = [
                {
                    "joints": {name: round(float(value), 9)
                               for name, value
                               in zip(cell.joint_names, commanded(q) * scales)},
                    "tcp_world_mm": rows,
                    "time": round(t, 6),
                    # Repeated from the phase.  On the first waypoint of a phase this
                    # describes the move that leaves it, there being no move into it.
                    "motion": ph.motion,
                    "gun_opening_mm": opening,
                    "is_weld": weld_phase,
                }
                for q, rows, t in zip(ph.states, poses, times)
            ]
            for w, waypoint in enumerate(waypoints):
                waypoint["locator_id"] = _standing_on(
                    source, target, weld_phase, first=p == 0 and w == 0,
                    last=p == len(written) - 1 and w == len(waypoints) - 1)
            phases.append({
                "motion": ph.motion,
                "contact_allowed": bool(ph.contact_allowed),
                "gun_opening_mm": opening,
                "waypoints": waypoints,
            })
        entry = {"from": seg.source, "to": seg.target, "phases": phases}
        if seg.error:
            entry["error"] = seg.error
        out_segments.append(entry)

    return {
        "units": "mm/deg",
        "joint_names": list(cell.joint_names),
        "segments": out_segments,
    }


def check_endpoints(document: dict, man: Manifest, tol_mm: float = 1.0,
                    flexible: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Verify each planned segment runs between the two locators it names.

    The consumer relies on the end of a segment being its ``to`` locator, and the path is
    required to begin at the first locator rather than at the robot's start pose, so both
    ends are worth asserting rather than assuming.

    A shifted weld has two poses, and each end is checked against the one it is meant to
    stand on.  ``shift_weld_locators`` backs a weld off along its own approach axis, so a
    transit arrives at ``pose_world``, the stand-off -- ``--weld-shift-mm`` from the imported
    pose, or the shorter distance ``ToolpathPlanner._search_stand_off`` settled on.  The ``weld`` phase is then put back on ``export_pose`` by
    ``_restore_weld_poses``, and that phase is the first waypoint of every segment leaving a
    weld (and the last of a tour ending on one).  Reading one pose for both reports the
    shift itself on every weld end of every solve: the imported pose flagged the arrivals,
    and the planned pose, which replaced it, flagged the departures instead.

    The waypoint's own ``is_weld`` mark says which it is.  A weld phase whose imported pose
    could not be reached keeps the stand-off, and is reported here: the program then names
    the weld somewhere other than where the study put it.

    ``flexible`` names the vias the refinement was free to move, which are not checked:
    ending somewhere other than the pose the study gave is what being flexible permits,
    and the run log says how far each one went.  The two segments either side of one are
    cut from one refined route at the same state, so they still meet.
    """
    planned = {loc.name: np.array(loc.pose_world, dtype=float) for loc in man.locators}
    imported = {loc.name: np.array(loc.export_pose, dtype=float) for loc in man.locators}
    problems = []

    def position(waypoint) -> np.ndarray:
        rows = waypoint["tcp_world_mm"]
        return np.array([rows[0][3], rows[1][3], rows[2][3]])

    for seg in document["segments"]:
        if seg.get("error") or not seg["phases"]:
            continue
        ends = (("starts", seg["from"], position(seg["phases"][0]["waypoints"][0])),
                ("ends", seg["to"], position(seg["phases"][-1]["waypoints"][-1])))
        weld = (seg["phases"][0]["waypoints"][0].get("is_weld", False),
                seg["phases"][-1]["waypoints"][-1].get("is_weld", False))
        for (verb, locator, got), at_weld in zip(ends, weld):
            if locator in flexible:
                continue
            target = (imported if at_weld else planned)[locator]
            error = float(np.linalg.norm(got - target[:3, 3]))
            if error > tol_mm:
                problems.append(f"{seg['from']} -> {seg['to']} {verb} {error:.2f} mm "
                                f"from locator '{locator}'")
    return problems


def check_stop_band(document: dict, cell: Cell) -> list[str]:
    """Every written waypoint that stops with joint 5 inside the stop band.

    The planner repairs the transits' own waypoints, so what this normally finds is a
    locator with no solution outside the band -- a weld pose, which nothing moves.  Read
    off the document rather than the phases so that it checks what was actually written.
    """
    if cell.stop_band_rad <= 0.0 or len(cell.joint_names) <= STOP_BAND_JOINT:
        return []
    name = cell.joint_names[STOP_BAND_JOINT]
    band = float(np.rad2deg(cell.stop_band_rad))
    problems = []
    for seg in document["segments"]:
        if seg.get("error"):
            continue
        found, previous = [], None
        for p, phase in enumerate(seg["phases"]):
            for w, waypoint in enumerate(phase["waypoints"]):
                value = float(waypoint["joints"][name])
                # Consecutive phases share their boundary waypoint; count it once.
                if previous is not None and waypoint["joints"] == previous:
                    continue
                previous = waypoint["joints"]
                if abs(value) < cell.stop_band_rad:
                    weld = " (weld)" if waypoint.get("is_weld") else ""
                    found.append(f"phase {p} waypoint {w}{weld} at "
                                 f"{np.rad2deg(value):.1f} deg")
        if found:
            problems.append(f"{seg['from']} -> {seg['to']}: {len(found)} waypoint(s) stop "
                            f"with joint 5 inside +/-{band:g} deg: " + "; ".join(found))
    return problems


def write(directory: str, document: dict, name: str = OUTPUT_NAME) -> str:
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(document, fh, indent=1)
    return path


def summarise(document: dict, segments: list[Segment]) -> str:
    lines = []
    total = 0
    ok = 0
    for seg, planned in zip(document["segments"], segments):
        count = sum(len(p["waypoints"]) for p in seg["phases"])
        total += count
        if seg.get("error"):
            lines.append(f"  {seg['from']} -> {seg['to']}: FAILED ({seg['error']})")
            continue
        ok += 1
        detail = ", ".join(
            f"{phase.kind}/{written['motion']}:{len(written['waypoints'])}"
            for phase, written in zip(planned.phases, seg["phases"]))
        lines.append(f"  {seg['from']} -> {seg['to']}: {count} waypoints [{detail}]")
    head = (f"{ok}/{len(document['segments'])} segments planned, "
            f"{total} waypoints total")
    return "\n".join([head] + lines)
