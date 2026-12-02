"""Waypoints of each planned route before refinement and after each named stage.

A debugging record for the refinement passes, written beside the run log when that is on.
It is off unless ``start`` has been called, and every call is a no-op while it is, so the
planner can report stages unconditionally without knowing whether anyone is listening.

Only named stages are written, never the individual attempts inside them.  Reading a stage
asks the cell for forward kinematics and clearance at every point, which the passes have
usually cached already but not always, so the work counters in the run log include it,
and the cell's clearance cache is warmed by it.

The one thing recorded about what happened *inside* a pass is its convergence, as a single
``progress`` note ahead of the stage it produced: each attempt that was kept, when, and
what the route cost after it.  Both timed passes spend their budget in full unless the
shortcut runs out of spans to try, so this is the only place that says how much of a
budget was still buying anything.

**A thread may write to a buffer instead of the file, and that is what lets refinements
run at once.**  This is one stream with no locking, and a stage is one write per waypoint
-- 20505 of them on one real route -- so two refinements writing together would interleave
two segments inside one route's stages and the file would describe a route nobody planned.
:func:`bind` points a thread at a buffer of its own; :func:`flush` replays one, on one
thread, in whatever order the caller wants the blocks to appear.  :mod:`weldpath.parallel`
does both around every attempt it runs, so the file a parallel run writes is the file a
sequential run would have written.
"""
from __future__ import annotations

import copy
import threading

import numpy as np

_fh = None
_route = 0
# Where this thread's writes go: its own buffer where :func:`bind` gave it one, the file
# otherwise.  Thread-local rather than threaded through the calls for the reason
# ``parallel.setting`` is a setting -- the writers are five and six frames below whoever
# started the work, a refinement to a leg to a pass, and a handle passed down all of them
# would say nothing at any of them.
_local = threading.local()


class _Route:
    """A route heading held in a buffer, whose number is not known until it is flushed."""

    __slots__ = ("title",)

    def __init__(self, title: str):
        self.title = title


def _write(text: str) -> None:
    """One piece of trace: to this thread's buffer where it has one, else to the file."""
    if _fh is None:
        return
    buf = getattr(_local, "buffer", None)
    if buf is None:
        _fh.write(text)
    else:
        buf.append(text)


def _write_route(title: str) -> None:
    """The one write that is not idempotent: it numbers the block as it writes it."""
    global _route
    _route += 1
    _fh.write(f"\n--- route {_route}: {title}\n")

_LEGEND = """\
One block per route handed to refinement, one table per stage.  Columns:
  idx     position in this stage's list
  src     * where the point is one of the solver's own states (solver and densify
          stages only; blank elsewhere, since the passes do not keep that mapping)
  near    N when the point reads inside the linear band (always . when the band is off)
  clr     clearance to the static objects in mm, saturating at the probe distance
  pen     clearance penalty factor at the point
  j5      S when joint 5 is inside the stop band
  joints  the joint vector exactly as the planner holds it (radians, metres if prismatic)
  tool    tool centre point x y z, manifest units
  move    the move from this point to the next: profile (LIN or PTP -- the band's
          endpoint rule, less the moves it proposes whose ends disagree about a joint's
          turn number), tool travel, largest joint delta in degrees (the --check-step-deg
          measure), and stop-to-stop time in seconds under that profile
Each stage ends with a summary: move counts by profile, total stop-to-stop time, tool
travel, the furthest the tool gets from the straight line between the route's ends, and
how many of the points read near and how many sit in the stop band.
"""


def start(fh) -> None:
    global _fh, _route
    _fh, _route = fh, 0
    fh.write(_LEGEND)


def stop() -> None:
    global _fh
    if _fh is not None:
        _fh.flush()
    _fh = None


def buffer() -> list:
    """A buffer for one thread's trace, to be handed to :func:`bind` on that thread.

    Made by the caller rather than by ``bind`` so that the caller holds it afterwards:
    binding happens on the worker and flushing on the thread that owns the ordering, and
    those are not the same thread.
    """
    return []


def bind(buf: list | None) -> None:
    """Send this thread's trace to ``buf``, or back to the file with ``None``.

    Call it on the thread whose writes are being redirected -- the binding is thread-local,
    so binding from the thread that *starts* a worker would redirect the wrong one.
    """
    _local.buffer = buf


def flush(buf: list) -> None:
    """Replay one buffer into the file.  One thread only, in the order blocks should read.

    **This is where routes are numbered**, not where they are written.  The number counts
    blocks in the file, so taking it on the worker would record which thread reached the
    line first rather than where the block ended up -- a number that moved with the thread
    scheduling, which is the one thing a diagnostic may not do.
    """
    if _fh is None or not buf:
        return
    for item in buf:
        if isinstance(item, _Route):
            _write_route(item.title)
        else:
            _fh.write(item)
    buf.clear()
    _fh.flush()


def section(title: str) -> None:
    """A heading for whatever follows, such as the segment being planned."""
    _write(f"\n{'=' * 100}\n=== {title}\n")
    if _fh is not None and getattr(_local, "buffer", None) is None:
        # Flushed as written so a run killed partway, as an hours-long one may be, leaves
        # every segment it finished on disk.  A buffered thread cannot do that -- its
        # bytes are not in the file yet -- so ``flush`` does it when they arrive.
        _fh.flush()


def route(title: str) -> None:
    """Start a new route; the stages written after this belong to it."""
    if _fh is None:
        return
    buf = getattr(_local, "buffer", None)
    if buf is None:
        _write_route(title)
    else:
        # Held unnumbered: see ``flush``, which is the only place that knows where this
        # block will sit among the blocks of the threads beside it.
        buf.append(_Route(title))


def note(text: str) -> None:
    _write(f"    {text}\n")


def stage(name: str, model, states, sources=None) -> None:
    """Write one stage of the current route.  ``model`` is the route's ``MotionModel``."""
    if _fh is None:
        return
    # A copy with its own near cache: bound_time trusts whatever that cache already holds,
    # so filling it here would change which candidates the passes reject early.
    model = copy.copy(model)
    model._near = dict(model._near)
    cell = model.cell
    scale = cell.man.scale
    states = [np.asarray(q, dtype=float) for q in states]
    marked = set(sources or ())
    tcp = np.array([cell.tcp_at(q) / scale for q in states]) if states else np.zeros((0, 3))
    w = _write
    w(f"\nstage {name}: {len(states)} points\n")
    w("  idx src near     clr    pen j5 | "
      + " ".join(f"{n[-10:]:>10s}" for n in cell.joint_names)
      + " |   tool_x   tool_y   tool_z | move  travel  max_dq     time\n")
    counts = {"LIN": 0, "PTP": 0}
    secs = travel = 0.0
    for k, q in enumerate(states):
        line = (f"  {k:3d}  {'*' if k in marked else ' '}   {'N' if model.near(q) else '.'} "
                f"{cell.clearance_mm(q):7.1f} {cell.penalty_factor(q):6.2f}  "
                f"{'S' if cell.in_stop_band(q) else '.'} | "
                + " ".join(f"{float(v):10.6f}" for v in q)
                + " | " + " ".join(f"{float(v):8.2f}" for v in tcp[k]) + " |")
        if k + 1 < len(states):
            r = states[k + 1]
            kind = model.motion(q, r)
            dist = float(np.linalg.norm(tcp[k + 1] - tcp[k]))
            t = model.move_time(q, r)
            counts[kind] = counts.get(kind, 0) + 1
            secs, travel = secs + t, travel + dist
            line += (f" {kind:>4s} {dist:7.1f} {np.rad2deg(np.max(np.abs(r - q))):7.2f} "
                     f"{t:8.3f}")
        w(line + "\n")
    if len(states) >= 2:
        a, b = tcp[0], tcp[-1]
        ab = b - a
        t = np.clip(((tcp - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        off = float(np.max(np.linalg.norm(tcp - (a + t[:, None] * ab), axis=1)))
        w(f"  summary: {counts['LIN']} LIN / {counts['PTP']} PTP moves, stop-to-stop "
          f"{secs:.3f} s, tool travel {travel:.1f}, max off-line {off:.1f}, "
          f"{sum(model.near(q) for q in states)} near, "
          f"{sum(cell.in_stop_band(q) for q in states)} in stop band\n")
