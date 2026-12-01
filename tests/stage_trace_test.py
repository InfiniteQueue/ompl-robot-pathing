"""The stage trace a parallel run writes must be the one a sequential run would write.

Run it with::

    ./.venv/Scripts/python.exe tests/stage_trace_test.py

from anywhere; it needs no cell, no study and well under a second.

**What it guards.**  ``weldpath-stages.txt`` is one stream with no locking, and a stage is
one write per waypoint -- 20505 of them on one real route -- so attempts writing to it
together do not merely reorder blocks, they split them, leaving one route's table with
another route's rows inside it.  That is why the refinement used to drop to one thread
whenever the trace was on, which ``--write-log`` turns on by default.  ``parallel.run``
now binds a buffer per attempt and replays the buffers in submission order, and this holds
it to the only standard that matters: the bytes must be the same whatever ``--workers``
says.

Byte equality rather than a structural check on purpose.  Any weaker comparison would
pass on a file whose blocks were whole but misordered, or whose routes were numbered by
which thread arrived first -- and a diagnostic whose numbering moves with the scheduling
is worse than no numbering at all.

Only the cell and the motion model are stood in for.  Everything under test --
``stagetrace`` whole, ``parallel.run`` whole -- is the real thing.
"""
import copy
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weldpath import parallel, stagetrace

JOBS = 6
WORKERS = 4
POINTS = 60
QUIET = lambda *_a, **_k: None


def check(ok: bool, what: str) -> None:
    """``assert`` that survives ``-O``, which would otherwise make this vacuous."""
    if not ok:
        raise AssertionError(what)


class _Cell:
    """What ``stagetrace.stage`` reads a cell for, answered from the joint vector alone.

    Deterministic and distinct per point, so a row from the wrong route is a row that does
    not match -- a stub returning one constant would let interleaving through unseen.
    """
    man = type("M", (), {"scale": 1.0})()
    joint_names = ["stub_j1", "stub_j2"]

    def tcp_at(self, q):
        return np.array([q[0] * 100.0, q[1] * 100.0, 10.0])

    def clearance_mm(self, q):
        return float(abs(q[0]) * 10.0)

    def penalty_factor(self, q):
        return 1.0 + float(abs(q[1]))

    def in_stop_band(self, q):
        return bool(q[1] > 0.9)


class _Model:
    """What ``stagetrace.stage`` reads a MotionModel for, including the cache it copies."""

    def __init__(self, cell):
        self.cell = cell
        self._near = {}

    def near(self, q):
        return bool(q[0] > 0.5)

    def motion(self, a, b):
        return "LIN" if b[0] > a[0] else "PTP"

    def move_time(self, a, b):
        return float(np.max(np.abs(np.asarray(b) - np.asarray(a))))


def states(job: int, n: int) -> list:
    """A route unlike any other job's, so a stray row names the job it came from."""
    return [np.array([job + k / n, (k % 7) / 7.0]) for k in range(n)]


def one_job(job: int):
    """What an attempt writes: a route, a note and three stages, as a refinement does."""
    model = _Model(_Cell())

    def go(log):
        stagetrace.route(f"attempt {job}")
        stagetrace.note(f"linear band: stub, attempt {job}")
        stagetrace.stage("input", model, states(job, POINTS))
        stagetrace.stage("shortcut", model, states(job, POINTS)[::2])
        stagetrace.stage("polish", model, states(job, POINTS)[:3])
        log(f"attempt {job} finished")
        return job

    return go


def trace_with(workers: int) -> str:
    """One whole traced run at ``workers``, returned as the text it wrote."""
    fh = io.StringIO()
    stagetrace.start(fh)
    try:
        stagetrace.section("a stub segment")
        got = parallel.run([one_job(i) for i in range(JOBS)], workers, log=QUIET)
        check(got == list(range(JOBS)),
              f"parallel.run returned {got}, so the attempts did not all run")
    finally:
        stagetrace.stop()
    return fh.getvalue()


def main() -> int:
    one = trace_with(1)
    many = trace_with(WORKERS)

    # -- 0. the fixture wrote something worth comparing ------------------------------
    # A stub that quietly produced nothing would make every check below pass.
    rows = sum(1 for line in one.splitlines() if line.startswith("  ") and "|" in line)
    # Counted off the line starts, not with `in`: the legend the file opens with talks
    # about stages too, and counting that as one would be a fixture quietly off by one.
    stages = sum(1 for line in one.splitlines() if line.startswith("stage "))
    check(stages == 3 * JOBS, f"{stages} stage blocks, wanted {3 * JOBS}")
    check(rows > 400, f"only {rows} waypoint rows written; the fixture is too thin "
                      f"to interleave and would pass whatever parallel.run did")
    print(f"sequential: {len(one):,} bytes, {stages} stages, {rows} waypoint rows")

    # -- 1. the same bytes, however many workers ------------------------------------
    if one != many:
        for n, (a, b) in enumerate(zip(one.splitlines(), many.splitlines()), 1):
            if a != b:
                raise AssertionError(
                    f"the traces diverge at line {n}:\n"
                    f"  workers=1 {a!r}\n  workers={WORKERS} {b!r}")
        raise AssertionError(f"one trace is longer: {len(one)} against {len(many)} bytes")
    print(f"workers={WORKERS}: byte for byte the same file")

    # -- 2. and the routes are numbered by position, not by arrival -----------------
    # Checked apart from the comparison above: were the numbering wrong in BOTH runs it
    # would still match itself, and this is the half a reader relies on.
    heads = [line for line in one.splitlines() if line.startswith("--- route ")]
    want = [f"--- route {i + 1}: attempt {i}" for i in range(JOBS)]
    check(heads == want, f"route headings read {heads}, wanted {want}")
    print(f"routes numbered 1..{JOBS} in submission order, each naming its own attempt")

    # -- 3. nothing is left bound on the thread that did the flushing ---------------
    # A binding that outlived its attempt would silently swallow everything written
    # afterwards, and the trace would simply stop partway with no error anywhere.
    check(getattr(stagetrace._local, "buffer", None) is None,
          "a stage-trace buffer is still bound after the run")
    after = io.StringIO()
    stagetrace.start(after)
    stagetrace.note("written after a parallel run")
    stagetrace.stop()
    check("written after a parallel run" in after.getvalue(),
          "a write after a parallel run did not reach the file")
    print("no buffer outlives its attempt; later writes still reach the file")

    print("\nok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
