"""Two gun openings on one detour leg must be two searches, not one search twice.

Run it with::

    ./.venv/Scripts/python.exe tests/detour_seed_test.py

from anywhere; it needs no cell, no study and under a second.

**What it guards.**  ``_plan_detour`` retries a leg at every gun opening it has, and each
retry is its own ``_plan_direct`` or ``_tree_leg`` call.  A seed counter is born with
that call -- ``_Sampler.joint_runs`` is reset per sampler, and ``_cartesian_solutions``
blocks its seeds by an opening's position in the list it is handed, which is a
one-element list here -- so the mechanism that varies seeds sits one frame below the loop
that needs them varied.  Left alone, every opening re-ran the search the opening before
it ran: measured on Path 1's ``73052-11-R_2t -> 73052-06-R_2t``, eight openings whose
first extend all pointed at ``default_rng(0)``'s first drawn configuration to a cosine of
1.000000.  Before the fix every row this prints read seed 0.

**And that the block names the opening, not the turn it was tried in.**  ``_lead_with``
reorders the openings per leg so a leg prefers one its neighbours already hold, so a
position in that order depends on what every earlier leg committed to.  Keying the seed
on it would make a search reproducible only by reproducing every leg before it, which is
the fault ``_SEED_BLOCK`` exists to remove rather than to move.

Both solvers are stubbed: nothing is planned, and what is recorded is the seed each one
was handed.  That is the whole of what changed, and it is why this needs no cell -- which
is also why it is worth having tracked rather than left in a scratchpad.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weldpath import planning
from weldpath.cartesian import CartesianBudget
from weldpath.jointtree import JointBudget
from weldpath.planning import (Deadline, GunOpenings, OmplBudget, PlanningError,
                               _LegSettings, _SEED_BLOCK)

# Two in the main rotation and two beyond it, which is the shape a real segment has.
OPENINGS = [85.0, 80.0, 40.0, 120.0]
QUIET = lambda *_a, **_k: None


def check(ok: bool, what: str) -> None:
    """``assert`` that survives ``-O``, which would otherwise make this vacuous."""
    if not ok:
        raise AssertionError(what)


class _Cell:
    """What ``_plan_detour`` asks of a cell once both solvers are stubbed."""

    class _Hold:
        def __enter__(self): return self
        def __exit__(self, *_exc): return False

    def in_stop_band(self, _q):
        return False                    # no pose frozen, so no leg is locked to another

    def gun_opening(self, _opening):
        return self._Hold()


def plan(seen: list, order: list):
    """Drive the real ``_plan_detour`` with both solvers stubbed out.

    The stubs fail at every opening but the last, so each leg walks the whole rotation
    and every opening is recorded.  Patched module-wide because that is how
    ``_plan_detour`` reaches them, and put back in ``finally`` so importing this cannot
    leave the module altered for anything else in the process.
    """
    cfg = _LegSettings(
        ompl=OmplBudget(), segment_length=50.0, check_step=np.deg2rad(3.0),
        continuous_check=False, direct_clearance=0.0, zone=None,
        cartesian=CartesianBudget(), joint=JointBudget(), relocate=None, gun=None,
        stand_off=None, finish_attempts=1, deadline=Deadline())
    check(cfg.cartesian.enabled, "the Cartesian tree is off, so leg 0 would not run")
    check(cfg.joint is not None, "no joint budget, so leg 1 would go to OMPL")

    def fake_tree_leg(_cell, _qa, _qb, *, opening, cfg, seed_block=0, **_kw):
        seen.append((0, "cartesian", opening,
                     cfg.cartesian.seed + seed_block * _SEED_BLOCK))
        order.append((0, opening))
        if len(order) < len(OPENINGS):
            raise PlanningError("stub: not this opening")
        return ["leg-0"]

    def fake_plan_direct(_cell, _qa, _qb, **kw):
        opening = kw["openings"].main[0]
        mine = sum(1 for i, _o in order if i == 1)
        seen.append((1, "joint", opening, kw["joint"].seed))
        order.append((1, opening))
        if mine + 1 < len(OPENINGS):
            raise PlanningError("stub: not this opening")
        return ["leg-1"], opening

    def fake_join(_cell, solved, chose, _raws, **_kw):
        return list(zip(solved, chose))

    was = (planning._tree_leg, planning._plan_direct, planning._join_detour)
    planning._tree_leg = fake_tree_leg
    planning._plan_direct = fake_plan_direct
    planning._join_detour = fake_join
    try:
        # One via pose, marked as the start locator's own, so leg 0 is an extraction the
        # Cartesian tree owns and leg 1 a traverse the joint solver owns -- one of each.
        pose = type("P", (), {"q": np.zeros(6), "end": "start"})()
        planning._plan_detour(
            _Cell(), np.zeros(6), np.ones(6), poses=[pose],
            openings=GunOpenings(main=OPENINGS[:2], extra=OPENINGS[2:]),
            cfg=cfg, shortcut_seconds=0.0, polish_seconds=0.0, log=QUIET)
    finally:
        planning._tree_leg, planning._plan_direct, planning._join_detour = was


def main() -> int:
    seen: list[tuple[int, str, float, int]] = []
    plan(seen, [])

    print(f'{"leg":>3} {"solver":<10} {"opening":>8} {"seed":>7}   block')
    for i, kind, opening, seed in seen:
        print(f"{i:>3} {kind:<10} {opening:>6g}mm {seed:>7} {seed // _SEED_BLOCK:>7}")

    check(len(seen) == 2 * len(OPENINGS),
          f"{len(seen)} attempts recorded, wanted {2 * len(OPENINGS)} -- "
          f"a leg stopped walking the rotation, so this proves nothing")

    # -- 1. no two openings of one leg share a seed ---------------------------------
    for i in (0, 1):
        mine = [(o, s) for j, _k, o, s in seen if j == i]
        check(len({s for _o, s in mine}) == len(mine),
              f"leg {i} reused a seed across openings: {mine}")
    print(f"\nleg 0 walked {sum(1 for j, *_r in seen if j == 0)} openings, "
          f"leg 1 walked {sum(1 for j, *_r in seen if j == 1)}, "
          f"no seed repeated within either")

    # -- 2. the block names the opening, not the order it was tried in --------------
    # Leg 0 commits to the last opening it tries, so leg 1 is offered that one FIRST.
    want = {o: k for k, o in enumerate(OPENINGS)}
    for i, _kind, opening, seed in seen:
        check(seed // _SEED_BLOCK == want[opening],
              f"leg {i} at {opening:g} mm drew block {seed // _SEED_BLOCK}, "
              f"wanted {want[opening]}")
    tried = [o for j, _k, o, _s in seen if j == 1]
    check(tried != OPENINGS,
          "leg 1 was offered the openings in their listed order, so this run never "
          "exercised the reordering it is here to check")
    print(f"leg 1 tried the openings in the order {[f'{o:g}' for o in tried]} "
          f"and drew blocks {[want[o] for o in tried]} -- "
          f"the block names the opening, not the turn")

    # -- 3. and the two legs agree on which block an opening is ---------------------
    blocks: dict[float, set] = {}
    for _i, _k, opening, seed in seen:
        blocks.setdefault(opening, set()).add(seed // _SEED_BLOCK)
    check(all(len(v) == 1 for v in blocks.values()),
          f"the two legs disagree about which block an opening is: {blocks}")
    print("both legs put the same opening in the same block")

    print("\nok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
