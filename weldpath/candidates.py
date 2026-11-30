"""Which node a search tree grows from when its nearest node could not move.

Both trees -- :mod:`weldpath.cartesian` and :mod:`weldpath.jointtree` -- grow from the
node nearest a sample, and nothing in "nearest" asks whether that node has room to move.
Beside a panel the nearest node is often one with the gun wrapped round it, and a node a
little further off stands clear; the nearest-only rule tries the first over and over.

So each tree keeps a record per node, and an extend that moved less than one full station
is followed by another from a different node, up to a few in all:

* **The record** is how far that node's extends got, as a share of how far each one set
  out to go: 1 for an extend that ran its whole reach, 0 for one that kept nothing, the
  fraction in between.  It is the share and not the edge length because an edge is also
  short when the sample simply landed close, and it counts the extends that kept nothing
  because those leave no edge to measure at all.  :func:`ratio` starts every node at one
  full extend, so a node nobody has tried yet is not marked down for it.
* **The next candidate** is drawn from the nodes nearest the sample, leaving out any
  within ``spacing`` of a node already tried at this sample -- nodes close together in
  the tree's metric tend to be boxed in the same way, so the next attempt should be from
  somewhere else -- and ranked by distance divided by record, so a node a little further
  off with a good record beats a nearer one that keeps failing.

The nearest node always goes first, which keeps the tree's pull towards unexplored space;
a candidate is only asked for after it moved less than a full station.  Nothing here draws
a random number, so a seed still replays the same sample sequence.
"""
from __future__ import annotations

import numpy as np

# How many of the nodes nearest a sample are considered as the next candidate.  Enough
# that the spacing rule leaves some, few enough that a candidate is still near the
# sample: the score divides by the record, so a distant node with a perfect record could
# otherwise outrank everything close to where the sample asked the tree to go.
POOL = 16


def ratio(tries: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Each node's record: its mean progress, with one full extend assumed in advance."""
    return (np.asarray(gain, dtype=float) + 1.0) / (np.asarray(tries, dtype=float) + 1.0)


def next_candidate(d: np.ndarray, tried: list[int], tried_d: list[np.ndarray],
                   tries: np.ndarray, gain: np.ndarray, spacing: float,
                   pool: int = POOL) -> int | None:
    """The node to try next for one sample, or ``None`` when no node qualifies.

    ``d`` is every node's distance to the sample in the tree's own metric; ``tried`` the
    nodes already tried at this sample, and ``tried_d`` each one's distance to every node,
    in the same metric and the same order.
    """
    n = len(d)
    if n == 0:
        return None
    k = min(pool, n)
    near = np.argpartition(d, k - 1)[:k] if k < n else np.arange(n)
    ok = ~np.isin(near, tried)
    for td in tried_d:
        ok &= td[near] >= spacing
    if not ok.any():
        return None
    near = near[ok]
    score = d[near] / ratio(tries[near], gain[near])
    return int(near[int(np.argmin(score))])


# The least share of samples either tree is given, however lopsided the two become: the
# tree that has escaped still has to come some of the way to meet the one that has not.
BALANCE_FLOOR = 0.1


def start_share(n_start: int, n_goal: int, balance: float) -> float:
    """The chance the start tree is the one grown this sample, from the two trees' sizes.

    Each tree's weight is the *other* tree's node count raised to ``balance``, so trees of
    one size share the samples evenly and the smaller tree's share ramps up as the gap
    opens: at ``balance`` 1, 2 to 1 gives the smaller two thirds, and from about 9 to 1 it
    is held at ``1 - BALANCE_FLOOR``.  Larger ``balance`` ramps faster.  Node counts
    include the short nodes a shortened first station adds, so a tree creeping out of a
    slot counts as larger than the ground it covers, which hands samples back sooner.
    """
    ws = float(max(n_goal, 1)) ** balance
    wg = float(max(n_start, 1)) ** balance
    return min(max(ws / (ws + wg), BALANCE_FLOOR), 1.0 - BALANCE_FLOOR)
