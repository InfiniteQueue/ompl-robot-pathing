"""Generate a FANUC weld path from a study directory.

    python main.py <directory>

Reads ``<directory>/manifest.json`` (with meshes under ``<directory>/meshes``) and writes
``<directory>/waypoints.json``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback


def _line_buffer_output() -> None:
    """Make stdout and stderr line buffered, whatever they are attached to.

    Python chooses its buffering from what the stream is: a console is line buffered, a
    pipe is block buffered at 8 KB.  Under a caller that reads our output as it arrives -
    the Process Simulate plugin, which redirects both streams and shows them in its log -
    the second of those means the run appears to print nothing for hours and then
    everything at once, because the buffer is only flushed when it fills or when we exit.

    Line buffering here rather than ``flush=True`` at each print: it is one decision in
    one place, it cannot be forgotten by a print added later, and it applies to anything
    else that writes to these streams.
    """
    for stream in (sys.stdout, sys.stderr):
        # None under a windowed build with no console; already replaced by something
        # without reconfigure() under a test harness.
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(line_buffering=True)
        except (ValueError, OSError):
            # A stream that will not take it still works; it is just buffered as before.
            pass


_line_buffer_output()


# Written into the study directory beside waypoints.json unless --write-log false.
LOG_NAME = "weldpath-log.txt"
# Written beside it: every route's waypoints at each refinement stage, for debugging them.
STAGES_NAME = "weldpath-stages.txt"


class _Tee:
    """A text stream that writes to the console stream it stands in for and to the run log.

    Replacing ``sys.stdout`` and ``sys.stderr`` catches everything Python prints, the run
    log, warnings and errors alike, without every call site having to know about the file.
    Output that native code writes straight to the process's file descriptors bypasses these
    objects and reaches the console only.
    """

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text: str) -> int:
        if self.stream is not None:
            self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self) -> None:
        if self.stream is not None:
            self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


TRUE_WORDS = ("true", "yes", "on", "1")
FALSE_WORDS = ("false", "no", "off", "0")


def boolean(text: str) -> bool:
    """Parse a spelled-out boolean argument value.

    Written out rather than left as a bare flag where the setting selects between two
    models that both exist: "--stepped-penalty false" says which curve is in force, where
    the absence of a flag only says which one is not.
    """
    word = str(text).strip().lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise argparse.ArgumentTypeError(
        f"expected one of {', '.join(TRUE_WORDS + FALSE_WORDS)}, got {text!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weldpath",
        description="Plan a FANUC weld path from a Tesseract study directory.")
    #DIRECTORY PATH
    p.add_argument("directory",
                   help="study directory containing manifest.json and meshes/")

    #region ###COLLISIONS###
    #COLLISION JOINT STEP RESOLUTION
    p.add_argument("--check-step-deg", type=float, default=3.0,
                   help="joint-space resolution used when checking a move for collision; "
                        "smaller is safer and slower (default: %(default)g)")
    #COLLISION STEP RESOLUTION AT THE TOOL
    p.add_argument("--check-step-mm", type=float, default=7.0, metavar="MM",
                   help="tool-space companion to --check-step-deg, applied as well as it "
                        "rather than instead of it. A joint step means different distances "
                        "at different poses -- a few degrees is millimetres at the wrist "
                        "and a hand's breadth at the base -- so an interval that carries "
                        "the gun further than this is split and rechecked. Never checks "
                        "less than --check-step-deg alone would, and costs nothing where "
                        "the two agree. Governs linear moves as well: the stations "
                        "a straight move is checked at are spaced by this too, so one "
                        "number decides how far the tool may travel between samples "
                        "whichever profile is in force. 0 turns this off, which drops "
                        "both back to --check-step-deg alone (default: %(default)g)")
    #COLLISION CHECK RESOLUTION
    p.add_argument("--ompl-continuous-check", type=boolean, nargs="?", const=True,
                   default=False, metavar="BOOL",
                   help="sweep each OMPL sub-step instead of sampling it "
                        "(LVS_CONTINUOUS rather than DISCRETE). The sampled check "
                        "is spaced by --segment-length-rad, a joint-space figure, "
                        "so how far it carries the tool depends on which joint "
                        "moved -- measured at the start pose, 0.025 rad carries it "
                        "39-52 mm on the arm joints against 18-26 mm at the "
                        "wrist -- "
                        "and a move that steps over a fixture on an arm joint is "
                        "then refused by this program's own finer check. A sweep "
                        "leaves no gap to step over, at a higher cost per test. Off "
                        "by default, and measured: swept at 0.05 rad it solved 11 of "
                        "20 transits where the sampled check solved 20 of 20, so it "
                        "does buy fewer solutions found for fewer refused, and on "
                        "these cells that trade is a bad one (default: %(default)s)")
    p.add_argument("--segment-length-rad", type=float, default=0.025, metavar="RAD",
                   help="collision checking resolution inside the sampling planner, as "
                        "OMPL's longest_valid_segment_length. Coarser is quicker per "
                        "solve and likelier to return a route this program's own check "
                        "then refuses for having stepped over something. Measured over 80 "
                        "solves on 10 real transits, 0.025 against the 0.01 this used to "
                        "be: a median 42%% off the solve, route quality unchanged, and one "
                        "transit solved that 0.01 could not crack in 30 s. What rises with "
                        "it is the tool gap one sub-step can hide -- about 21 mm at 0.01, "
                        "52 mm at 0.025, 104 mm at 0.05 -- so the safe value is "
                        "bounded by "
                        "the thinnest obstacle the gun must clear and is a property of the "
                        "cell, not of any time budget (default: %(default)g)")
#endregion
    #region ###PATHFINDING###
    #WHEN TO GIVE UP ON ONE SEGMENT
    p.add_argument("--segment-minutes", type=float, default=60.0, metavar="MINUTES",
                   help="how long the planner may spend searching for one segment's route "
                        "before giving up on it and moving to the next. Every other "
                        "budget here bounds a part of that search -- runs, seconds per "
                        "run, gun openings, detour legs -- and they multiply, so a "
                        "segment that simply has no route can cost hours before the last "
                        "of them is exhausted. Past this nothing further is started; "
                        "whatever routes are already in hand are still ranked, refined "
                        "and shipped, and a segment with none is reported as a failure "
                        "like any other and the run carries on. 0 removes the limit "
                        "(default: %(default)g)")
    #HOW MUCH AIR THE STRAIGHT MOVE HAS TO KEEP TO BE TAKEN WITHOUT SEARCHING
    p.add_argument("--direct-clearance-mm", type=float, default=4.0, metavar="MM",
                   help="how close the straight joint move between two waypoints may come "
                        "to the parts and still be taken in preference to searching for a "
                        "route. The planner tries that move first at every gun opening "
                        "because it is normally the best answer there is, and until now "
                        "the only question asked of it was whether it collided -- so a "
                        "transit that slides along a panel at the collision margin ships "
                        "as the straight move, and the searches that would have gone "
                        "round are never run. Measured over the same walk that proves the "
                        "move clear, tool-space subdivision included, and capped by how "
                        "far the clearance query can see. Below "
                        "--obstacle-clearance-mm it can never fire, since a move closer "
                        "than that is already a collision. 0 leaves the collision check "
                        "as the whole of the test (default: %(default)g)")
    #HOW MANY CANDIDATE ROUTES MAY BE OFFERED TO THE FINISHING PASSES
    p.add_argument("--finish-attempts", type=int, default=4, metavar="N",
                   help="candidate routes a transit may offer to the finishing passes "
                        "before it is given up on. Ranking picks which route to keep; "
                        "this is what happens when the route that was picked cannot be "
                        "reduced to one the robot may fly. Two passes refuse a route "
                        "outright -- the stop-band clearing, where a waypoint holds joint "
                        "5 inside the band and can be neither removed nor nudged out of "
                        "it, and the final verification, where the finished path will not "
                        "fly -- and both are properties of a route's shape rather than of "
                        "the transit, so the next-cheapest candidate is worth offering. "
                        "It used to be that the cheapest was the only route ever "
                        "densified, and a refusal there discarded the whole transit with "
                        "every other candidate unexamined. Bounded because where the only "
                        "way between the two ends takes joint 5 through zero every "
                        "candidate is refused the same way. With the shortcut and polish "
                        "deferred until every segment is searched, an attempt is a "
                        "densify, a reduction and a verification, and the segment clock "
                        "is asked before each retry. 1 is the old "
                        "behaviour (default: %(default)g)")
    #PHASE ONE: CHOOSE BETWEEN ROUTES
    p.add_argument("--phase-one-runs", type=int, default=20, metavar="N",
                   help="sampling-planner runs made per transit in phase one. Every one "
                        "is spent whether or not earlier runs succeeded, and the "
                        "lowest-penalty solution of the set is the one that ships. The "
                        "planner returns whichever route it stumbles on first, and no "
                        "later pass can move a route to the other side of an obstacle, so "
                        "this is the only stage that can choose between them "
                        "(default: %(default)g)")
    #PHASE ONE RUN TIME
    p.add_argument("--phase-one-solve-seconds", type=float, default=30.0,
                   metavar="SECONDS",
                   help="how long one phase-one run may search before giving up. Every "
                        "run costs this long in the worst case, so it multiplies with "
                        "--phase-one-runs. Bounds OMPL, and the joint tree only under "
                        "--phase-one-samples 0 (default: %(default)g)")
    #PHASE ONE RUN LENGTH IN SAMPLES, FOR THE JOINT TREE
    p.add_argument("--phase-one-samples", type=int, default=180, metavar="N",
                   help="how many samples one phase-one run of the joint tree draws before "
                        "giving up, in place of --phase-one-solve-seconds, so a run given "
                        "up has made the same attempt on any machine and under any load; "
                        "only --segment-minutes bounds its time. The default is the "
                        "median rate measured on 2026-11-30 (5.9 samples a second) times "
                        "the 30 s it replaces, so a median run costs about what it did, "
                        "but one segment's samples can cost several times another's. "
                        "0 times runs by --phase-one-solve-seconds instead "
                        "(default: %(default)s)")
    #PHASE TWO: FIND ANY ROUTE AT ALL, WHERE A GAP STILL HAS TO BE JOINED
    p.add_argument("--phase-two-max-runs", type=int, default=10, metavar="N",
                   help="most sampling-planner runs allowed in phase two, which stops at "
                        "the first solution rather than sampling for a better one. Phase "
                        "two is no longer a stage of a transit: a transit that defeats "
                        "the straight move, phase one and the Cartesian tree is retried "
                        "as a detour through the fallback poses instead, that being a "
                        "different question rather than a longer look at the same one. "
                        "What this now bounds is the join inside --cartesian-recut, where "
                        "a stretch of a Cartesian route is being replaced at one fixed "
                        "gun opening and any route will do (default: %(default)g)")
    #PHASE TWO RUN TIME
    p.add_argument("--phase-two-solve-seconds", type=float, default=240.0,
                   metavar="SECONDS",
                   help="how long one phase-two run may search. Worth setting higher than "
                        "--phase-one-solve-seconds: where this is reached, restarting the "
                        "tree is usually the problem, so a longer single search helps "
                        "where another short one does not. See --phase-two-max-runs for "
                        "what still reaches it. Bounds OMPL, and the joint tree only under "
                        "--phase-two-samples 0 (default: %(default)g)")
    #PHASE TWO RUN LENGTH IN SAMPLES, FOR THE JOINT TREE
    p.add_argument("--phase-two-samples", type=int, default=1400, metavar="N",
                   help="how many samples one phase-two run of the joint tree draws before "
                        "giving up, in place of --phase-two-solve-seconds; also what a "
                        "detour's traverse leg gets per run. The 240 s it replaces at the "
                        "same median rate as --phase-one-samples. 0 times runs by "
                        "--phase-two-solve-seconds instead (default: %(default)s)")
    #CARTESIAN TREE: WHEN ONE GUN OPENING IS ABANDONED
    p.add_argument("--cartesian-solve-seconds", "--cartesian-seconds", type=float,
                   default=120.0, metavar="SECONDS", dest="cartesian_solve_seconds",
                   help="how long the Cartesian tree searches at one gun opening before "
                        "giving that opening up as having no route. Searches that end "
                        "early are restarted from a new seed until this is spent, and a "
                        "search that spends it whole is why an opening with no route "
                        "usually costs exactly this. Per opening, not per transit: the "
                        "tree steers by where the tool can go and a tip 150 mm open "
                        "sweeps a corridor a closed one never enters, so a search that "
                        "failed is evidence about the opening it ran at and about no "
                        "other -- which is what the next opening is for, and how many of "
                        "those there are is --cartesian-gun-openings. It runs alongside "
                        "phase one on every transit --near-panel-mm is in force for, so a "
                        "cell planned with no band never reaches it. Unlike the sampling "
                        "planner it searches the space the tool moves in: every edge it "
                        "builds is a straight tool move, checked along the line the tool "
                        "really takes. That makes it a specialist rather than a "
                        "replacement -- every route it can find is also a joint-space "
                        "route, so it searches strictly less than phase two does -- but "
                        "it concentrates the search into the corridor beside the panel, "
                        "which is where uniform joint sampling spends everything and "
                        "finds nothing. Under --cartesian-solve-samples, which is the "
                        "default, that limit and not this one abandons an opening, though "
                        "this still has to be above 0 for the tree to run. 0 turns the "
                        "tree off (default: %(default)g)")
    #CARTESIAN TREE: WHEN ONE GUN OPENING IS ABANDONED, IN SAMPLES
    p.add_argument("--cartesian-solve-samples", type=int, default=70, metavar="N",
                   help="how many samples the Cartesian tree draws at one gun opening, over "
                        "every seed it restarts from, before giving that opening up as "
                        "having no route -- in place of --cartesian-solve-seconds, so an "
                        "opening given up has had the same attempt on any machine and "
                        "under any load; only --segment-minutes bounds its time. The "
                        "search after an opening's first route is still timed, by "
                        "--cartesian-process-seconds. The default is the median rate "
                        "measured on 2026-11-30 (0.56 samples a second) times the 120 s it "
                        "replaces. 0 abandons openings by --cartesian-solve-seconds "
                        "instead (default: %(default)s)")
    #CARTESIAN TREE: HOW LONG ONE OPENING IS WORKED ONCE IT HAS A ROUTE
    p.add_argument("--cartesian-process-seconds", type=float, default=40.0,
                   metavar="SECONDS",
                   help="how long the Cartesian tree keeps searching at a gun opening "
                        "after its first route there, timed from that route and not "
                        "restarted by a second. Further searches run from new seeds, and "
                        "the lowest-penalty route of the whole set -- over every opening "
                        "attempted -- is the one that goes on to --cartesian-recut, as "
                        "phase one keeps its best. A tree settles for whichever route its "
                        "seed leads it to first, so searching again is the only way to "
                        "have a choice at all. A search that fails inside this window "
                        "spends the rest of it. 0 keeps the first route found at each "
                        "opening and moves on (default: %(default)g)")
    #CARTESIAN TREE: HOW MANY GUN OPENINGS IT MUST ATTEMPT
    p.add_argument("--cartesian-gun-openings", type=int, default=3, metavar="N",
                   help="least gun openings the Cartesian tree attempts per transit, "
                        "taken in order from the same screened rotation phase one deals "
                        "its runs round -- so --min-gun-openings is the most that can be "
                        "read here and a larger value is read as all of them. Each "
                        "opening gets its own --cartesian-solve-seconds and "
                        "--cartesian-process-seconds, so this multiplies them: at the "
                        "defaults a transit the tree cannot solve costs 3 x 120 s before "
                        "the detour is reached, and one that solves at once about 3 x 40 "
                        "s. 1 is what this did before it was a setting, where a transit "
                        "whose first search failed never saw a second opening and one "
                        "that solved saw however many fitted in the time left "
                        "(default: %(default)g)")
    #HOW FAR ONE EXTEND REACHES
    p.add_argument("--cartesian-extend-mm", type=float, default=80.0, metavar="MM",
                   help="furthest one extend of the Cartesian tree drives the tool. Short "
                        "extends explore reliably but grow the tree slowly; long ones "
                        "cover ground but are refused whole the moment any station on "
                        "them fails, wasting the inverse kinematics already spent on the "
                        "stations before it (default: %(default)g)")
    #HOW FAR OUTSIDE THE ENDPOINTS IT LOOKS
    p.add_argument("--cartesian-margin-mm", type=float, default=300.0, metavar="MM",
                   help="how far outside the box spanned by the two endpoints the tree "
                        "samples for a way round. A detour has to leave the straight line "
                        "to be worth finding, and what the figure really bounds is how "
                        "far the tool may be backed out of a pocket: measured on one "
                        "extraction leg, 200 mm let the box reach 267 mm from the weld "
                        "along its own retreat axis and 300 mm reaches 371 mm. It costs "
                        "volume -- the same leg's box goes from 1.18 to 2.03 m3, so the "
                        "share of samples landing within one extend of the locator falls "
                        "from 0.59%% to 0.36%% -- which is only worth paying where the "
                        "near region is already covered (default: %(default)g)")
    #HOW FAR CLEAR OF THE FIXTURE THE SECOND, WIDER BOX STANDS
    p.add_argument("--cartesian-wide-box-mm", type=float, default=300.0, metavar="MM",
                   help="how far clear of the panels and tooling a second, wider sampling "
                        "box stands, offered to the legs of a detour that back a locator "
                        "out of its pocket -- the legs the tree is the only solver for. "
                        "It is used only by a seed following a failure at the same gun "
                        "opening, and what is sampled is the smallest box enclosing both "
                        "it and the endpoint box, rather than it alone. The endpoint box "
                        "is a hard wall on how far the tool may be put from the straight "
                        "line between the two ends, which is "
                        "the right guess almost always and, where it is wrong, is wrong by "
                        "excluding the only way round; measured on one extraction leg it "
                        "is 2.03 m3 against 9.12 m3 for this one. 0 leaves the second box "
                        "out (default: %(default)g)")
    #HOW FAR THE TOOL MAY BE TURNED OFF THE DIRECT INTERPOLATION
    p.add_argument("--cartesian-tilt-deg", type=float, default=45.0, metavar="DEG",
                   help="how far off the interpolation between the two endpoint "
                        "orientations a sampled orientation may be turned. A tool square "
                        "to the panel at a weld is square to it most of the way in, and "
                        "sampling orientations freely would spend nearly the whole budget "
                        "on ones no route uses (default: %(default)g)")
    #CARTESIAN TREE: SHORTEN THE FIRST STATION OF AN EXTEND THAT CANNOT TAKE ONE
    p.add_argument("--cartesian-min-step-mm", type=float, default=0.875, metavar="MM",
                   help="when the first station of a Cartesian tree extend fails -- no "
                        "inverse kinematics, a branch flip or a collision -- retry the "
                        "same tool line at half that station, then a quarter, travel and "
                        "turn together, until its travel is at most this (and its turn "
                        "the same fraction of --check-step-deg), and keep the first that "
                        "passes as the node. A station is up to --check-step-mm of "
                        "travel, the smallest move the tree can make, so in a tight "
                        "pocket an extend can fail having kept nothing. Only the one "
                        "short station is taken. The default is three halvings of the "
                        "default --check-step-mm. Has no effect under --check-step-mm 0. "
                        "The log line says how many nodes each tree owes to it. 0 is off "
                        "(default: %(default)g)")
    #CARTESIAN TREE: GROW A SAMPLE FROM ANOTHER NODE WHEN THE NEAREST CANNOT MOVE
    p.add_argument("--cartesian-candidates", type=int, default=3, metavar="N",
                   help="how many nodes of the Cartesian tree one sample may be grown "
                        "from. The nearest node goes first, as it always has; when it "
                        "moves less than one full station -- nothing, or only a shortened "
                        "one -- the next is taken from the nodes near the sample, at least "
                        "--cartesian-candidate-spacing-mm from every node already tried, "
                        "ranked by distance over how far that node's extends have got. A "
                        "node wrapped round a panel is usually the nearest and rarely the "
                        "one that can move. The connect does the same with its target when "
                        "a step keeps nothing. Draws no random numbers, so a seed replays "
                        "the same samples. 1 is the nearest node alone "
                        "(default: %(default)s)")
    p.add_argument("--cartesian-candidate-spacing-mm", type=float, default=40.0,
                   metavar="MM",
                   help="how far apart in the Cartesian tree's metric -- tool travel plus "
                        "turn at the orientation weight -- the nodes one sample is grown "
                        "from must be. Nodes close together tend to be boxed in the same "
                        "way (default: %(default)g)")
    #GIVE THE OUT-OF-BAND PART OF A CARTESIAN ROUTE BACK TO OMPL
    p.add_argument("--cartesian-recut", type=boolean, nargs="?", const=True, default=True,
                   metavar="BOOL",
                   help="cut a Cartesian-tree route where it leaves the --near-panel-mm "
                        "band and re-plan what lies outside it with the sampling planner, "
                        "under the regular phase one and phase two. The tree has to reach "
                        "the far endpoint, so it returns straight tool moves over the "
                        "whole transit, including the long withdrawal between two nearby "
                        "welds -- which is where a joint move crosses directly and a "
                        "straight-line route is only a detour the tree had no way to "
                        "avoid. The cuts become waypoints just outside the band and every "
                        "state between them is dropped, linear or not; the near-panel "
                        "stretches keep the states the tree validated. A stretch whose "
                        "straight joint move is already clear takes that move and spends "
                        "no runs; one the planner cannot join keeps its Cartesian states, "
                        "so this can only cost time, never a route (default: %(default)s)")
    #PLAN THE SAMPLING PLANNER'S SLOT WITH OUR OWN JOINT-SPACE TREE INSTEAD OF OMPL
    p.add_argument("--joint-tree", type=boolean, nargs="?", const=True, default=True,
                   metavar="BOOL",
                   help="run every sampling-planner search with weldpath.jointtree "
                        "instead of OMPL -- phase one, phase two and the gap joins inside "
                        "--cartesian-recut. It is the same question over the same state "
                        "space, so it replaces that planner rather than joining the "
                        "candidate set, and the Cartesian tree is untouched and still "
                        "ranked against whatever this returns. --phase-one-runs and "
                        "--phase-one-solve-seconds still bound it. Two differences are "
                        "worth knowing before reading a log: every edge is checked by this "
                        "cell's own --check-step-deg grid with the tool-space bisection "
                        "under it, so a route from here cannot be refused as 'not clear "
                        "under this cell's own check' the way 47 of 1017 OMPL runs over "
                        "nine studies were; and it is far slower per sample, measured at "
                        "about 183 ms against OMPL's C++ state validator, so on six real "
                        "Path 4 legs at 15 s each it solved 2 of 12 attempts against "
                        "OMPL's 3. It is here to be measured, not because it is better "
                        "(default: %(default)s)")
    #HOW MANY TIMES EACH SEGMENT IS REFINED
    p.add_argument("--refine-attempts", type=int, default=1, metavar="N",
                   help="how many times each segment's shortcut and polish are run, the "
                        "quickest result being kept. The refinements of every segment are "
                        "deferred until all the searching is done and then run together "
                        "across --workers threads, so attempts are jobs in that one queue "
                        "rather than repeats that wait their turn. 1 spends the passes "
                        "exactly as they were spent before they were deferred; more is "
                        "worth having because both passes are hill climbs whose seed "
                        "chooses the hill, and it costs that many times the budget per "
                        "segment, bounded by how many threads there are to spend it on "
                        "(default: %(default)s)")
    #HOW MANY SOLVE AND POLISH ATTEMPTS RUN AT ONCE
    p.add_argument("--workers", type=int, default=0, metavar="N",
                   help="how many search and refinement attempts may run at once, on threads. "
                        "0 is one per core bar one, capped at 8. The attempts a phase "
                        "makes are independent by construction -- a tree search at one "
                        "gun opening knows nothing of the one at another, and one "
                        "segment's refinement nothing of another's -- and every phase "
                        "that runs "
                        "them already kept the set and ranked it, so this changes what a "
                        "phase costs rather than what it finds. Threads and not "
                        "processes: the bindings release the interpreter lock inside the "
                        "collision and kinematics calls, which is where the time goes, so "
                        "the geometry stays shared and a worker costs its own broadphase "
                        "proxies and caches rather than a second copy of the cell. "
                        "Reaches the Cartesian tree (a thread per gun opening), the joint "
                        "tree's phase one (a thread per run) and the refinement, which is "
                        "deferred until every segment has been searched and then run a "
                        "segment, or one --refine-attempts attempt, per thread. OMPL is "
                        "left sequential because its runs move the environment every "
                        "worker shares. 1 runs everything inline, exactly as before this "
                        "existed "
                        "(default: %(default)s)")
    #JOINT TREE: HOW FAR ONE EXTEND REACHES
    p.add_argument("--joint-tree-extend-rad", type=float, default=0.5, metavar="RAD",
                   help="furthest any one joint moves in a single extend of the joint "
                        "tree. An extend costs at most this over --check-step-deg "
                        "collision tests and nothing else -- there is no inverse "
                        "kinematics behind it -- so this sets the price of a sample "
                        "directly. Untuned: 0.5 rad is about ten check steps "
                        "(default: %(default)g)")
    #JOINT TREE: WHETHER IT SAMPLES THE WHOLE OF THE JOINT LIMITS
    p.add_argument("--joint-tree-margin-rad", type=float, default=0.0, metavar="RAD",
                   help="confine the joint tree's samples to the box the transit's two "
                        "endpoints span, inflated by this much and intersected with the "
                        "joint limits. 0 samples the whole of the limits, which is what "
                        "OMPL does and so is the default for comparing against it. Worth "
                        "raising above 0: uniform sampling over the limits puts most "
                        "samples in open air, and that is where being in Python rather "
                        "than C++ costs most -- about 10x a state against 1.04x for a "
                        "state 5 mm off a panel -- so narrowing the box concentrates the "
                        "search where the handicap is smallest. Like "
                        "--cartesian-margin-mm it is a hard wall on where the arm may be "
                        "put, not a preference (default: %(default)g)")
    #JOINT TREE: HOW MUCH EXTRA JOINT 2 MOTION EACH EXTEND CARRIES
    p.add_argument("--joint-tree-j2-bias", type=float, default=2.0, metavar="X",
                   help="multiply joint 2's share of every joint tree extend towards a "
                        "random sample by this. The sample and its nearest node are "
                        "unchanged and the extend is no longer -- the other joints keep "
                        "their deltas -- so it reapportions an extend rather than "
                        "lengthening it. Samples aimed at the far tree and every connect "
                        "are left alone. Joint 2's range is narrow, so 2 gives about 1.5x "
                        "its motion, not 2x; and in open space at Path 1's start pose it "
                        "did not widen how far from the robot the tree's nodes sit, which "
                        "joint 3 sets far more than joint 2. 1 is the unbiased search "
                        "(default: %(default)g)")
    #JOINT TREE: SHARE OF SAMPLES DRAWN BY DIRECTION RATHER THAN POSITION
    p.add_argument("--joint-tree-direction-share", type=float, default=0.5, metavar="X",
                   help="share of the joint tree's random samples, 0 to 1, drawn as a "
                        "direction from the growing tree's root, at a uniform distance up "
                        "to the edge of the sampling box. The direction is uniform in tool "
                        "travel at the root, mapped to the least joint motion that makes it "
                        "through the Jacobian there, so near the root the tool is sent every "
                        "way about equally. Uniformly drawn positions seen from a root near a "
                        "joint limit mostly lie towards the middle of the ranges; these favour no "
                        "direction, so one pointing outward is asked for far more often "
                        "and one pointing into the large parts of the box far less. "
                        "--joint-tree-j2-bias is not applied to them. 0 is off "
                        "(default: %(default)g)")
    #JOINT TREE: SHORTEN THE FIRST STATION OF AN EXTEND THAT CANNOT TAKE ONE
    p.add_argument("--joint-tree-min-step-deg", type=float, default=0.375, metavar="DEG",
                   help="when the first --check-step-deg station of a joint tree extend "
                        "collides, retry the same chord at half that step, then a "
                        "quarter, until the step is at most this, and keep the first "
                        "that clears as the node. A station is the smallest move the tree "
                        "can make, and near a tight goal one can carry the tool tens of "
                        "millimetres, so an extend that fails there keeps nothing and the "
                        "tree rooted in the pocket barely grows. Only the one short "
                        "station is taken, so an open-air extend costs nothing extra. The "
                        "default is three halvings of the default --check-step-deg. The "
                        "log line says how many nodes each tree owes to it. 0 is off "
                        "(default: %(default)g)")
    #JOINT TREE: GROW A SAMPLE FROM ANOTHER NODE WHEN THE NEAREST CANNOT MOVE
    p.add_argument("--joint-tree-candidates", type=int, default=3, metavar="N",
                   help="how many nodes of the joint tree one sample may be grown from. "
                        "The nearest node goes first, as it always has; when it moves "
                        "less than one full station -- nothing, or only a shortened one -- "
                        "the next is taken from the nodes near the sample, at least "
                        "--joint-tree-candidate-spacing-rad from every node already tried, "
                        "ranked by distance over how far that node's extends have got. A "
                        "node wrapped round a panel is usually the nearest and rarely the "
                        "one that can move. The connect does the same with its target when "
                        "a step keeps nothing. Draws no random numbers, so a seed replays "
                        "the same samples. 1 is the nearest node alone "
                        "(default: %(default)s)")
    p.add_argument("--joint-tree-candidate-spacing-rad", type=float, default=0.2,
                   metavar="RAD",
                   help="how far apart, as the largest single joint's difference, the "
                        "nodes one joint tree sample is grown from must be. Nodes close "
                        "together tend to be boxed in the same way (default: %(default)g)")
    #HOW MANY GUN OPENINGS A TRANSIT IS PLANNED OVER
    p.add_argument("--min-gun-openings", type=int, default=5, metavar="N",
                   help="gun openings a transit is planned over in phase one. The runs of "
                        "--phase-one-runs are dealt round them, one opening each and back "
                        "to the first when the list runs out, and the cheapest solution "
                        "of the whole set ships whichever opening it came from -- so the "
                        "choice between openings is made on what each produced rather "
                        "than on the order they were offered in. The list is filled in "
                        "preference order: the opening the robot departs with, the one it "
                        "must arrive holding, then closed, widest and half open, then "
                        "further ones bisecting the widest untried range. An opening that "
                        "puts either end of the transit in collision is skipped and does "
                        "not count, so this counts openings that can be planned at rather "
                        "than openings proposed (default: %(default)g)")
    #HOW MANY MORE ARE HELD BACK FROM THE DIRECT SEARCH
    p.add_argument("--extra-gun-openings", type=int, default=3, metavar="N",
                   help="further gun openings, beyond --min-gun-openings, held back from "
                        "the direct transit. Nothing searching the whole transit at once "
                        "runs at these; what walks them is the detour through the "
                        "fallback poses, which tries every opening on both lists leg by "
                        "leg, and the gap join inside --cartesian-recut. Holding some "
                        "back is what keeps a wider rotation from spreading phase one so "
                        "thin that no opening gets enough runs to choose between routes. "
                        "Chosen and screened exactly as the others are, so one that puts "
                        "a pose in collision does not count towards the total "
                        "(default: %(default)g)")
    p.add_argument("--gun-opening-round-mm", type=float, default=5.0, metavar="MM",
                   help="multiple that every gun opening the program chooses is "
                        "rounded to, so that it commands round figures -- the bisections, "
                        "the half-open candidate, and the widest, which is a joint limit "
                        "through 2*arm*sin(limit/2) and so is never round on its own. The "
                        "widest rounds *down*, a limit being a limit, which gives up the "
                        "last few millimetres of the gun's travel; everything else rounds "
                        "to nearest. A weld's declared opening is process data and is "
                        "never rounded. An opening that rounds onto one already being "
                        "tried is dropped, so a coarse setting over a narrow range yields "
                        "fewer openings than asked for. 0 rounds nothing "
                        "(default: %(default)g)")
    #WHAT A WIDE GUN COSTS A ROUTE
    p.add_argument("--gun-opening-weight", type=float, default=1.5, metavar="X",
                   help="what a second counts as when it is flown with the gun at full "
                        "travel, 1x being what it counts as with the gun shut and the "
                        "figures in between linear in the opening. A wider gun is neither "
                        "a collision nor slower, so without this nothing prefers a narrow "
                        "one and the clearance penalty actively prefers a wide one -- "
                        "swinging the tip out of the way is the cheapest clearance there "
                        "is to buy. This prices the opening instead, so a route buys a "
                        "wider gun only where it is worth the seconds: it is charged on "
                        "the whole penalised cost of a route, not just on the part the "
                        "clearance penalty added, or a transit nowhere near the panels "
                        "would have nothing to scale and could open the gun for free. It "
                        "decides between candidate routes found at different openings and "
                        "drives --retune-gun-openings; wherever the opening is fixed it "
                        "is the same factor on both sides of every comparison and cancels "
                        "exactly, so the refinement passes are untouched. 1 switches it "
                        "off (default: %(default)g)")
    #HOW MANY OPENINGS THE FINISHED ROUTE IS RE-PRICED AT
    p.add_argument("--retune-gun-openings", type=int, default=4, metavar="N",
                   help="gun openings each found leg is re-priced at once it has been "
                        "reduced and before it is refined, keeping the cheapest. "
                        "Everything before this picks "
                        "an opening in order to FIND a route -- the phases search at "
                        "several and the cheapest answer ships whichever one it came "
                        "from, and a clear straight move is simply taken at the first "
                        "opening that clears it -- so the opening ends up decided by what "
                        "it did for the search. The route is then fixed and the opening "
                        "is still free, and this is what asks which of the openings that "
                        "fly it is worth flying it at. Candidates come in the same "
                        "preference order the search uses and are validated along the "
                        "whole leg rather than at its ends, the tip being part of the "
                        "machine that has to fit; the route itself is never re-planned, "
                        "and the deferred shortcut and polish then run at whichever "
                        "opening this chose. Costs one validation and one scoring of an "
                        "already-reduced leg per opening. 0 leaves each leg at the "
                        "opening it was found at (default: %(default)g)")
    #FALLBACK POSES
    #HOW MANY ENDS OF A TRANSIT GET ONE
    p.add_argument("--fallback-poses", type=int, default=2, metavar="N",
                   help="how many of a transit's two ends get a fallback pose of their "
                        "own, for a transit that cannot be flown directly. At 2, the "
                        "default, the detour is w1 -> f1 -> f2 -> w2: f1 backs the start "
                        "locator out of the pocket it sits in, f2 does the same for the "
                        "end locator, and the leg between them crosses open air. A "
                        "transit has two ends and each has one fallback, so 2 is every "
                        "pose there is and anything higher is read as 2. At 1 only the "
                        "start locator gets one and the detour is w1 -> f1 -> w2, which "
                        "still asks one leg to reach all the way into the end locator's "
                        "pocket. 0 looks for none, and a transit with no direct route "
                        "then fails rather than detouring (default: %(default)g)")
    #HOW FAR A FALLBACK POSE STAYS OFF THE PARTS
    p.add_argument("--fallback-distance-mm", type=float, default=100.0, metavar="MM",
                   help="how much room a fallback pose has to leave between every part of "
                        "the robot and gun and the nearest panel or tooling, measured on "
                        "the convex hulls the planner collides against. A pose that is "
                        "merely collision free is not enough: the point of routing a "
                        "difficult transit through one is that the arm has room to "
                        "manoeuvre when it gets there (default: %(default)g)")
    #HOW FAR EACH SEARCH STEP MOVES
    p.add_argument("--fallback-step-mm", type=float, default=40.0, metavar="MM",
                   help="distance each step of the fallback-pose search moves the tool, "
                        "for every method that searches by stepping. Smaller finds a pose "
                        "closer in and costs more inverse-kinematics solves to reach the "
                        "same distance out (default: %(default)g)")
    #EFFORT ONCE THE PREFERRED ANSWER HAS FAILED
    p.add_argument("--fallback-runs", type=int, default=3, metavar="N",
                   help="sampling-planner runs allowed per phase on a leg of the detour "
                        "through the fallback poses. Nearly the whole worst case sits in "
                        "that tail -- legs times gun openings -- and it is where the full "
                        "budget buys least: phase one's expense buys a choice between "
                        "routes, and by the time a transit is being broken into legs the "
                        "question is whether there is a route at all. Only the leg "
                        "between the two fallback poses spends these; the legs out of the "
                        "locators go to the Cartesian tree alone. 0 spends the full "
                        "--phase-one-runs on every leg (default: %(default)g)")
    #endregion
    #region ###OPTIMISATION###

    #DISABLE SHORTCUT PASS
    p.add_argument("--no-shortcut", dest="shortcut", action="store_false",
                   help="skip the shortcutting pass and emit the sampling planner's own "
                        "route, which is typically much longer")
    #SHORTCUT PASS TIME
    p.add_argument("--shortcut-seconds", type=float, default=60.0, metavar="SECONDS",
                   help="time budget for shortcutting each freespace transit; longer "
                        "budgets keep shortening with diminishing returns. Bounds the pass "
                        "only under --shortcut-attempts 0, but 0 here still turns the "
                        "pass off (default: %(default)g)")
    #SHORTCUT PASS LENGTH IN ATTEMPTS
    p.add_argument("--shortcut-attempts", type=int, default=80, metavar="N",
                   help="how many cuts the shortcutting pass tries on each transit before "
                        "it stops, in place of --shortcut-seconds, so a route has had the "
                        "same refinement on any machine and under any load. It still stops "
                        "early once every span of the route has been tried. The default is "
                        "the median rate over the study logs on 2026-11-30 (1.33 cuts a "
                        "second) times the 60 s it replaces. 0 times the pass by "
                        "--shortcut-seconds instead (default: %(default)s)")
    #DISABLE THE TOOL STAND-OFF TRIALS
    p.add_argument("--no-tip-standoff", dest="tip_standoff", action="store_false",
                   help="skip the pass that tries the finished route again with the gun "
                        "opened wider and the tool backed off, before it is polished. "
                        "Four trials: the gun 5 mm wider with the approach left alone, "
                        "5 mm wider with half and then all of that taken out of the "
                        "approach, and 10 mm wider with half of it -- which back the "
                        "moving electrode off the panel, the fixed one off it, or both "
                        "evenly. Every waypoint but the route's two ends moves, the whole "
                        "route is re-checked and re-priced at the new opening, and the "
                        "cheapest of the five answers ships. A route in open air has no "
                        "clearance penalty to reduce, so it keeps what it was planned "
                        "with; what the pass costs is four inverse-kinematics solves per "
                        "waypoint and four validations of the route")
    #POLISH PASS TIME
    p.add_argument("--polish-seconds", type=float, default=240.0, metavar="SECONDS",
                   help="time budget for the final pass over each transit's emitted "
                        "waypoints, which removes and relocates them under the full "
                        "stop-to-stop time the robot really pays for each one. The "
                        "earlier passes work on a densified path where a waypoint is a "
                        "sampling artefact rather than a stop; this one does not. Bounds "
                        "the pass only under --polish-attempts 0, but 0 here still turns "
                        "the pass off (default: %(default)g)")
    #POLISH PASS LENGTH IN ATTEMPTS
    p.add_argument("--polish-attempts", type=int, default=130, metavar="N",
                   help="how many relocations the polish pass draws on each transit before "
                        "it stops, in place of --polish-seconds, so a route has had the "
                        "same refinement on any machine and under any load. "
                        "--polish-min-attempts still holds where it is the larger. The "
                        "default is the median rate over the study logs on 2026-11-30 "
                        "(0.54 relocations a second) times the 240 s it replaces. 0 times "
                        "the pass by --polish-seconds instead (default: %(default)s)")
    #POLISH PASS MINIMUM ATTEMPTS
    p.add_argument("--polish-min-attempts", type=int, default=20, metavar="N",
                   help="fewest relocation attempts the polish pass must make on a "
                        "transit, whatever --polish-seconds says. The floor outranks the "
                        "clock: the pass keeps drawing until it has made this many, "
                        "however long they take. A relocation is a random draw, so a "
                        "budget that expires early hands back a route barely sampled "
                        "rather than one judged and kept -- and that happens first on "
                        "exactly the slow legs that most need the pass, where every "
                        "attempt costs a collision check along a Cartesian line. Does "
                        "not override a caller declining the pass: --no-shortcut and a "
                        "leg deferring its refinement still skip it entirely. 0 leaves "
                        "the clock in sole charge (default: %(default)g)")
    #HOW FAR A RELOCATION MOVES A WAYPOINT
    p.add_argument("--relocate-min-mm", type=float, default=5.0, metavar="MM",
                   help="shortest displacement the polish pass tries when "
                        "relocating a waypoint, as approximate tool travel rather than "
                        "joint angle. Below the resolution at which a move changes "
                        "anything, an attempt is a collision check spent to learn "
                        "nothing (default: %(default)g)")
    p.add_argument("--relocate-max-mm", type=float, default=75.0, metavar="MM",
                   help="longest displacement that pass tries. This is what lets a "
                        "waypoint leave the neighbourhood it was sampled in, so it has "
                        "to cover the distance from a route to the one beside it; too "
                        "small and polish can only ever tidy the route it was given "
                        "(default: %(default)g)")
    #SHAPE OF THE DRAW BETWEEN THEM
    p.add_argument("--relocate-exponent", type=float, default=2, metavar="E",
                   help="shape of the distance draw between --relocate-min-mm and "
                        "--relocate-max-mm, as min + (max - min) * x**E for x uniform on "
                        "[0, 1). 1 is flat: a 5 mm nudge and a 75 mm shove equally "
                        "likely. Above 1 crowds the draw towards the minimum, spending "
                        "most attempts probing around a waypoint rather than throwing it "
                        "across the cell, which suits a route already near its answer; "
                        "below 1 crowds it towards the maximum (default: %(default)g)")
    #endregion
    #region ###WAYPOINT CONSTRAINTS###
    #ENABLE THE JOINT 5 STOP BAND
    p.add_argument("--j5-stop-band", type=boolean, nargs="?", const=True, default=True,
                   metavar="BOOL",
                   help="forbid waypoints from stopping with joint 5 within "
                        "--j5-stop-band-deg of zero; moves may still pass through that band "
                        "between waypoints. false lets waypoints stop with joint 5 anywhere "
                        "in its range (default: %(default)s)")
    #HOW CLOSE TO ZERO JOINT 5 MAY STOP
    p.add_argument("--j5-stop-band-deg", type=float, default=15.0, metavar="DEG",
                   help="smallest magnitude joint 5 may hold at a waypoint. Enforced on "
                        "every finished route, during the search and again after "
                        "refinement, by removing an offending waypoint or moving its "
                        "joint 5 just outside the band, whichever is quicker; a route "
                        "where neither is collision free and allowed by the motion-"
                        "profile rules is refused like any other failed route, and a "
                        "refinement refused this way leaves the searched route standing. "
                        "Locator poses prefer an IK solution outside the band and "
                        "are warned about when none exists (default: %(default)g)")
    #endregion
    #region ###LINEAR MOTION NEAR THE PARTS###
    #DISABLE LINEAR MOTION NEAR THE PARTS
    p.add_argument("--no-near-panel-linear", dest="near_panel_linear",
                   action="store_false",
                   help="plan every transit as joint motion throughout, rather than "
                        "re-planning the stretches that run close to the parts as straight "
                        "moves")
    #WHAT COUNTS AS NEAR A PART
    p.add_argument("--near-panel-mm", type=float, default=50.0, metavar="MM",
                   help="clearance from a panel or from tooling at or under which a "
                        "transit counts as working near the parts, and is re-planned as "
                        "linear motion. Larger means more of the route comes out linear, "
                        "which is more predictable and slower to execute (default: %(default)g)")
    #HOW FAR OUT LINEAR MOTION MAY BE CREATED
    p.add_argument("--linear-introduce-mm", type=float, default=120.0, metavar="MM",
                   help="clearance above which the optimisation passes may not introduce "
                        "linear motion that was not already there. A move is linear when "
                        "either of its ends is inside --near-panel-mm, which says nothing "
                        "about where the other end is, so a shortcut that cuts from a "
                        "state well clear of the parts straight to one against them "
                        "creates a single straight move the robot must have collision-free "
                        "inverse kinematics along for its whole length and flies under "
                        "--linear-speed-mm-s all the way in. This caps how far out such a "
                        "move may start: a replacement reaching in from beyond this is "
                        "refused unless the stretch it replaces already did the same, so "
                        "reaches the route arrived with survive being shortened, thinned "
                        "and relocated while no pass can create one. Never read as less "
                        "than --near-panel-mm, since a move with both ends in the band is "
                        "linear wherever it runs and has nothing to introduce. 0 places no "
                        "limit (default: %(default)g)")
    #HOW FAR THE TOOL MAY TURN WITHIN ONE STRAIGHT MOVE
    p.add_argument("--linear-reorient-deg", type=float, default=90.0, metavar="DEG",
                   help="furthest the tool may turn within a single straight move that "
                        "an optimisation pass creates. A reduction replaces a stretch of "
                        "route with one move between its ends, and nothing in the cost "
                        "resists that move reorienting the tool on the way: measured on "
                        "one segment, a 110-point stretch became a single 773 mm move "
                        "carrying 143 deg of tool rotation, which polishing then widened "
                        "to 166 deg. The waypoints such a reduction deletes are exactly "
                        "what made the sweep gradual, so a replacement turning the tool "
                        "further than this is refused and they are kept. Measured as the "
                        "angle between the orientations at the two ends, which cannot "
                        "exceed 180, so 180 or more places no limit -- and neither does "
                        "0 (default: %(default)g)")
    #PRICE OF REACHING INTO THE BAND FROM OUTSIDE IT
    p.add_argument("--linear-crossing-penalty-s", type=float, default=100.0,
                   metavar="SECONDS",
                   help="add this flat surcharge to any move that reaches into the "
                        "proximity band from outside it, while the optimisation passes "
                        "are choosing between routes. The same figure for every crossing "
                        "however long the move, so it prices how many times the route "
                        "enters the band and nothing else: a route that dips in and out "
                        "repeatedly pays per dip, while a change that leaves the crossing "
                        "count alone is left alone. In particular, deleting a waypoint "
                        "from inside the band crosses once either way, so this cancels "
                        "and the decision falls back to ordinary time -- which is what "
                        "clears out the near-coincident pairs of vias that used to sit "
                        "either side of the edge costing a stop apiece. What holds a "
                        "linear sweep back from growing outward is --linear-speed-mm-s: "
                        "growing it turns a joint hop into a linear one, so the cap lands "
                        "on one side of the comparison and does not cancel. A costing "
                        "figure and nothing else: not time the robot spends, absent from "
                        "the exported cycle time, and not scaled by the clearance "
                        "penalty. 0 charges nothing (default: %(default)g)")
    #endregion
    #region ###COLLISION HULLS###
    #DROP TINY SHELLS
    p.add_argument("--min-shell-mm", type=float, default=10.0,
                   help="drop collision shells smaller than this across their bounding "
                        "box diagonal (default: %(default)g)")
    #SHELL COUNT CAP PER LINK
    p.add_argument("--max-shells", type=int, default=1500,
                   help="keep at most this many convex shells per link; fewer is faster "
                        "but coarser (default: %(default)g)")
    #HULL REFINEMENT CELL SIZE
    p.add_argument("--hull-cell-mm", type=float, default=50.0, metavar="MM",
                   help="split shells that a single convex hull fits badly into cells of "
                        "roughly this size, hulling each one, so the collision geometry "
                        "follows recesses instead of bridging them. Smaller is more "
                        "accurate and slower; 0 disables (default: %(default)g)")
    #HOW COARSE THE GEOMETRY AWAY FROM THE WELDS AND THE TCP GETS
    p.add_argument("--far-cell-mm", type=float, default=300.0, metavar="MM",
                   help="cell size used beyond --shell-split-weld-prox and "
                        "--shell-split-tcp-prox, for links in no category of their own. "
                        "An absolute size rather than a multiple of the near cell: how "
                        "coarse the far side of a part may be is a property of that part, "
                        "and tightening the near side is no reason for the far side to "
                        "follow it down. 0 makes each far shell a single hull, which is "
                        "coarser still and can bridge back across the welds "
                        "(default: %(default)g)")
    #WHEN A SHELL NEEDS REFINING AT ALL
    p.add_argument("--hull-fill", type=float, default=0.85, metavar="F",
                   help="how much of its own bounding box a shell must fill before a "
                        "single hull is accepted for it; below this it is split by "
                        "--hull-cell-mm. Raise it towards 1 for geometry whose recesses "
                        "matter, such as panelling full of shallow bowls that a hull "
                        "would skin over (default: %(default)g)")
    #CELL SIZE: ARM
    p.add_argument("--robot-cell-mm", type=float, default=0, metavar="MM",
                   help="--hull-cell-mm for the arm's own links. The arm never comes close "
                        "enough to the parts for hull error to decide anything, so this is "
                        "the first thing to switch off (default: %(default)g, i.e. off)")
    #FAR CELL SIZE: ARM
    p.add_argument("--robot-far-cell-mm", type=float, default=0, metavar="MM",
                   help="--far-cell-mm for the arm's own links. Inert while "
                        "--robot-cell-mm is 0, since nothing on the arm is refined at all "
                        "(default: %(default)g, i.e. one hull)")
    #CELL SIZE: GUN
    p.add_argument("--gun-cell-mm", type=float, default=60, metavar="MM",
                   help="--hull-cell-mm for the gun body and moving tip. Reduces "
                        "webbing around the electrodes at lower values (default: %(default)g)")
    #FAR CELL SIZE: GUN
    p.add_argument("--gun-far-cell-mm", type=float, default=360, metavar="MM",
                   help="--far-cell-mm for the gun body and moving tip, i.e. the part of "
                        "the gun further than --shell-split-tcp-prox from the tool centre "
                        "point. The C-frame and the servo behind it never approach "
                        "anything the electrodes have not reached first (default: %(default)g)")
    #CELL SIZE: TOOLING
    p.add_argument("--tooling-cell-mm", type=float, default=30, metavar="MM",
                   help="--hull-cell-mm for static objects the manifest calls tooling. "
                        "These are the largest meshes in the cell and refinement runs "
                        "after --max-shells, so a small cell here dominates both "
                        "preparation and every later collision check (default: %(default)g)")
    #FAR CELL SIZE: TOOLING
    p.add_argument("--tooling-far-cell-mm", type=float, default=250, metavar="MM", #from 150
                   help="--far-cell-mm for static objects the manifest calls tooling. "
                        "These are the largest meshes in the cell, so this is the value "
                        "that decides most of the shell count (default: %(default)g)")
    #CELL SIZE: PANELS
    p.add_argument("--panel-cell-mm", type=float, default=20, metavar="MM",
                   help="--hull-cell-mm for static objects the manifest calls panel. This "
                        "is the geometry that is concave exactly where the welds are, so "
                        "it is where a small cell is worth paying for (default: %(default)g)")
    #FAR CELL SIZE: PANELS
    p.add_argument("--panel-far-cell-mm", type=float, default=40, metavar="MM",
                   help="--far-cell-mm for static objects the manifest calls panel. The "
                        "part of a panel away from every weld still has to be traversed, "
                        "so it is worth keeping finer than the tooling around it "
                        "(default: %(default)g)")
    #BEND SPLITTING: PANELS
    p.add_argument("--split-panel-bends", type=boolean, nargs="?", const=True, default=True,
                   metavar="BOOL",
                   help="split each panel cell near a weld again wherever the sheet in it "
                        "bends, so a hull cannot fill the corner between a flat face and "
                        "the slope rising out of it; a cell size only limits how far such "
                        "a bridge reaches, not whether one forms (default: %(default)s)")
    p.add_argument("--panel-bend-mm", type=float, default=3.0, metavar="MM",
                   help="how far a panel cell may depart from flat before it counts as "
                        "bent: its thickness along the direction it mostly faces, which is "
                        "also the most its hull can then stand off the sheet. Keep it above "
                        "the thickest stack of sheet, or flat cells read as bent "
                        "(default: %(default)g)")
    #region ###HULL MERGING###
    #MERGE CELL PER CATEGORY
    p.add_argument("--merge-cell-mm", type=float, default=0, metavar="MM",
                   help="beyond the focus radius, pool the geometry and re-cut it on a "
                        "grid of this size, so one hull covers everything in a cell "
                        "whatever solid it came from. This is the only step that can "
                        "*reduce* a hull count set by how the CAD was assembled: every "
                        "other option here can divide a shell but never combine two, so a "
                        "link that arrives already decomposed pays one hull per solid "
                        "however coarse the cell is. On the sample gun body 895 of 997 "
                        "components are smaller than --gun-cell-mm and no splitting "
                        "option touches them at all. Merging only ever adds space -- a "
                        "hull over pooled material contains the hulls it replaces -- so "
                        "it can report a collision that is not there but never miss one "
                        "that is, which is the opposite trade from --enclosed-probe-mm. "
                        "How much it adds is bounded by the cell. Applies to every "
                        "category at once; prefer the per-category options "
                        "(default: %(default)g, i.e. off)")
    p.add_argument("--robot-merge-mm", type=float, default=None, metavar="MM",
                   help="--merge-cell-mm for the arm's own links. The arm never comes "
                        "close to anything, so it tolerates the coarsest merge in the "
                        "cell (default: unset)")
    p.add_argument("--gun-merge-mm", type=float, default=120, metavar="MM",
                   help="--merge-cell-mm for the gun body and moving tip. This is the "
                        "geometry it was written for: 99%% of the gun's components sit "
                        "beyond --shell-split-tcp-prox, and merging the far ones at "
                        "120 mm takes the body from about 2000 hulls to about 110. Weigh "
                        "it against transit -- the far body is what sweeps past the "
                        "tooling, and a merged hull claims the space between the solids "
                        "it covers (default: %(default)g)")
    p.add_argument("--tooling-merge-mm", type=float, default=None, metavar="MM",
                   help="--merge-cell-mm for static objects the manifest calls tooling. "
                        "These are the largest meshes in the cell and set most of the "
                        "total hull count (default: unset)")
    p.add_argument("--panel-merge-mm", type=float, default=None, metavar="MM",
                   help="--merge-cell-mm for static objects the manifest calls panel. "
                        "The panel is the one part the gun has to reach into, so space "
                        "claimed here is the most likely to block a real weld "
                        "(default: unset)")
    #endregion
    #region ###UNREACHABLE SHELLS###
    #PROBE RADIUS PER CATEGORY
    p.add_argument("--enclosed-probe-mm", type=float, default=0, metavar="MM",
                   help="drop shells that nothing of this radius can reach from outside "
                        "the link. Assembled CAD carries every solid in the assembly, and "
                        "on a gun body most of them are motors, cabling and brackets "
                        "sealed inside a casing the robot only ever touches from outside "
                        "-- a third of the components on the sample gun. Set it to the "
                        "radius of the smallest feature that must still be able to reach "
                        "in. Like --min-shell-mm and --max-shells it removes real "
                        "material, so a shell wrongly called sealed is a collision that "
                        "will not be reported; "
                        "read --enclosed-keep-mm and --export-enclosed before trusting it. "
                        "Applies to every category at once, which is rarely what is "
                        "wanted; prefer the per-category options (default: %(default)g, i.e. off)")
    p.add_argument("--robot-enclosed-mm", type=float, default=None, metavar="MM",
                   help="--enclosed-probe-mm for the arm's own links (default: unset)")
    p.add_argument("--gun-enclosed-mm", type=float, default=40, metavar="MM",
                   help="--enclosed-probe-mm for the gun body and moving tip. This is the "
                        "geometry the filter was written for: the body is a hollow casing "
                        "packed with internals, and it is only 232 mm across its narrow "
                        "axis on the sample cell, so nothing inside it is far enough from "
                        "the surface to be culled by margin alone (default: %(default)g)")
    p.add_argument("--tooling-enclosed-mm", type=float, default=None, metavar="MM",
                   help="--enclosed-probe-mm for static objects the manifest calls "
                        "tooling. These are the largest meshes in the cell, so the "
                        "screening grid is coarsest here and the answer least precise "
                        "(default: unset)")
    p.add_argument("--panel-enclosed-mm", type=float, default=None, metavar="MM",
                   help="--enclosed-probe-mm for static objects the manifest calls panel. "
                        "A panel is a skin rather than an assembly, so there is usually "
                        "nothing sealed inside it to find (default: unset)")
    #SCREENING RESOLUTION
    p.add_argument("--enclosed-voxel-mm", type=float, default=12.0, metavar="MM",
                   help="voxel size the reachability screen runs at. It decides what "
                        "counts as a hole: a gap narrower than about this reads as closed "
                        "however the CAD tessellated it. Smaller is more faithful and "
                        "costs time and memory as its cube; on the sample gun 8 mm and "
                        "4 mm gave the same answer to within 2%% of components, at 7.6 s "
                        "against 23 s. Coarsened automatically where a mesh is too large "
                        "for the grid to fit in memory, which is reported when it happens "
                        "(default: %(default)g)")
    #SIZE BACKSTOP
    p.add_argument("--enclosed-keep-mm", type=float, default=0, metavar="MM",
                   help="never drop a shell whose bounding-box diagonal reaches this, "
                        "however sealed it looks. Something this large reading as "
                        "unreachable is more often a rasterisation the geometry defeated "
                        "than a part sealed inside a casing, and the count is reported so "
                        "the two can be told apart. 0 removes the backstop (default: %(default)g)")
    #INSPECTION
    p.add_argument("--export-enclosed", action="store_true",
                   help="write what the reachability screen discarded to "
                        "<study>/convex_cache/<link>.sealed.obj, so a probe can be looked "
                        "at rather than believed. This filter judges reachability rather "
                        "than size, and a wrong judgement loses a real collision, so look "
                        "once per new part")
    #endregion
    #WELD PROXIMITY FOR SHELL SPLIT
    p.add_argument("--shell-split-weld-prox", type=float, default=60.0, metavar="MM", #consider moving up to 100/150
                   help="only refine panel and tooling geometry within this many mm of "
                        "the gun, as the gun sits when it is at a weld; beyond it the cell "
                        "is set by --tooling-far-cell-mm and --panel-far-cell-mm. "
                        "Measured from the gun's own "
                        "surface, not from the weld point, so the C-frame's throat and "
                        "back are covered rather than a sphere around the electrodes. "
                        "Refinement runs after --max-shells, so confining it is the "
                        "cheapest way to cut shell count without losing accuracy where it "
                        "decides anything. Allow for the approach as well as the weld "
                        "itself. 0 refines everywhere (default: %(default)g)")
    #TCP PROXIMITY FOR SHELL SPLIT
    p.add_argument("--shell-split-tcp-prox", type=float, default=175.0, metavar="MM",
                   help="only refine the gun body and moving tip within this many mm of "
                        "the tool centre point. The gun and the TCP are rigid with respect "
                        "to each other, so unlike a weld this stays meaningful wherever the "
                        "arm carries them. Allow for the electrode stroke as well as the "
                        "approach, since the tip travels relative to the body. Needs "
                        "--gun-cell-mm above 0 to do anything at all. 0 refines everywhere "
                        "(default: %(default)g)")
    #HOW FAR A CELL REACHES PAST ITS OWN BOUNDS
    p.add_argument("--hull-cell-overlap", type=float, default=0.00, metavar="F",
                   help="how far past its own bounds a cell claims triangles, as a "
                        "fraction of the cell. A cell's hull ends up spanning about "
                        "1 + 2F cells, so every increment inflates every hull. Coverage "
                        "does not need it -- at 0 a triangle still lands in one cell and "
                        "that cell's hull contains it -- and the round-off argument for "
                        "it did not survive being measured: see split_by_grid. What it "
                        "does buy is duplicate hulls, a flat face on a cell boundary "
                        "being claimed whole by both sides (default: %(default)g)")
    #RE-CUT A HULL THAT REFUSES A WAYPOINT
    p.add_argument("--recut-blocking-hulls", type=boolean, nargs="?", const=True,
                   default=True, metavar="BOOL",
                   help="where a hull refuses an input waypoint, measure the blocking pair "
                        "against the raw concave meshes and, if the hulls are over-"
                        "reporting, cut that one hull finer where it stands and try the "
                        "waypoint again. A contact names the convex piece it hit, and that "
                        "piece's own triangles are in the prepared file, so this costs "
                        "about four hulls rather than the four times the hulls of the whole "
                        "link that lowering its --<category>-cell-mm would. Nothing is cut "
                        "on a hull reading alone: a pair whose raw geometry really is too "
                        "close is the study being wrong, and is reported and left "
                        "(default: %(default)s)")
    p.add_argument("--recut-attempts", type=int, default=3, metavar="N",
                   help="how many times the locators may be placed again against re-cut "
                        "geometry. Each attempt re-measures the raw meshes for the pairs "
                        "still blocking, cuts their hulls in half again and reloads the "
                        "scene, so the cost is one scene load plus a contact test per "
                        "attempt. 0 switches the retry off while leaving the measurement "
                        "and its diagnosis in place (default: %(default)d)")
    p.add_argument("--recut-floor-mm", type=float, default=2.0, metavar="MM",
                   help="stop re-cutting a hull once half its own diagonal is under this. "
                        "It bounds the hull count a refusal can cost, and below a few "
                        "millimetres there is nothing left to win: a hull that small "
                        "cannot be over-reporting by enough to refuse a pose that "
                        "--obstacle-clearance-mm would otherwise accept (default: "
                        "%(default)g)")
    #endregion
    #region ###CLEARANCE FROM THE PARTS###
    #ORDER THE COLLISION GRID IS TESTED IN
    p.add_argument("--coarse-check-stride", type=int, default=1, metavar="N",
                   help="test every Nth point of a move's collision grid first, then the "
                        "rest. It is a reordering and not a coarser check: the same states "
                        "are tested, so a move that is clear costs exactly what it did and "
                        "the resolution, the guarantee and the pricing are untouched. What "
                        "it buys is the blocked move, which the refinement passes propose "
                        "far more often than not -- a candidate cutting into a panel is "
                        "blocked over a long stretch and the sparse pass finds it in about "
                        "1/N of the tests. What it costs is a narrow blockage near the "
                        "start of a move, found later than a sequential walk would find "
                        "it, so a blocked move can cost up to 1/N more tests. 1 is the "
                        "plain sequential walk (default: %(default)d)")
    #ORDER THE TOOL-SPACE SUBDIVISION IS WALKED IN
    p.add_argument("--subdivide-coarsest-first", type=boolean, nargs="?", const=True,
                   default=False, metavar="BOOL",
                   help="double the check resolution over the whole move each pass -- "
                        "every interval of the tool-space subdivision gets its own "
                        "midpoint tested before any interval's grandchild -- instead of "
                        "refining one stretch to the floor before starting the next. "
                        "Traversal order calls this breadth first. Like "
                        "--coarse-check-stride it is a reordering and not a coarser "
                        "check: the same midpoints are tested, so a move that is clear "
                        "costs exactly what it did. What it buys is the blocked move, and "
                        "this is the half with the evidence behind it, every refusal "
                        "measured over 80 sampler solves having come from the subdivision "
                        "and none from the joint grid. Depth first can spend 64 tests "
                        "proving the opening stretch of a move clear before it looks at "
                        "the interval that is blocked. Takes true/false (yes/no, on/off, "
                        "1/0); passing the flag with no value means true "
                        "(default: %(default)s)")
    #CLEARANCE EVERYWHERE
    p.add_argument("--obstacle-clearance-mm", type=float, default=5.0, metavar="MM",
                   help="how close the robot and gun may come to the panels and tooling "
                        "before it counts as a collision. Positive keeps that much clear "
                        "air, 0 means touching collides, negative tolerates that much "
                        "overlap (default: %(default)g)")
    #CLEARANCE ON A MOVE TO OR FROM A WELD
    p.add_argument("--weld-clearance-mm", type=float, default=0.0, metavar="MM",
                   help="obstacle clearance used instead of --obstacle-clearance-mm on "
                        "any move starting or ending at a weld locator, where the gun "
                        "has to reach the panel (default: %(default)g)")
    #EARN THE WELD CLEARANCE OFF THE WELD POSES
    p.add_argument("--earned-weld-clearance", type=boolean, nargs="?", const=True,
                   default=True, metavar="BOOL",
                   help="true plans each transit at the tightest clearance its own weld "
                        "poses actually have, less --weld-clearance-slack-mm, instead of "
                        "at --weld-clearance-mm flat. --weld-shift-mm has already backed "
                        "every weld off its panel, and the pose the robot is placed at "
                        "therefore has real air around it -- measured over ten studies' "
                        "logs, 37 weld placements read 4.3 to 5.6 mm at the 5 mm shift, "
                        "median 5.2 -- but nothing read that figure, so the searches were "
                        "told the whole transit could graze a panel. This is the only "
                        "margin in force: the planners are handed it, the refinement "
                        "passes work to it and the cell's own sweep judges against it, "
                        "with nothing in Python refusing a state they were told was "
                        "legal. Clamped into [--weld-clearance-mm, "
                        "--obstacle-clearance-mm], so it only ever moves the margin "
                        "towards the cell's own and never past it, and a weld that placed "
                        "with nothing to spare leaves its transit exactly as it was. "
                        "Takes true/false (yes/no, on/off, 1/0); passing the flag with no "
                        "value means true (default: %(default)s)")
    #HOW FAR UNDER THE READING THE EARNED MARGIN SITS
    p.add_argument("--weld-clearance-slack-mm", type=float, default=1.0, metavar="MM",
                   help="how far under the measured weld-pose clearance the earned margin "
                        "sits. It is not a safety factor: the reading is taken at the "
                        "endpoints at the openings the leg is flown at, and the margin has "
                        "to leave those same poses clear of it rather than exactly on it. "
                        "0 plans at the reading itself, which puts the leg's own endpoints "
                        "on the boundary. Ignored while --earned-weld-clearance is off "
                        "(default: %(default)g)")
    #BACK THE WELD OFF THE PANEL SURFACE
    p.add_argument("--weld-shift-mm", type=float, default=-5.0, metavar="MM",
                   help="move every weld locator this far along its own z axis before "
                        "planning, backing the tool off a pose authored on the panel "
                        "surface. Negative retreats along -z (default: %(default)g)")
    #A PATH READ BACK IN CARRIES ITS OWN STAND-OFFS
    p.add_argument("--keep-stand-off-vias", dest="drop_stand_off_vias",
                   action="store_false",
                   help="plan a via that sits on a neighbouring weld's stand-off as a via, "
                        "rather than removing it. A path this program wrote and the study "
                        "read back carries each stand-off as a via beside its weld; it is "
                        "planned again on the same pose anyway, and as a via it is held to "
                        "--obstacle-clearance-mm, which a stand-off usually cannot meet. "
                        "Removed only next to a weld, with the weld's orientation, on the "
                        "line between the weld and its full --weld-shift-mm, within 0.5 mm "
                        "and 0.5 deg; never the first or last locator")
    #WHEN THE SHIFTED WELD POSE IS BLOCKED
    p.add_argument("--no-weld-shift-search", dest="weld_shift_search", action="store_false",
                   help="fail a weld whose shifted pose is blocked, rather than searching "
                        "the shorter stand-offs between it and the imported pose for the "
                        "clear one with the most clearance")
    p.add_argument("--weld-shift-scan-mm", type=float, default=0.5, metavar="MM",
                   help="spacing of that search's first scan; gaps between two blocked "
                        "stand-offs are then halved down to --weld-shift-resolution-mm "
                        "(default: %(default)g)")
    p.add_argument("--weld-shift-resolution-mm", type=float, default=0.05, metavar="MM",
                   help="finest spacing the search goes down to, both looking for a clear "
                        "stand-off and refining one. A clear window narrower than the "
                        "final spacing can be missed (default: %(default)g)")
    #WHEN THE WELD'S GUN OPENING IS MISSING OR UNREACHABLE
    p.add_argument("--no-weld-opening-search", dest="weld_opening_search",
                   action="store_false",
                   help="fail a weld that declares no gun opening, or whose declared one "
                        "places the robot nowhere, rather than sweeping the gun's travel "
                        "for the reachable opening with the most clearance. The declared "
                        "opening is still tried first either way, at every stand-off, so "
                        "this only governs what happens once it has failed everywhere")
    p.add_argument("--weld-opening-scan-mm", type=float, default=10.0, metavar="MM",
                   help="spacing of that sweep's first scan across the gun's travel; gaps "
                        "between two blocked openings are then halved down to "
                        "--weld-opening-resolution-mm (default: %(default)g)")
    p.add_argument("--weld-opening-resolution-mm", type=float, default=1.0, metavar="MM",
                   help="finest opening spacing the sweep goes down to. Where no opening "
                        "works at the chosen stand-off the two are then searched together "
                        "on the --weld-opening-scan-mm grid, which costs one stand-off "
                        "sweep per opening (default: %(default)g)")
    #endregion
    #region ###CLEARANCE PENALTY###
    #DISABLE CLEARANCE PENALTY
    p.add_argument("--no-clearance-penalty", dest="clearance_penalty",
                   action="store_false",
                   help="do not penalise routes that run close to the panels and "
                        "tooling; only hard collisions are avoided")
    #HOW THE PENALTY IS SPREAD OVER A MOVE
    p.add_argument("--whole-move-penalty", type=boolean, nargs="?", const=True,
                   default=False, metavar="BOOL",
                   help="true charges every move at the penalty of its worst state -- the "
                        "smallest clearance anywhere along it -- instead of charging each "
                        "sub-step at the worse of its own two ends. A move that dips "
                        "towards a panel once is then priced as though it ran that close "
                        "throughout, so the passes cannot buy a fast route with a brief "
                        "graze. Applies to whichever penalty curve is in force. Note this "
                        "makes the cost depend on where the waypoints are, since a move is "
                        "what gets charged: splitting one move at the edge of a tight "
                        "region lets the clear half escape the tight half's factor. Takes "
                        "true/false (yes/no, on/off, 1/0); passing the flag with no value "
                        "means true (default: %(default)s)")
    #PENALTY CURVE START
    p.add_argument("--clearance-penalty-max-mm", type=float, default=100.0, metavar="MM",
                   help="clearance at and above which there is no penalty; the curve "
                        "starts here (default: %(default)g)")
    #PENALTY CURVE PEAK
    p.add_argument("--clearance-penalty-min-mm", type=float, default=0.0, metavar="MM",
                   help="clearance at and below which the penalty is at its peak "
                        "(default: %(default)g)")
    #PENALTY PEAK STRENGTH
    p.add_argument("--clearance-penalty-multiplier", type=float, default=8.0,
                   metavar="N",
                   help="peak penalty: a second spent at the minimum clearance costs as "
                        "much as N seconds in open space (default: %(default)g)")
    #PENALTY CURVE SHAPE
    p.add_argument("--clearance-penalty-exponent", type=float, default=5.0, metavar="Y",
                   help="shape of the climb between --clearance-penalty-max-mm and "
                        "--clearance-penalty-min-mm, as x^Y on the span between them. "
                        "Both ends are fixed whatever this is, so the peak penalty does "
                        "not move; Y only decides where along the span the curve can tell "
                        "one clearance from another. Above 1 spends that resolution near "
                        "the minimum, which is what a wide maximum needs if very close is "
                        "not to cost about the same as close; below 1 spends it at the "
                        "open end instead. Must be above 0 (default: %(default)g)")
    #PENALTY QUERY RANGE
    p.add_argument("--clearance-penalty-cutoff-mm", type=float, default=0.0, metavar="MM",
                   help="ignore clearances beyond this, so the proximity query looks no "
                        "further and planning runs faster. Truncates the shallow end of "
                        "the curve without reshaping the rest, so the penalty steps "
                        "abruptly at this distance; 0 uses the maximum (default: %(default)g)")
    #endregion
    #region ###STEPPED CLEARANCE PENALTY###
    #USE THE STEPPED CURVE INSTEAD
    p.add_argument("--stepped-penalty", type=boolean, nargs="?", const=True,
                   default=True, metavar="BOOL",
                   help="true uses the stepped exponential penalty curve instead of the "
                        "power curve above. Every --clearance-penalty-* option is ignored "
                        "when it is on, apart from --no-clearance-penalty, which still "
                        "turns all penalties off. Takes true/false (yes/no, on/off, 1/0); "
                        "passing the flag with no value means true (default: %(default)s)")
    #STRENGTH AT TOUCHING
    p.add_argument("--stepped-penalty-multiplier", type=float, default=200.0, metavar="N", #try 200
                   help="penalty at zero clearance: a second spent touching costs as much "
                        "as N seconds in open space (default: %(default)g)")
    #WHERE THE PENALTY IS SPENT
    p.add_argument("--stepped-penalty-zero-mm", type=float, default=10.0, metavar="MM", #try 10
                   help="clearance at which the penalty reaches 1x and stops mattering. "
                        "Also how far the proximity query has to see, so lowering it "
                        "speeds planning up (default: %(default)g)")
    #STEP LENGTH
    p.add_argument("--stepped-penalty-step-mm", type=float, default=2, metavar="MM", #try 2
                   help="how much extra clearance counts as one step of falloff "
                        "(default: %(default)g)")
    #STEP FACTOR
    p.add_argument("--stepped-penalty-step-factor", type=float, default=0.2, metavar="F", #try 0.2
                   help="what one step multiplies the penalty by: 0.2 means each "
                        "--stepped-penalty-step-mm of extra clearance costs 20%% of what "
                        "the step before it did. Must be between 0 and 1; smaller falls "
                        "off faster and so concentrates the penalty near the part. Holds "
                        "of the curve's exponential term rather than of the multiplier "
                        "exactly, since a quantity scaled by a constant factor per step "
                        "never reaches zero (default: %(default)g)")
    #endregion
    #region ###VELOCITY PROFILE###
    #JOINT VELOCITY LIMITS
    p.add_argument("--joint-max-velocity", metavar="V1,V2,...",
                   help="per-joint velocity limits in rad/s, comma separated in joint "
                        "order; a single value applies to every joint "
                        "(default: 2pi/3 for j1-j5, 11pi/9 for j6)")
    #JOINT ACCELERATION LIMITS
    p.add_argument("--joint-max-acceleration", metavar="A1,A2,...",
                   help="per-joint acceleration limits in rad/s^2, comma separated in "
                        "joint order; a single value applies to every joint "
                        "(default: 2.5 for j1-j5, 11 for j6)")
    #TOOL SPEED CAP ON LINEAR MOVES
    p.add_argument("--linear-speed-mm-s", type=float, default=250.0,
                   help="commanded tool speed cap on linear moves; the joint limits still "
                        "govern whenever they are slower (default: %(default)g)")
    #HOW MUCH A STOP COSTS THE OPTIMISER
    p.add_argument("--stop-time-weight", type=float, default=1, metavar="W",
                   help="how heavily a stop is charged in the time the planner scores "
                        "routes by, and nowhere else: the exported timing is the real "
                        "one. Every waypoint is a full stop, so deleting one nearly "
                        "always scores quicker, and the clearance penalty has only that "
                        "saving to outweigh when a waypoint holds the route off the "
                        "parts. Where the moves are too short to reach full speed, "
                        "splitting one into n equal moves really costs sqrt(n) times as "
                        "long; it scores sqrt(n)**W, the same at every distance. So 1 is "
                        "the real timing, below 1 lets waypoints that buy clearance "
                        "survive simplify and polish more often, 0 charges nothing for "
                        "stopping, and 2 scores every such move alike. Moves long enough "
                        "to cruise score their real time. Cruise-only scoring (shortcut "
                        "on the dense path, ranking raw solver routes) has no stops and "
                        "is unaffected; 0 to 2 (default: %(default)g)")
    #endregion
    #region ###OUTPUT AND DEBUGGING###
    #WRITE THE PRE-OPTIMISATION PATH TOO
    p.add_argument("--unrefined-output", action="store_true",
                   help="also write waypoints-unrefined.json, holding each transit as the "
                        "sampling planner returned it, before shortcutting and waypoint "
                        "reduction. Same schema as waypoints.json, for comparing what the "
                        "optimisation passes actually changed (default: off)")
    #ASK WHAT OCCUPIES A PARTICULAR POINT
    p.add_argument("--probe-point", metavar="LOCATOR:X,Y,Z",
                   help="name the collision hulls containing a point and report how far "
                        "the nearest real material is, then stop. The point is given in a "
                        "locator's own frame -- 'weld_7:-39.8,,-82.1', with an empty axis "
                        "meaning zero -- or as a bare 'x,y,z' in world coordinates. Use it "
                        "when the planner reports something solid that the input model "
                        "says is empty: a hull containing the point with no material near "
                        "it is a hull bridging a void, and the decomposition settings that "
                        "produced it are printed alongside (default: off)")
    #WRITE THE HULLS THE PLANNER SEES
    #WHAT A FAILED SEGMENT LEAVES BEHIND TO LOOK AT
    p.add_argument("--treeview", type=boolean, nargs="?", const=True, default=True,
                   metavar="BOOL",
                   help="write a failed segment's search into the study directory, "
                        "beside the manifest it was read from, as something that can be "
                        "opened and looked at: the cell as the "
                        "planner collided against it, the trees the segment built -- the "
                        "Cartesian tree's and the joint tree's, each labelled with which "
                        "it was -- and the robot wherever a node is clicked. "
                        "Three files per failure -- a page, its data, and the viewer "
                        "itself, shared -- and the page opens on a double click with no "
                        "server and nothing to install. Written whatever the segment "
                        "failed on: where no tree was built -- a locator that never "
                        "placed, the clock out before a search began, or OMPL in the "
                        "sampling slot with no band in force -- what lands there is the "
                        "cell, the "
                        "straight chord between the endpoints and the reason "
                        "(default: %(default)s)")
    p.add_argument("--treeview-all", type=boolean, nargs="?", const=True, default=False,
                   metavar="BOOL",
                   help="write the --treeview files for every segment, including one whose "
                        "search succeeded, rather than only for a segment that failed. "
                        "Every tree search the segment made is kept unless "
                        "--treeview-searches says otherwise, so the files can be large and "
                        "the trees take memory while the segment is planned. The view of "
                        "a segment that succeeded is written when its search ends, before "
                        "the shortcut and polish, which run later and are not in it. "
                        "Turns the view on even under --treeview false "
                        "(default: %(default)s)")
    p.add_argument("--treeview-searches", type=int, default=0, metavar="N",
                   help="how many of a segment's tree searches the view keeps. "
                        "A segment runs a tree many times -- successive "
                        "seeds, one per gun opening, again in phase two, again per half "
                        "of a detour -- and they fail in different places, so which "
                        "opening got furthest is a question about the set rather than "
                        "about any one of them. All of them go in the one file and the "
                        "viewer filters them per search. The limit is there for memory: "
                        "a kept search's nodes stay alive until the segment ends, and "
                        "every segment pays that whether or not it fails. Past the limit "
                        "the smallest kept search makes way for a bigger one, so what is "
                        "lost is the searches that died early -- raise it to see those. "
                        "No kind of search is lost whole: a segment runs the Cartesian "
                        "tree and, under --joint-tree, the joint tree, both go in the one "
                        "file, and the limit may not evict the last pair of either, so a "
                        "search that ran is never missing from the view. "
                        "0 keeps every search offered (default: %(default)s)")
    p.add_argument("--treeview-max-poses", type=int, default=1500, metavar="N",
                   help="how many of a tree's nodes get the robot's pose baked into the "
                        "failure view. A pose is every moving link's position and "
                        "orientation and it is most of the file's size, so a search that "
                        "explored tens of thousands of nodes would otherwise write tens of "
                        "megabytes. Every node is still drawn and every edge still joins "
                        "them, so the shape of the search is whole; the nodes past this "
                        "are simply not clickable, and they are chosen evenly over the "
                        "search rather than taking the first N, so what is clickable is "
                        "spread over everything it reached. 0 bakes all of them "
                        "(default: %(default)g)")
    p.add_argument("--export-collision-geometry", action="store_true",
                   help="write the convex geometry the planner actually collides against "
                        "to <directory>/collision_geometry, one OBJ per link with each "
                        "convex piece as its own o group, in world coordinates and the "
                        "manifest's units so it overlays the source meshes. The "
                        "convex_cache files are the input to the decomposition and still "
                        "hold the original concave triangles, so they cannot show where a "
                        "hull bridges a recess; these can. Also writes a blocked_*.obj "
                        "for every locator the robot cannot be placed at, holding just "
                        "the two links that blocked it, at the pose that was rejected "
                        "(default: off)")
    #SUPPRESS THE RUN LOG
    p.add_argument("--quiet", action="store_true", help="only print the final summary")
    #WRITE THE RUN LOG TO A FILE
    p.add_argument("--write-log", type=boolean, nargs="?", const=True, default=True,
                   metavar="BOOL",
                   help=f"also write everything printed to <directory>/{LOG_NAME}, "
                        f"and each planned route's waypoints before refinement and after "
                        f"each refinement stage to <directory>/{STAGES_NAME}, replacing "
                        f"the previous run's; false prints to the console only "
                        f"(default: %(default)s)")
    return p
    #endregion

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    directory = os.path.abspath(args.directory)
    if not os.path.isdir(directory):
        print(f"error: not a directory: {directory}", file=sys.stderr)
        return 2
    if not args.write_log:
        return _run(args, directory)

    # Line buffered so a run that is killed partway, as an hours-long one may be, leaves
    # everything up to that point on disk.
    from weldpath import stagetrace     # plain Python: needs no Tesseract bindings
    with open(os.path.join(directory, LOG_NAME), "w", encoding="utf-8", buffering=1) as fh, \
            open(os.path.join(directory, STAGES_NAME), "w", encoding="utf-8") as stages:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(stdout, fh), _Tee(stderr, fh)
        stagetrace.start(stages)
        try:
            return _run(args, directory)
        except BaseException:
            # The interpreter prints the traceback once main has let go of it, by which point
            # the streams are restored and the file closed, so it is written here as well.
            fh.write(traceback.format_exc())
            raise
        finally:
            stagetrace.stop()
            sys.stdout, sys.stderr = stdout, stderr


def _run(args: argparse.Namespace, directory: str) -> int:
    log = (lambda *a, **k: None) if args.quiet else print

    # Imported here so that --help works without the Tesseract bindings present.
    from weldpath import cell as cell_mod
    from weldpath import manifest as manifest_mod
    from weldpath import parallel
    from weldpath import output as output_mod
    from weldpath.penalty import ClearancePenalty, GunPreference, SteppedPenalty
    from weldpath import profile as profile_mod
    from weldpath.cartesian import CartesianBudget
    from weldpath.jointtree import JointBudget
    from weldpath.planning import OmplBudget, Relocation
    from weldpath.toolpath import ToolpathPlanner

    t0 = time.time()
    try:
        man = manifest_mod.load(directory)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    log(f"loaded manifest: {len(man.locators)} locators, "
        f"{len(man.static_objects)} static objects, units={man.units}")

    if args.drop_stand_off_vias:
        dropped = manifest_mod.drop_stand_off_vias(man, args.weld_shift_mm)
        if dropped:
            log(f"removed {len(dropped)} via{'' if len(dropped) == 1 else 's'} standing on a "
                f"weld's stand-off, which is planned again from --weld-shift-mm "
                f"(--keep-stand-off-vias keeps them):")
            for via, weld, along in dropped:
                log(f"  '{via}': {along:+.2f} mm along the z of weld '{weld}'")
    moved = manifest_mod.shift_weld_locators(man, args.weld_shift_mm)
    if moved:
        log(f"shifted {moved} weld locators by {args.weld_shift_mm:+g} mm along their "
            f"own z axis")
    if not man.locators:
        print("error: manifest defines no locators, nothing to plan", file=sys.stderr)
        return 1

    n = len(man.robot_joint_names)
    try:
        dynamics = profile_mod.JointDynamics(
            profile_mod.parse_limits(args.joint_max_velocity, n,
                                     profile_mod.default_velocity(n),
                                     "--joint-max-velocity"),
            profile_mod.parse_limits(args.joint_max_acceleration, n,
                                     profile_mod.default_acceleration(n),
                                     "--joint-max-acceleration"))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not 0.0 <= args.stop_time_weight <= 2.0:
        print("error: --stop-time-weight must be between 0 and 2", file=sys.stderr)
        return 2
    if args.linear_introduce_mm < 0.0:
        print("error: --linear-introduce-mm cannot be negative", file=sys.stderr)
        return 2
    if args.linear_reorient_deg < 0.0:
        print("error: --linear-reorient-deg cannot be negative", file=sys.stderr)
        return 2
    if args.segment_minutes < 0.0:
        print("error: --segment-minutes cannot be negative", file=sys.stderr)
        return 2
    if args.min_gun_openings < 1:
        print("error: --min-gun-openings must be at least 1: a transit is planned at "
              "one gun opening or another", file=sys.stderr)
        return 2
    if args.extra_gun_openings < 0:
        print("error: --extra-gun-openings cannot be negative", file=sys.stderr)
        return 2
    if args.cartesian_gun_openings < 1:
        print("error: --cartesian-gun-openings must be at least 1: the tree plans at one "
              "gun opening or another", file=sys.stderr)
        return 2
    if args.cartesian_wide_box_mm < 0.0:
        # Refused rather than read as 0.  A negative figure draws the box *inside* the
        # fixture, which is either an inverted box or one holding nothing reachable, and
        # the escalation would quietly treat it as switched off -- the same number meaning
        # two things.
        print("error: --cartesian-wide-box-mm cannot be negative: it is how far clear of "
              "the panels and tooling the box stands, and 0 is how to leave it out",
              file=sys.stderr)
        return 2
    if args.gun_opening_weight < 1.0:
        print("error: --gun-opening-weight must be at least 1: below 1 it would pay a "
              "route to hold the gun open", file=sys.stderr)
        return 2
    if args.retune_gun_openings < 0:
        print("error: --retune-gun-openings cannot be negative", file=sys.stderr)
        return 2
    if args.fallback_poses < 0:
        print("error: --fallback-poses cannot be negative", file=sys.stderr)
        return 2
    if args.treeview_max_poses < 0:
        print("error: --treeview-max-poses cannot be negative", file=sys.stderr)
        return 2
    if args.treeview_searches < 0:
        print("error: --treeview-searches cannot be negative", file=sys.stderr)
        return 2
    if args.direct_clearance_mm < 0.0:
        print("error: --direct-clearance-mm cannot be negative", file=sys.stderr)
        return 2
    if args.finish_attempts < 1:
        # Not "cannot be negative": 0 would mean a transit that searches and then finishes
        # nothing, so the floor is the attempt the transit has always made.
        print("error: --finish-attempts must be at least 1", file=sys.stderr)
        return 2
    if args.weld_opening_scan_mm <= 0.0:
        print("error: --weld-opening-scan-mm must be above 0", file=sys.stderr)
        return 2
    if args.weld_opening_resolution_mm <= 0.0:
        print("error: --weld-opening-resolution-mm must be above 0", file=sys.stderr)
        return 2
    if args.weld_opening_resolution_mm > args.weld_opening_scan_mm:
        print("error: --weld-opening-resolution-mm cannot exceed --weld-opening-scan-mm: "
              "the sweep refines the first scan, it does not coarsen it", file=sys.stderr)
        return 2

    try:
        if args.stepped_penalty:
            penalty = SteppedPenalty(
                multiplier=args.stepped_penalty_multiplier,
                zero_mm=args.stepped_penalty_zero_mm,
                step_mm=args.stepped_penalty_step_mm,
                step_factor=args.stepped_penalty_step_factor,
                enabled=args.clearance_penalty,
                whole_move=args.whole_move_penalty)
        else:
            penalty = ClearancePenalty(
                max_mm=args.clearance_penalty_max_mm,
                min_mm=args.clearance_penalty_min_mm,
                multiplier=args.clearance_penalty_multiplier,
                cutoff_mm=args.clearance_penalty_cutoff_mm,
                exponent=args.clearance_penalty_exponent,
                enabled=args.clearance_penalty,
                whole_move=args.whole_move_penalty)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    log(penalty.describe())
    gun = GunPreference(args.gun_opening_weight)
    log(gun.describe())

    def by_category(option: str) -> dict[str, float | None]:
        """``--<category>-<option>`` for every hull category, e.g. ``--gun-cell-mm``."""
        return {c: getattr(args, f"{c}_{option}")
                for c in ("robot", "gun", "tooling", "panel")}

    # Settled before the build rather than assigned to the cell afterwards: the scene
    # can be rebuilt mid-run to answer a hull that refuses a waypoint, and a setting
    # applied after the fact is one that rebuild would drop.
    import math
    stop_band_rad = (math.radians(args.j5_stop_band_deg)
                     if args.j5_stop_band and args.j5_stop_band_deg > 0.0 else 0.0)

    if args.split_panel_bends and args.panel_bend_mm <= 0:
        print("error: --panel-bend-mm must be above 0; use --split-panel-bends false to "
              "switch bend splitting off", file=sys.stderr)
        return 2

    try:
        cell = cell_mod.build(man, log=log, min_shell_mm=args.min_shell_mm,
                              max_shells=args.max_shells,
                              hull_cell_mm=args.hull_cell_mm,
                              hull_fill=args.hull_fill,
                              hull_per_category=by_category("cell_mm"),
                              weld_proximity_mm=args.shell_split_weld_prox,
                              tcp_proximity_mm=args.shell_split_tcp_prox,
                              far_cell_mm=args.far_cell_mm,
                              far_per_category=by_category("far_cell_mm"),
                              hull_overlap=args.hull_cell_overlap,
                              merge_cell_mm=args.merge_cell_mm,
                              merge_per_category=by_category("merge_mm"),
                              enclosed_per_category=by_category("enclosed_mm"),
                              enclosed_probe_mm=args.enclosed_probe_mm,
                              enclosed_voxel_mm=args.enclosed_voxel_mm,
                              enclosed_keep_mm=args.enclosed_keep_mm,
                              enclosed_dump=args.export_enclosed,
                              panel_bend_mm=(args.panel_bend_mm if args.split_panel_bends
                                             else 0.0),
                              obstacle_clearance_mm=args.obstacle_clearance_mm,
                              tcp_check_mm=args.check_step_mm,
                              coarse_check_stride=args.coarse_check_stride,
                              subdivide_coarsest_first=args.subdivide_coarsest_first,
                              export_dir=(directory if args.export_collision_geometry
                                          else None),
                              penalty=penalty, dynamics=dynamics,
                              stop_time_weight=args.stop_time_weight,
                              stop_band_rad=stop_band_rad)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.stop_time_weight != 1.0:
        log(f"route scoring charges stops at weight {args.stop_time_weight:g}: splitting a "
            f"short move in two scores {2 ** (args.stop_time_weight / 2):.3f}x the whole, "
            f"against 1.414x real; the exported timing is the real one")

    if args.probe_point:
        # Instead of planning: this is asked when a specific pose is already known to be
        # blocked, and the answer does not depend on the toolpath.  The export, if one was
        # asked for, has already happened inside build().
        from weldpath import probe
        # It reads the environment's own state, and collision checking no longer moves
        # that -- so the pose it reports at is said here rather than being whatever the
        # build happened to leave behind, which is what it used to be.
        cell.sync_env(man.start_q(cell.joint_names))
        probe.report(cell.env, man, args.probe_point, log=print)
        return 0

    threads = parallel.configure(args.workers)
    if threads > 1:
        log(f"planning on {threads} threads: search and refinement attempts run at once, "
            f"and each holds its own collision managers and caches")
    else:
        log("planning:")
    planner = ToolpathPlanner(
        cell, man,
        ompl=OmplBudget(phase_one_runs=args.phase_one_runs,
                        phase_one_seconds=args.phase_one_solve_seconds,
                        phase_one_samples=max(args.phase_one_samples, 0),
                        phase_two_max_runs=args.phase_two_max_runs,
                        phase_two_seconds=args.phase_two_solve_seconds,
                        phase_two_samples=max(args.phase_two_samples, 0)),
        cartesian=CartesianBudget(seconds=args.cartesian_solve_seconds,
                                  samples=max(args.cartesian_solve_samples, 0),
                                  process_seconds=args.cartesian_process_seconds,
                                  gun_openings=args.cartesian_gun_openings,
                                  extend_mm=args.cartesian_extend_mm,
                                  margin_mm=args.cartesian_margin_mm,
                                  wide_box_mm=args.cartesian_wide_box_mm,
                                  tilt_deg=args.cartesian_tilt_deg,
                                  min_step_mm=max(args.cartesian_min_step_mm, 0.0),
                                  candidates=max(args.cartesian_candidates, 1),
                                  candidate_spacing_mm=max(
                                      args.cartesian_candidate_spacing_mm, 0.0),
                                  recut=args.cartesian_recut),
        # ``None`` when --joint-tree is false, which is what ``_Sampler`` reads to decide
        # whether to call OMPL at all -- so the flag being off leaves that path byte for
        # byte as it was rather than routing through a branch that happens to pick OMPL.
        joint=(JointBudget(extend_rad=args.joint_tree_extend_rad,
                           margin_rad=(args.joint_tree_margin_rad
                                       if args.joint_tree_margin_rad > 0.0 else None),
                           j2_bias=args.joint_tree_j2_bias,
                           direction_share=min(max(args.joint_tree_direction_share, 0.0),
                                               1.0),
                           min_step_rad=math.radians(max(args.joint_tree_min_step_deg,
                                                         0.0)),
                           candidates=max(args.joint_tree_candidates, 1),
                           candidate_spacing_rad=max(
                               args.joint_tree_candidate_spacing_rad, 0.0))
               if args.joint_tree else None),
        fallback_runs=args.fallback_runs,
        segment_seconds=args.segment_minutes * 60.0,
        fallback_mm=args.fallback_distance_mm,
        fallback_step_mm=args.fallback_step_mm,
        fallback_poses=args.fallback_poses,
        main_openings=args.min_gun_openings,
        extra_openings=args.extra_gun_openings,
        opening_round_mm=args.gun_opening_round_mm,
        gun=gun, retune_openings=args.retune_gun_openings,
        stand_off=args.tip_standoff,
        recut_hulls=args.recut_blocking_hulls,
        recut_attempts=args.recut_attempts,
        recut_floor_mm=args.recut_floor_mm,
        refine_attempts=args.refine_attempts,
        treeview=args.treeview, treeview_max_poses=args.treeview_max_poses,
        treeview_searches=args.treeview_searches,
        treeview_all=args.treeview_all,
        relocate=Relocation(min_attempts=args.polish_min_attempts,
                            min_mm=args.relocate_min_mm, max_mm=args.relocate_max_mm,
                            exponent=args.relocate_exponent,
                            shortcut_attempts=max(args.shortcut_attempts, 0),
                            polish_attempts=max(args.polish_attempts, 0)),
        segment_length=args.segment_length_rad,
        continuous_check=args.ompl_continuous_check,
        check_step_deg=args.check_step_deg,
        shortcut_seconds=args.shortcut_seconds if args.shortcut else 0.0,
        polish_seconds=args.polish_seconds if args.shortcut else 0.0,
        near_panel_mm=args.near_panel_mm if args.near_panel_linear else 0.0,
        linear_speed_mm_s=args.linear_speed_mm_s,
        linear_crossing_penalty_s=args.linear_crossing_penalty_s,
        linear_introduce_mm=args.linear_introduce_mm,
        linear_reorient_deg=args.linear_reorient_deg,
        direct_clearance_mm=args.direct_clearance_mm,
        finish_attempts=args.finish_attempts,
        weld_clearance_mm=args.weld_clearance_mm,
        earned_weld_clearance=args.earned_weld_clearance,
        weld_clearance_slack_mm=args.weld_clearance_slack_mm,
        stand_off_search=args.weld_shift_search,
        stand_off_scan_mm=args.weld_shift_scan_mm,
        stand_off_resolution_mm=args.weld_shift_resolution_mm,
        opening_search=args.weld_opening_search,
        opening_scan_mm=args.weld_opening_scan_mm,
        opening_resolution_mm=args.weld_opening_resolution_mm,
        export_dir=directory if args.export_collision_geometry else None,
        keep_unrefined=args.unrefined_output,
        log=log)
    segments = planner.run()

    timing = output_mod.Timing(dynamics, args.linear_speed_mm_s)
    document = output_mod.build_document(cell, man, segments, timing)

    for problem in output_mod.check_endpoints(document, man, flexible=planner.flexible):
        print(f"warning: {problem}", file=sys.stderr)
    for problem in output_mod.check_stop_band(document, cell):
        print(f"warning: {problem}", file=sys.stderr)

    if args.unrefined_output:
        raw = output_mod.build_document(cell, man, segments, timing, unrefined=True)
        log(f"wrote {output_mod.write(directory, raw, output_mod.UNREFINED_NAME)}")

    path = output_mod.write(directory, document)
    print(output_mod.summarise(document, segments))
    print(f"wrote {path} in {time.time() - t0:.1f}s")
    return 0 if all(not s.error for s in segments) else 1


if __name__ == "__main__":
    raise SystemExit(main())
