# weldpath

Generates a FANUC weld path from a Tesseract study directory.

```bash
python main.py "C:/Users/christopherf/Documents/TestFiles/Test Studies/Tesseract"
```

Reads `<directory>/manifest.json`, plans motion through the manifest's locators, and
writes `<directory>/waypoints.json`. Filenames are fixed.

## Layout

| Path | Purpose |
| --- | --- |
| `<dir>/manifest.json` | input: kinematics, geometry, locators, start state |
| `<dir>/meshes/*.obj` | input: geometry referenced by the manifest |
| `<dir>/waypoints.json` | **output** |
| `<dir>/waypoints-unrefined.json` | output, only with `--unrefined-output`: the same motion before shortcutting and reduction |
| `<dir>/weldpath-log.txt` | output, unless `--write-log false`: everything the run printed, replaced each run |
| `<dir>/weldpath-stages.txt` | output, unless `--write-log false`: each refined route's waypoints at every refinement stage |
| `<dir>/<segment>.treeview.html`, `<segment>.treedata.js`, `weldpath-treeview.js` | output, with `--treeview` (on by default) for a segment that failed, or with `--treeview-all` for every segment: the search view |
| `<dir>/convex_cache/` | generated: shells for the convex decomposition, reused between runs |
| `<dir>/generated/` | generated: the URDF/SRDF and plugin configs actually loaded |
| `<dir>/collision_geometry/` | generated, only with `--export-collision-geometry`: the convex geometry actually collided against, plus a `blocked_*.obj` per unplaceable locator |

The generated directories are safe to delete; they are rebuilt on the next run.

## How it works

1. **Scene build** (`scene.py`). The manifest describes everything in world coordinates
   at one captured configuration, so each link's frame origin is the anchor of the joint
   that creates it, each joint origin is a difference of anchors, and each mesh origin is
   the negation of the link's frame origin. Forward kinematics at the captured
   configuration reproduces the manifest's TCP pose to sub-micron accuracy, which is the
   check that this convention is right.
2. **Collision geometry** (`meshprep.py`). Meshes are convex-decomposed and cached.
3. **Collision matrix** (`cell.py`). Adjacent pairs are disabled, as are two groups that
   can never be informative: the arm against itself, and the gun against the wrist it is
   bolted to — the attachment link, the link before it, and the link driven by joint 3,
   which the arm folds the gun back against in ordinary poses. Any other pair that reads as in contact in the start pose is re-measured
   against the raw concave meshes: a pair that merely grazes keeps its collision check
   under a corrected margin, and only a genuine overlap is disabled. Both outcomes are
   reported in the run log. The same measurement is then made at **every input waypoint**,
   at each gun opening it could be reached at, because the gap between what the hulls read
   and what the CAD reads belongs to the pose rather than to the pair: the gun is only
   refined near the TCP, so a contact at its far end is measured against very coarse hulls.
   A pair is loosened until it clears at each waypoint the raw geometry says is clear, and
   never tightened. Contact between the robot or gun and the panels or tooling is
   never waived this way -- a study that starts inside the parts is rejected with the
   offending pairs and their overlaps.
4. **Planning** (`planning.py`, `cartesian.py`, `toolpath.py`, `fallback/`). Each transit
   is solved whole. A direct joint move is taken where one is clear; otherwise two
   searches run and the cheaper of everything they find ships -- the sampling planner
   (`weldpath.jointtree` by default, OMPL with `--joint-tree false`), keeping the best of
   several runs, and a Cartesian-space tree whose edges are straight tool moves (only
   while the near-panel band is on). Where that finds nothing, the transit is retried as
   a detour: `w1 -> f1 -> f2 -> w2`, through one fallback pose per end, searched for that
   transit. The gun opening is chosen by the search rather than ahead of it: phase
   one's runs are dealt round several openings and the cheapest solution of the whole set
   ships, with a reserve of further openings held back from them for the detour. All of
   them are tried directly before any fallback pose is. Each run is made with the gun tip where it
   would hold it. Once every segment has been searched, each route is improved -- the
   segments' refinements running at once across `--workers` threads --
   under a **time** metric — the same bang-bang joint dynamics the output is scheduled with,
   penalised for running close to the parts — by cutting detours, dropping waypoints that
   are not worth stopping at and relocating the rest. Whether each move is flown `LIN` or
   `PTP` is read from where its two ends sit, not from which solver found it; see
   [Linear motion near the parts](#linear-motion-near-the-parts).
5. **Output** (`output.py`).

## Why the geometry is preprocessed

Three findings from the supplied study drive the design, and all three are things that
make the difference between planning working and not working at all:

* **The collision margin has to be negative — but only between the robot's own links.**
  `planning.contact_ok_distance_mm` is a tolerance for contact, not a clearance
  requirement. The gun rests against the robot base in the start pose, so with
  Tesseract's default zero margin the start state is invalid and every planner fails
  instantly — exactly the `freespace transit failed (FreespacePipeline + OMPLPipeline)` in
  the study's original `waypoints.json`. That tolerance exists to absorb error in
  approximating a link's *own* geometry, which is a self-collision concern, so it is
  applied only to link-against-link pairs. Against the panels and tooling the margin is
  `--obstacle-clearance-mm` instead, which defaults to 5 mm of clear air; 0 would mean
  the robot either clears the part or hits it. Both figures are printed at load. That
  tolerance is spent against the *raw* geometry: the hulls over-read contact on the gun's
  coarser regions, so a pair that trips is re-measured before it is believed — at the start
  pose and at every input waypoint, as the collision-matrix step above describes.
* **Raw meshes are far too slow.** Checking the CAD meshes as concave geometry costs
  ~708 ms per discrete collision check, so the sampling planner exhausts its time budget
  having explored almost nothing. Convex geometry costs 1–2 ms.
* **One convex hull per link is wrong.** The weld gun is C-shaped; a single hull fills
  the throat the panel has to sit in, so every weld would report a collision. The OBJs
  are flat triangle soups, but they are assemblies — the gun is 948 disconnected shells,
  each panel over 120. Splitting on connected components and writing each shell as its
  own `o` group makes Tesseract build one convex hull per shell, keeping the throat open.

`convex_cache` holds the *input* to that step, not its output. Each file groups the
shells as `o shell_NNNNN`, and each group still carries the original concave triangles;
Tesseract computes the hulls itself at load, because the URDF tags every prepared mesh
`tesseract:make_convex="true"`. Opening a cache file therefore shows faithful CAD and says
nothing about how coarse the collision model is. To see that, run with
`--export-collision-geometry`, which reads the hull vertices back out of the loaded
environment and writes them to `<dir>/collision_geometry/`, one OBJ per link with each
convex piece as its own `o` group, in world coordinates and the manifest's units so they
drop straight on top of the source meshes in a viewer. That is the geometry Bullet tests,
so a bridged throat or a filled recess is visible there and nowhere else.

The same flag also turns the "cannot place the robot at locator" failure into something
you can look at. When a locator's pose is reachable but rejected by the collision check,
the two links that blocked it are written to `blocked_<locator>_at_<opening>mm.obj` — just
those two, at the joint state that was rejected, each link's pieces grouped under its own
name. The log already names the pair, its depth and where the closest approach sits in the
TCP's frame; the file is the same event with the geometry attached, which is usually the
faster way to tell a real interference from a hull bridging a recess.

### Asking what occupies a point

Opening the exported geometry tells you a shape is there. It does not tell you *which*
shape, which shell it came from, or whether the CAD agrees. `--probe-point` answers all
three and then stops, without planning:

```bash
python main.py <dir> --probe-point "73050-01-R_2t:-39.8,,-82.1"
```

The point is given in a locator's own frame, because that is how the discrepancy is seen —
the robot is jumped to a weld and something is in the way a fixed distance along the tool's
axes. An empty axis means zero, so a two-axis offset does not have to be padded by hand and
land in the wrong slot. A bare `x,y,z` is world coordinates.

It reports the convex pieces containing the point and how deep inside each it sits, the
distance from the point to the nearest triangle of the **source** mesh, and what the
decomposition did to the links implicated — shells kept, shells refined, the cell and fill
gate used. The comparison is the whole point: a hull containing a point that has no real
material within tens of millimetres is a hull bridging a void, and that is called out
explicitly. So is a link where nothing was refined at all, which is the usual reason.

Distances to the source mesh are exact point-to-triangle, not point-to-vertex: a coarsely
tessellated fixture has triangles far larger than the gap being measured, and the nearest
vertex of one can be a long way from its nearest point. Every triangle gets a cheap
bounding-box lower bound first and only the closest few hundred are measured properly.

The surface is rebuilt by hulling those vertices rather than by reading the face lists that
come with them, which are not usable: on a 39-vertex hull the faces name 36 vertices apiece
and those vertices sit up to a metre off the plane of their own face. Since the points are
already a hull's vertices, hulling them again reproduces the collision shape exactly — on
`robot_base` every piece comes out closed with exactly 2V−4 triangles. The export costs
about 90 s on the sample cell and is off by default.

Shells smaller than `--min-shell-mm` are dropped and only the `--max-shells` largest are
kept, because every shell is a collision pair to test. Measured on an earlier study whose
gun was one link, this took it from 948 shells to 80 and a check from 2.8 ms to 1.6 ms — the
difference between the freespace transit timing out and solving in a few seconds. The
current studies split the gun into a body and a moving tip, which Path 1's cache holds at
122 and 49 shells under today's defaults (read 2026-11-26).

## Output format

The schema is the one `TesseractWaypoints.vb` deserialises. Only members that file
declares are written, plus `locator_id`, which the `.vb` has to declare before it can read
it.

```jsonc
{
 "units": "mm/deg",
 "joint_names": ["robot_j1", "..."],
 "segments": [
  {
   "from": "via9",
   "to": "via10",
   "phases": [
    {
     "motion": "PTP",           // PTP | LIN
     "contact_allowed": false,  // true where the gun is deliberately against a panel
     "gun_opening_mm": 0.0,     // one gun state per phase
     "waypoints": [
      {
       "joints": {"robot_j1": -1.9547943, "...": 0.0},
       "tcp_world_mm": [[0.1736, 0.0, -0.9848, 1002.711],
                        [0.0, -1.0, 0.0, 2136.612],
                        [-0.9848, 0.0, -0.1736, 1215.386],
                        [0.0, 0.0, 0.0, 1.0]],
       "time": 0.0,             // seconds from the start of this phase
       "motion": "PTP",         // repeated from the phase, for flat waypoint lists
       "gun_opening_mm": 0.0,   // likewise
       "is_weld": false,        // true on the one waypoint standing on a weld's imported pose
       "locator_id": null       // the manifest's id for the locator this stands on, if any
      }
     ]
    }
   ]
   // "error": present instead of planned phases if the segment could not be planned
  }
 ]
}
```

Three details of the contract are easy to get wrong and are worth restating:

* **`joints` values are radians** for revolute joints and mm for prismatic, despite
  `units` reading `"mm/deg"` — the comment in the `.vb` is explicit that joint values are in
  the planner's native units. They are the **robot's register values, not the planner's**,
  which differ for joint 3, whose linkage holds it against the floor; see
  [Joint 3 is coupled to joint 2](#joint-3-is-coupled-to-joint-2). `joint_names` lists the
  six robot joints, matching the study's own sample; the gun is reported through
  `gun_opening_mm`.
* **`tcp_world_mm` is the full 4×4 row-major world pose**, translation in mm in the
  fourth column, in the same frame as the manifest's `locators[].pose_world`, so it drops
  straight back into the cell with no transformation.
* **`gun_opening_mm` and `contact_allowed` belong to the phase**, since a phase is a run
  of waypoints sharing one motion type and one gun state. `motion` and `gun_opening_mm`
  are repeated on every waypoint as a convenience for a consumer walking a flat list, so
  that how a point is reached and where the gun must be are both readable without carrying
  the enclosing phase along. They are copies of the phase's values and cannot disagree with
  them; `contact_allowed` is not repeated. On the first waypoint of a phase, `motion`
  describes the move that *leaves* it — there is no move into it.

A segment usually contains **several phases**. Consecutive moves under the same profile form
one phase, so a transit that works along a panel and then swings clear alternates between
`LIN` and `PTP` phases, and each phase's first waypoint repeats the last waypoint of the one
before it. A segment can also change gun opening partway: when no single opening gets the
robot through the transit, the move is split and the gun changes at the join, where the
robot is stationary. The consumer has to drive the gun to each phase's `gun_opening_mm`
before executing that phase, which was already implied by the schema carrying one opening
per phase.

`locator_id` matches output waypoints back to the manifest's locators. A locator can carry
an `"id"` in the manifest, and it can be any JSON value. That value is copied to every
waypoint that stands on the locator; every other waypoint gets `null`. So when the
refinement moves a [flexible via](#flexible-vias), the waypoints it ends up on still carry
its `id`. The waypoints standing on a locator are:

* **a via:** the last waypoint of the segment arriving at it, and the first waypoint of the
  segment leaving it. Both are the same state.
* **a weld:** its `weld` phase, the waypoint `is_weld` marks. The transit arriving at a
  weld ends on the stand-off, which is not the weld, so it gets `null`. With
  `--weld-shift-mm 0` there is no stand-off, and that transit's last waypoint is the weld.

A failed segment has no waypoints, so the locators at its ends appear only in the segments
either side, if those planned. The run warns at load if two locators share an id.

`time` comes from the velocity profile described below, reset to zero at the start of each
phase. It is a plausible schedule for the consumer to read, not a controller-verified one.

Every segment runs from the pose of the locator named in `from` to the pose of the locator
named in `to`, so the path starts at the manifest's first locator. Both ends are checked
after generation, with any deviation over 1 mm reported as a warning — except at a
[flexible via](#flexible-vias), which the refinement is allowed to move.

`start_state`'s gun entry is an **opening in millimetres**, like every other opening in the
manifest — the key is named `..._mm` — and is converted to a joint angle on load. Reading it
as a raw joint value put the start state hundreds of radians out and left the tip wherever
that landed. The opening it resolves to is printed at load, along with a note if the manifest
asked for more than the gun has.

`start_state` never contributes a waypoint. It is used to seed inverse kinematics, and
getting the robot from wherever it is onto the first locator is left to the caller. It is
not what a difficult transit detours through: those poses are searched for per transit, by
`weldpath.fallback`.

## Flexible vias

A locator with `"is_flexible": true` in the manifest is a via that the refinement may move
but not delete. A locator without the key is fixed. Welds and the manifest's first and last
locators are always fixed, even if they are marked flexible; the run log names each such
marking it ignores.

Each segment is still searched from one locator to the next, so a flexible via is still
placed and searched to. The refinement runs from one fixed locator to the next instead.
The segments meeting at a flexible via are refined as one route with the via kept in it,
and then cut back into segments at wherever the via ended up. So the output still has one segment per pair of locators, and
the two either side of a flexible via still meet.

What each pass does with a flexible via:

| pass | flexible via |
|---|---|
| shortcut | never cut past; the route either side is shortened as if it were an end |
| simplify | always kept |
| stand-off | backed off with the other waypoints |
| polish | drawn for relocation like any other waypoint, never dropped |
| stop band | nudged out if it can be; left where it is if it cannot, as a fixed one would be |

A flexible via stays where it was placed when:

* **the gun changes there.** The two legs either side are flown at different openings, and
  a route is refined at one opening.
* **a segment beside it failed its search.** There is no route on that side to meet.

Both are logged. A via that did move is logged with how far it went, in mm and degrees.

A flexible via is a waypoint of the transit between the fixed locators either side, and
everything that touches it works to that transit's margin:

* placing the via
* searching the segments to and from it
* refining and assembling the group

With a weld at either end, that is the weld's margin, earned from the weld poses. So a via
on such a transit may stand, and the route through it pass, closer to the parts than
`--obstacle-clearance-mm` allows an ordinary via.

The weld poses have to be placed before the margin they earn is known. Placement reaches a
via before the fixed locator after it, so a via is first placed against `--weld-clearance-mm`,
the same figure a weld is placed against. Once every locator is placed, each flexible via
is checked against the earned margin. A via that falls short of it is placed again against
that margin, and the run logs it.

### Refining without a search

`"refine_only": true` in the manifest's `planning` block turns the path search off. It is
for a path that already exists, such as one this program wrote and the study read back:

```json
"planning": { "contact_ok_distance_mm": 16, "refine_only": true }
```

Every locator is still placed. Each segment is then the single move from one locator to the
next, split into joint and linear moves exactly as a searched route is. The move has to be
collision free. It is checked at these gun openings, in order, and flown at the first that
is clear:

1. the opening the previous leg was flown at, where the segment starts at a flexible via,
   so that the gun need not change there
2. the opening the segment's first locator leaves at
3. the opening its second locator was placed at

A move that is blocked at all of them fails its segment, and the log says what blocked it
at each opening.

The refinement then runs from one fixed locator to the next as usual, but only on routes
that pass through a flexible via that can move. Every other move stands as given. The
shortcut pass is skipped: it never cuts past a flexible via, so all it could do is reshape
a move between two locators. So the only waypoints a refine-only run changes are the
flexible vias.

## Choosing a joint solution for a locator

A TCP pose does not determine the arm configuration, and picking badly is expensive. Two
things decide it:

* **Joint wrapping.** J4 and J6 travel ±360°, so a pose usually has more than one legal
  representation. On the sample cell the solver returned via11 at J6 = +155.5°, forcing a
  325.1° spin; J6 = −204.5° is the identical pose to 3e-16 rad and needs 34.9°. Every
  candidate is shifted onto its nearest legal turn before being judged.
* **A weighted distance.** Solutions are ranked by how far the *tool* moves, using each
  joint's measured TCP travel per radian (J3 ≈ 2239 mm/rad against J4 ≈ 624 mm/rad on this
  cell), so a wide J1 swing is not treated as equivalent to a wrist twist.

KDL's solver is local and returns one solution per seed, so scattered extra seeds are used
to expose the other arm configurations rather than only the branch nearest the previous
locator.

All of that applies only to a locator the study taught no configuration.

### A taught configuration

A locator can carry the robot configuration taught on it in the study, under
`configuration`:

```json
"configuration": {
  "overhead": "no_overhead",
  "joints": [{"state": "positive", "turn": 0}, {"state": "irrelevant"}, ...],
  "joint_values": {"robot_j1": 0.964, "robot_j2": -0.473, ...}
}
```

`overhead` and `joints` are Process Simulate's flags. `joint_values` is the pose Process
Simulate solves the location to in that configuration, in `start_state`'s units and
registers. Such a locator is placed in that configuration and kept in it:

* **Placement** solves from the taught joint values alone, with no scattered seeds, and
  keeps the answer only if it is in the configuration. The same holds for every
  stand-off and gun opening tried. A pose has one solution per configuration, so if that
  solution is blocked the locator fails; it is never placed in another configuration.
* **The refinement** may move a flexible via that has a configuration, but only within
  it. Polish doesn't offer a relocation that leaves it, the stop-band pass doesn't offer a
  nudge that does, and a refined route that has left it anyway is refused.

The flags aren't read as a rule: what each one means is Process Simulate's own convention.
The configuration is read off the taught joint values instead, as four things. Each is
measured on the robot's geometry, from the manifest's joint axes:

| part | what it is | where it changes | held when |
|---|---|---|---|
| shoulder | which side of the J1 axis the wrist centre is on | the wrist passes over J1 | `overhead` or J1's state is not `irrelevant` |
| elbow | which way the arm is bent at J3 | the arm is straight | J3's state is not `irrelevant` |
| wrist | which way J5 has turned the wrist | the J4 and J6 axes line up | J5's state is not `irrelevant` |
| turns | which 2π turn a joint is on | the joint passes ±180° | that joint has a `turn` |

A part whose flags are all `irrelevant` is left free. So is a part the taught pose sits
exactly on the singularity of, since it has no side there; the run log says so.

A configuration with no `joint_values` means Process Simulate could not reach the location
in it. There is then nothing to read the configuration from, and no solution in it to use,
so the locator is not placed. The run log names every locator held to a configuration, and
what is held for each. It warns where a configuration's joint values put the tool more
than 1 mm or 0.5° from the location they were solved for: they then describe some other
pose, and the locator may not place.

## Shortening the route between locators

### Choosing which solution to optimise

RRTConnect returns whichever route it stumbles on first, and which side of a fixture that
lands on is luck. Nothing downstream can correct it: cutting and relocation reshape a route
but cannot move it into a different homotopy class, so whichever one arrives is the one that
ships. `--phase-one-runs` therefore samples several solutions per transit and keeps the one
with the lowest penalised cost before handing it to the optimiser.

The spread is large enough to matter. On one `via10 -> via11` transit, five runs came back at
3.48 s, 2.88 s, 2.53 s, 3.33 s and 2.62 s of penalised cost — a 38% spread between best and
worst, all of them valid, all found within a second of each other. Ranking on the penalty
rather than raw time genuinely reorders them: the 2.88 s run is quicker unpenalised than the
2.62 s one (1.88 s against 2.15 s), and loses because it spends that time closer to the
panels.

**When the route that was picked cannot be finished.** Ranking says which route to keep;
it cannot say whether that route survives being reduced to waypoints. Two of the finishing
passes refuse a route outright — the stop-band clearing, where a waypoint ends up holding
joint 5 inside the band and can be neither removed nor nudged out of it, and the final
verification, where the finished path will not fly. Both are properties of that route's
shape rather than of the transit, so the candidates are offered in cost order and the
first that finishes is the one that ships, over at most `--finish-attempts` of them.

It used to be that the cheapest was the only route ever densified, and a refusal there
discarded the whole transit with every other candidate unexamined — on exactly the
transits where the searches had found a choice. On one real segment, two phase-one routes
were found at two different gun openings; the cheaper was refined for 366 s, lost to the
stop band, and the transit fell through to the detour with the other route never looked
at. That was 914 s of a 1777 s segment with nothing kept from any of it.

A retry is cheap now that the shortcut and polish are deferred until every segment has
been searched: an attempt is a densify, a reduction, the stop-band pass and the
verification. The segment clock is asked before each retry rather than during one.
The count is capped because the failure is not always the route's fault: where the only
way between the two ends takes joint 5 through zero, every candidate is refused the same
way, and chasing all of them would spend the segment proving it.
`--finish-attempts 1` restores the old behaviour.

### How long each run may search

`--phase-one-solve-seconds` caps a single solve. It matters independently of the run count:
restarting
throws away the search tree, so a transit through a genuinely tight gap is better served by
one long run than by several short ones. On the sample study the `via9 -> via10` direct
transit never once solved at the 5 s default and always fell back to a two-leg route through
the start pose; at 20 s it solves directly.

| per-run seconds | wall clock | solved? |
| --- | --- | --- |
| 5 | 6.25 s | no |
| 12 | 13.80 s | no |
| 20 | 20.40 s | **yes** |

Budget for it multiplying: worst case is `--phase-one-solve-seconds x --phase-one-runs` per
transit, and per gun opening for the Cartesian tree.

> **This one reaches past the bindings.** Tesseract's `OMPLSolverConfig` is not wrapped by
> `tesseract_robotics` — `profile.solver_config` comes back as a bare `SwigPyObject` with no
> members exposed, and the module defines no constructor, accessor or factory for the type,
> so `planning_time` cannot be set through any supported call. (`OMPLMotionPlanner.terminate()`
> exists, but only ever *shortens* a solve, and the binding warns it is unimplemented.) The
> value is therefore written straight into the C++ struct. To earn that, the code does not
> trust a hard-coded offset: it scans for the documented default layout — `planning_time`
> immediately followed by `max_solutions=10`, `simplify=false`, `optimize=true` — refuses to
> write unless exactly one candidate matches, and reads the value back afterwards. A build
> that reorders the struct or changes its defaults produces no match, so it declines and
> warns rather than corrupting a neighbouring field. A run asked for exactly Tesseract's
> own 5 s touches nothing; the defaults here (30 s, and 240 s for phase two) always write
> it. All of this is OMPL's: the joint tree, the default, keeps its own clock.

Every phase-one run is spent whether or not earlier ones solved, and the cheapest solution
of the set is kept. Each run is a full solve of several seconds, so this is the most
expensive knob in the tool — it is also
the only one that can change the route's basic shape. With `--no-clearance-penalty` the score
degrades to plain time, so it still picks the quickest of the sampled solutions.

**Candidates are scored the way the refinement passes score.** A route is priced through the
same motion model that later judges its moves: a stretch that will ship linear is held to
`--linear-speed-mm-s`, charged `--linear-crossing-penalty-s` where it enters the band, and
has its clearance penalty read along the tool's line rather than the joint chord. Ranking
used to skip all three, which quietly undercharged the routes most likely to be capped — the
Cartesian tree's, whose every edge is a straight tool move — against phase one's, which
mostly ship as joint motion and were priced about right. That mattered little while the tree
was only reached when phase one failed; it decides transits now the two compete on every one.

The score has two terms, and the split matters. **Travel** is summed over the route's own
moves — filled in where the route is coarser than `--check-step-deg` — in cruise time, which
is unchanged by subdivision and so does not depend on how finely a solver described its
answer. **Stops** are the ramps a route of that shape would really pay, measured over a copy
thinned back to `--check-step-deg`, and that is the term `--stop-time-weight` acts in. The
thinned copy is needed because the point counts routes arrive with say more about the search
than the route: OMPL returns the handful of nodes its tree stopped at, the Cartesian tree
returns every station it validated, and charging a ramp at each would rank the two searches
on how each reports itself.

Thinning is right for counting stops and wrong for pricing moves, which is why it is only
used for the first. A route of straight tool moves is a polyline, and the tree only ever
promised that each *consecutive pair* of its stations is a move it solved and swept; the
line between two non-adjacent stations cuts the corner and frequently has no reachable
inverse kinematics, that being the shape the tree exists to find. A move with no reachable
line has no linear price, so scoring a thinned copy made whole Cartesian routes cost
infinity and drop out of the ranking. Where a move the route really contains still will not
price, it is charged as a joint move: ranking installs nothing, and an unflyable route is
supposed to die at verification, after the passes have had their chance at it.

### The resolution the sampling planner checks at

`--segment-length-rad` is OMPL's `longest_valid_segment_length`: one distance in **joint**
space, so how far it carries the tool depends on which joint moved. At the start pose,
0.01 rad carries it about 21 mm at the worst joint, which is j3, and 7 to 10 mm at the
wrist (Path 1's start pose).

It is the one resolution worth coarsening, and the default moved from 0.01 to **0.025** on
the strength of 80 solves over 10 real transits from Paths 1, 2 and 7 — OMPL alone, no
anchor pass, no detour, no refinement, endpoints taken from each study's own shipped route:

| step | median solve, paired per transit | route quality | routes refused |
|---|---|---|---|
| 0.01 rad | — | 11.0 s of motion | 0 of 20 measured |
| 0.025 rad | **×0.58** | 11.4 s | 1 of 20 |
| 0.05 rad | ×0.35 | 14.2 s | 3 of 20 |

0.025 is free: 42% off the solve with route quality unchanged. 0.05 is quicker still but
hands the refinement passes a route 29% longer, and their budget is fixed, so it is not
bought back. One transit — `73052-14-R_2t -> via136` — timed out twice at 30 s at 0.01 and
solved in 3.45 s at 0.025, which matters more than the averages: a transit the sampler
cannot crack is what sends the planner into the detour.

**What a coarser step costs is routes refused for stepping over something.** OMPL walks a
joint-space grid; this program then re-checks the route and bisects wherever the tool moves
more than `--check-step-mm`, so it sees gaps the sampler stepped across and refuses the
route. Of all 80 solves, **not one** refusal came from a joint-space check — every one came
from that tool-space bisection. The two measure different quantities, so coarsening
`--check-step-mm` does not compensate; leave it where it is.

That refusal rate is already non-zero and already varies more by cell than by resolution.
Counted over nine studies' shipped logs, all at the old 0.01 rad:

| study | refused | sampler runs | rate |
|---|---|---|---|
| Good 240R1 Spotweld | 19 | 128 | 14.8% |
| Path 2 | 14 | 140 | 10.0% |
| Path 3 | 7 | 100 | 7.0% |
| Path 4 | 4 | 246 | 1.6% |
| Path 1 | 2 | 143 | 1.4% |
| Path 9 | 1 | 208 | 0.5% |
| Paths 5, 6, 7 | 0 | 52 | 0% |
| **total** | **47** | **1017** | **4.6%** |

So the 5% measured at 0.025 is not distinguishable from what these cells already do. To
read it on your own run: `grep -c "not clear under this cell's own check"` on
`weldpath-log.txt`.

The limit is geometric and no time budget trades against it: a sub-step hides about 21 mm
of tool travel at 0.01 rad, 52 mm at 0.025 and 104 mm at 0.05, and an obstacle has a fixed
thickness. The safe step is bounded by the thinnest thing the gun must clear, which is a
property of the cell. `--ompl-continuous-check` sweeps each sub-step instead of sampling it
and so has no gap to step over at all; measured, it solved 11 of 20 transits where the
sampled check solved 20 of 20, so it stays off by default.

That table was measured against resolution alone, and for most of this program's life
resolution was not what refused these routes. `--scoped-weld-clearance` added a third
cause that has nothing to do with how finely a move is sampled: the planner was handed the
weld clearance for the whole transit and could not see the scope that took it back away
from the welds, so it returned routes that were legal to it and refused here at a *sample*,
with nothing stepped over. Counted over seven studies run with it on: of 309 routes the
sampler returned, **161 were refused, every one of them on the first or last move of its
route** — where a route crosses a weld's radius — and none on a move between. A step-over
has no reason to prefer the ends.

That scope is gone (see [the clearance a weld pose has earned](#the-clearance-a-weld-pose-has-earned)),
so only resolution can now separate this check from the planner's own, and the refusal says
which of the two made it:

```
... returned a route that is not clear under this cell's own check (move 0 -> 1 of 4
points is blocked, in contact between two samples of the joint grid, where only the
tool-space check looks)
```

or `in contact on the joint grid` for a state the planner should itself have seen, the
cell's grid being the coarser of the two. The first is what `--segment-length-rad` and
`--check-step-mm` trade against each other; the second is worth knowing about for its own
sake.

### What a second of budget buys

Every budget here is wall clock, so a run can only be made better two ways: by getting more
out of a second, or by not spending one once there is nothing left to buy. A profile of a
5186-shell cell with the search budgets cut short used to be quoted here as 513 s of a 681 s
run inside the contact test, against 112 s inside the sampling planner and 2.5 s of inverse
kinematics. The inverse-kinematics figure holds. The contact-test one does not: timed apart
over 1795 real states, **97% of a check was pushing the state into the environment and 2.9%
was the contact test itself**, and pushing a state at the environment is not forward
kinematics — the same joint vector through the state solver that environment owns is 500
times quicker, and answers bit-identically.

That fixed cost is gone, and with it the reason a check cost the same wherever the robot
stood. Bullet's culling is in fact very good: the contact test is 0.013 ms with the robot
150 mm clear against 4.7 ms with it 5 mm off a panel. So a check is now 0.13 ms a state
rather than 3.61, and what a search spends depends on where it is looking — near the parts
is about 30x dearer than open air, where the flat cost used to level the two.

**The contact test is remembered per state.** The passes re-ask it by construction: a
station on a straight tool move is tested as the inverse kinematics' answer and again as an
end of the gap either side of it, and a route is swept whole when it is found, again when
it is scored, when it is densified and when it is verified. A third of all the questions
asked were of a state already answered.

**Outside a weld's radius, one test used to answer two questions.** There a state was asked
for contact at the margins and then, if clear, whether anything was within the scope's
floor,
and one test with every robot-to-part pair held to that floor answered both -- checked
against the two asked apart on 6000 states, with none differing. That manager went with the
scope (see [the clearance a weld pose has earned](#the-clearance-a-weld-pose-has-earned));
there is one question now.

Measured as the same work done both ways — a tree search to its join from a fixed seed, the
route swept, scored, densified, reduced, verified, stood off and retuned:

| Stage | Before | After | |
| --- | --- | --- | --- |
| Tree search to a join | 39.3 s | 19.8 s | ×1.98 |
| The route swept for faults | 4.6 s | 0.1 s | |
| The route scored | 20.2 s | 11.4 s | ×1.78 |
| Densify, reduce, split, verify | 41.6 s | 30.1 s | ×1.38 |
| The four stand-off trials | 79.2 s | 25.3 s | ×3.12 |
| The opening retuned | 30.5 s | 6.1 s | ×4.96 |
| **All of it** | **215.2 s** | **92.8 s** | **×2.32** |

The route, its cost, the reduced route, the stand-off's choice and the retuned opening came
out identical both ways. Nothing here changes an answer.

**It does not make a run 2.3× shorter**, and it is worth being clear why. The stages in
that table are the ones with no budget. Everything else stops on a clock, so a faster test
there buys more samples in the same time — a tree likelier to join inside its window, more
cuts tried by `shortcut` — rather than a shorter wait. Over the shipped logs of ten studies
more than half of the time is searches that return nothing, each spent to the last second
of its window: phase-one runs that time out are 35% of it and Cartesian searches that fail
19%. Those are set by `--phase-one-runs`, `--phase-one-solve-seconds` and
`--cartesian-solve-seconds`, and shortening a run means shortening those.

The work line under each refined route reports both:

```
work: 6483 clearance queries (...), 10567 collision tests (57% of 24296 served from
cache), 24868 state loads, ...
```

**When a pass last gained anything.** `shortcut` and `polish` spend their budgets in full,
bar the shortcut's early stop below, and nothing used to say how much of a budget was still
buying anything. Both now end their
log line with it:

```
shortcut: 12 cuts kept from 27 attempts, ... (48% better), the last gain at attempt 22,
17.4s in
```

and `weldpath-stages.txt` carries the whole curve as a `progress` note ahead of each stage,
every kept attempt as `attempt@seconds=cost`. A pass whose last gain came 20 s into 240 is
one whose budget is twelve times what it used. No rule stops a pass early on that evidence
yet, there having been no curves to size one against; these are the curves.

Two things the passes no longer ask twice: `shortcut` does not propose a span it has
already refused on the route as it stands, and ends — saying so, and handing back the rest
of its budget — once every span has been tried since the last cut; and `polish` asks
whether a waypoint can be dropped once per three states rather than once per sweep.

### Seeing what the refinement changed

`--unrefined-output` writes a second file, `waypoints-unrefined.json`, holding each transit
exactly as the planner returned the solution that was chosen — before shortcutting and
before waypoint reduction. It uses the same schema as `waypoints.json`, and the weld phases
are identical in both, since nothing optimises those. Each transit is written there as a
single `PTP` phase whatever profiles it ships with in `waypoints.json`, including a route
the Cartesian tree built out of straight tool moves. Only the route that was actually kept
is recorded; solutions the run discarded leave nothing behind.

The two files line up waypoint-for-waypoint at their ends, so a segment can be replayed
either way and compared. On a two-segment sample the point counts came out the same either
way — 4 and 3 — while the emitted schedule fell from 3.65 s to 3.30 s and from 2.99 s to
2.50 s. Refinement is not mainly a waypoint-count story: the sampling planner returns few
points to begin with, and what the passes buy is a better route between them.

Picking good endpoints is not enough. RRTConnect returns the *first* path it finds, and
reducing waypoints cannot change a route — deleting a point that a straight move already
bypasses leaves a wide arc exactly as wide. So a shortcutting pass runs before the
reduction: it densifies the planner's path, then repeatedly picks two states on it and
splices in the direct move between them whenever that move is collision free and quicker.
Every replacement is collision-checked before it is kept, so the result is traversable by
construction.

Timing it under the real joint limits is what makes it cut the right thing — a J1 excursion
costs what it actually costs, instead of the same as a wrist rotation covering the same
angle several times faster. On the sample study, emitted travel per segment:

| Segment | Before | After | Direct move needs |
| --- | --- | --- | --- |
| via9 → via10 | 590° | 341° | 182° |
| via10 → via11 | 860° | 212° | 190° |

Repeating one segment four times each way, the medians were 1083° → 351° and 749° → 336°,
with the worst single joint dropping from 426° to 124°. That was at a 2 s budget; it now
spends `--shortcut-seconds` (60) per transit unless it runs out of spans to try. It usually
adds a couple of waypoints, since a tighter route has more corners worth keeping. Turn it
off with `--no-shortcut`.

Cutting alone can only ever *remove* path, so it cannot move away from an obstacle. That is
the job of **relocation**, which displaces a single waypoint and keeps it when both
neighbouring moves stay clear and the pair gets cheaper. It used to run in the shortcut's
own loop and now runs only in polish (below): on a densified path a lone point is rarely a
strict local maximum of the penalty, so moving one bought almost nothing.
Displacements are drawn in joint space but scaled by the joint weights, so an attempt moves
the tool about as far whichever joints it uses — otherwise nearly every sample would be a
wrist twiddle that changes nothing. Every waypoint is eligible except the two endpoints,
which are the states handed in and belong to the locators either side. Relocation is what
gives the clearance penalty below any teeth: standing a waypoint off a panel costs a little
travel and saves a lot of penalty, so it wins.

### What the cost actually is

Cost is **time**, under the same bang-bang joint limits the output is scheduled with, and
time near a panel is multiplied by the clearance penalty. That is the currency the penalty
was specified in — *a second at the minimum clearance costs as much as N seconds in open
space* — so the two halves finally compose.

The reason this matters more than swapping one distance for another is that **time is not
additive and distance is**. Splitting a move in two costs an extra pair of ramps, so a
waypoint that buys nothing is now visibly expensive; under a distance metric it was exactly
free, which is why paths came back with points clustered a few degrees apart. The measure is
applied at two scopes, and the distinction is load-bearing:

| Pass | Works on | Measure |
| --- | --- | --- |
| candidate ranking | route at a common spacing | full stop-to-stop time |
| shortcut | densified path | **cruise** time — ramps excluded |
| simplify | dense → emitted | full stop-to-stop time |
| polish | emitted waypoints | full stop-to-stop time |

A point on the densified path is a sampling artefact, not a stop the robot will make.
Charging it a full ramp would score a route by how finely it happened to be sampled and make
every cut look good regardless of where it went. Cruise time (`max |Δq| / v` per joint) is
unchanged by subdivision, so shortcutting judges the route's *shape* while the later passes
judge how many stops it needs. The two agree to one constant `v/a` per move in the
trapezoidal regime, so cruise time is a genuine lower bound rather than a different
currency.

### Trading a wider gun for air around the tool

The clearance a weld gun has to work with is the gap between its two electrodes, and there
are two ways to widen it. Opening the gun backs the **moving** electrode off the panel.
Backing the whole tool off moves the **fixed** one, which is where the TCP sits. Before the
route is polished, `_stand_off` tries four combinations of the two over the whole route:

| trial | the gun | the approach | what it buys |
| --- | --- | --- | --- |
| 1 | +5 mm | unchanged | 5 mm on the moving electrode's side |
| 2 | +5 mm | 2.5 mm back | 2.5 mm on both sides |
| 3 | +5 mm | 5 mm back | 5 mm on the fixed electrode's side |
| 4 | +10 mm | 5 mm back | 5 mm on both sides |

Every waypoint but the route's two ends moves — those are the locators the leg runs
between, and one is usually the weld itself. The whole route is then re-checked and
re-priced at the new opening, and the cheapest of the five answers is what carries on to
the polish pass. `--no-tip-standoff` leaves the pass out.

**What decides is the same cost every candidate route is ranked on**, which is why the pass
does not need a threshold of its own. The air it buys is priced by the clearance penalty,
and the wider gun is charged by `--gun-opening-weight`. At the defaults the curve in
force is the stepped one, `1 + 199.06 × 0.2^(d/2) − 0.064`, so a state 5 mm off a panel is
charged 4.50× and the same state 2.5 mm further out 1.41× — 69% off the time spent there,
against the 1.5% the gun weight adds for 5 mm of a 164 mm travel. A transit in open air has no
clearance penalty to reduce, every trial costs it the gun weight alone, and it keeps the
route it was planned with.

Which direction "back" is comes off the gun joint rather than from a convention: the
tangent the moving electrode travels along at the TCP, expressed in the TCP's own frame,
where it is a constant of the gun. On the studies to hand that tangent is the tool's own
+z to within 2e-4, so backing off runs along −z, the direction `--weld-shift-mm` (−5 by
default) backs a weld off along.

Two things follow from the opening being part of the answer. The route **ships at the
opening the trial won at** — flying it at the one it was planned at would put the moving
electrode back where it started. And a waypoint whose backed-off pose has no solution, or
whose solution is a different arm or wrist branch, keeps the state it had: the trial is
validated and priced as one whole route either way, so one waypoint at a reach limit does
not throw away the air gained at the others.

### Polishing the emitted waypoints

`--polish-seconds` runs a final pass over the waypoints that will actually be written. Both
its moves are judged on full stop-to-stop penalised time:

* **remove** a waypoint when going straight past it beats stopping at it. Ignoring the
  penalty this is always true — the direct move is no further on any joint and pays one pair
  of ramps instead of two — so what it really tests is whether the corner was bought for
  clearance or is just left over.
* **relocate** a waypoint when the pair of moves through it gets quicker. This is the move
  `simplify` cannot make, and it is what unpicks a cluster: shifting a point away from a
  panel is often what makes its neighbour droppable, so a removal sweep follows every
  accepted relocation.

Measured against the previous distance-based optimiser on **identical raw solutions**, same
random seed and same budgets:

| Segment | Waypoints | Emitted time | Closest approach |
| --- | --- | --- | --- |
| via9 → via10 | 12 → **4** | 6.13 s → **3.27 s** | 188 mm → 103 mm |
| via10 → via11 | 11 → **4** | 5.44 s → **3.05 s** | 76 mm → 41 mm |

Roughly a third of the waypoints and a 45% shorter cycle. Note the third column: the routes
run **closer to the parts** than they used to. That is the trade being made on purpose —
standoff now competes against time instead of being free — and both figures stay far above
the 10 mm at which the default penalty is spent. Raise `--stepped-penalty-multiplier` to buy
the distance back at the cost of cycle time (or `--clearance-penalty-multiplier`, if you
have switched to the power curve with `--stepped-penalty false`).

Point counts are kept low on purpose: a transit is reduced to the fewest waypoints that
still traverse it collision-free, so a large sweeping motion costs a handful of points
rather than dozens.

A segment that cannot be planned gets an `error` and empty `phases`; the rest of the file
is still written and the process exits non-zero.

### Linear motion near the parts

Close to a panel, joint motion is hard to reason about: the tool sweeps an arc whose shape
depends on the arm's configuration rather than on anything you can see in the cell. A
straight-line move is predictable, which is what you want where the margin for error is
small. Far from the parts none of that matters and joint motion is both quicker to execute
and easier to plan.

Nothing is *planned* as linear motion. Every solver hands back joint states, and the profile
each move is flown under is read off the route afterwards: a move is `LIN` when either of
its two ends is within `--near-panel-mm` of a panel or tooling, and `PTP` otherwise. Where a
stretch came from plays no part. An OMPL edge with both ends in the band ships linear, and
an edge of the Cartesian tree with both ends outside it ships as a joint move. Deciding by
measurement is the point: where a near-panel stretch begins and ends is itself an output of
pathfinding, so it cannot be picked in advance.

The band proposes and one rule disposes. A move whose two ends disagree about any joint's
**turn number** -- which `2 x 180 deg` sector the joint sits in -- is flown as a joint move
however near the parts it runs. A straight move has no way to express that change: the
controller interpolates the tool pose and solves as it goes, carrying one configuration
from end to end, so a move commanded between two states that disagree about it is a move it
will not make. On the joint chord the same change is nothing, the joint being interpolated
and the counter following it. This lives in the profile rather than in any one pass, which
is what makes it hold: every pass that proposes a move, every step that samples one, the
split that emits the program and the sweep that verifies it all read the same derivation.

From start to finish:

1. **Band on or off, for the run.** `--near-panel-mm 0` or `--no-near-panel-linear` turns
   it off: every transit move is `PTP`, and the Cartesian tree is never tried either.
2. **Solve.** Whichever solver succeeds (see [How it works](#how-it-works)) returns an
   unlabelled route.
3. **Label, per move.** `LIN` if either end is near *and* the two ends agree about every
   joint's turn number, else `PTP`. So a waypoint is reached by a linear move when it is
   in the band or the waypoint before it was. Nothing is asked of the leg as a whole:
   there is no threshold a route has to clear before any of its moves may be linear.
4. **Refine.** Shortcut, simplify and polish move and delete waypoints, and each move they
   propose takes its profile from its new ends. A `LIN` candidate is checked along the
   tool's straight line and costed under `--linear-speed-mm-s`; a `PTP` one is checked
   along the joint chord. A replacement that would swallow near waypoints into a joint
   move with both ends outside the band is refused, so the passes cannot dissolve a
   near-panel stretch into one long joint arc. Nor may they grow one outward: a
   replacement that is `LIN` and has an end further than `--linear-introduce-mm` from the
   parts is refused unless the stretch it replaces already reached in from that far, so
   the approach to the band stays joint motion. Nor may they build a straight move that
   turns the tool further than `--linear-reorient-deg`: a reduction replaces a stretch
   with one move between its ends, the waypoints it deletes are what made the tool's
   rotation gradual, and nothing in the cost resists the result -- measured on one
   segment, a 110-point stretch became a single 773 mm move carrying 143 deg of tool
   rotation, which polishing then widened to 166 deg while every other move in the output
   stayed under 23 deg. `--linear-crossing-penalty-s` adds a flat cost each time a move
   enters the band from outside.
5. **Split.** Consecutive moves under the same profile become one phase.
6. **Verify.** Every move is swept along the path its profile implies. A failure discards
   the whole route: during the search the planner offers its next candidate, gun opening
   or fallback pose, and in the deferred refinement the searched route stands. Nothing is
   relabelled or re-planned to rescue it.

A detour whose legs share one gun opening is labelled once, over the joined route. Legs at
different openings are labelled separately, each under its own opening. The final per-phase
validation checks each phase under its label, and `output.Timing` holds `LIN` moves to the
tool speed cap.

**The refinement happens after every segment has been searched, not inside each one.**
A search owns the cell for the length of its segment — `_clearance_for` sets the obstacle
margin the whole route is judged to, and the gun opening moves with it — so no two
searches can run at once. A refinement owns none of that: it takes a finished route and
reads clearances off it. So the searches run in order, each segment's shortcut and polish
are queued, and the queue is emptied across `--workers` threads once there is no searching
left to interleave with. A study is a dozen segments and more, so that is where the
parallelism is, with nothing pinned and nothing merged.

The legs are queued *finished* — the candidate ranking, the stop-band clearing, the split
by motion type and the verification all ran during the search, because those are what let
a route be refused and the next candidate offered. What is deferred is only the two passes
that make a working route quicker, and a refinement that fails leaves the segment with the
route it already had.

**A segment that fails leaves something to look at.** Every budget above decides how hard
to search; none of them says why a particular transit could not be solved, and the log can
only say that the search returned no solution. So when a segment fails, `--treeview` writes
the
search into the study directory, beside the manifest it was read from, as a page that opens
on a double click — no server, no install, nothing fetched. It shows the cell as the planner
collided against it, the trees the segment built, each node coloured by how much clearance the
robot had there, and the robot itself — arm and gun — wherever a node is clicked. Each search
records the gun opening it ran at: the panel names it, and that search's poses and clearances
are read with the gun there. The straight chord is drawn at the segment's arrival opening.

**Both searches are shown, and the viewer says which is which.** A segment can run the
Cartesian tree on the direct transit and the joint tree (`--joint-tree`) in the sampling
planner's slot, and the two are worth reading side by side: the same endpoints, the same
cell, failing in different places. The kind is named against every search in the panel,
because the same drawn edge means different things — a Cartesian edge is a straight tool
move, checked pose by pose, while a joint edge is a chord in joint space, which bows
through the cell and bows where the arm swung. Both are drawn through the stations the
search actually validated and never as a line between two nodes.

**Every search goes into the one file.** A segment runs the tree many times — successive
seeds until the solve budget is spent, once per gun opening, and again per leg of a detour,
where the two extractions have no other solver — and they fail in different places. Which
opening got furthest, and whether a traverse failed where the extractions had no trouble,
are questions about the
set rather than about any one search, so the viewer lists them all and filters per search,
each in its own colour, with the biggest shown on opening. `--treeview-searches` can bound
how many are held, and by default does not; it is a memory limit, since a kept search's nodes stay alive until the
segment ends and every segment pays that whether or not it fails. Past it the smallest kept
search makes way for a bigger one, so what is lost is the searches that died early — the
file says how many were dropped, and raising the limit is how to see them.

**The limit cannot lose a search whole.** The Cartesian tree and the joint tree both go
into the one file for the segment, and the two do not run to the same size: a joint search
that solved goes in at a handful of nodes where a Cartesian pair runs to hundreds. Under a
size rule alone a segment with a full set of big Cartesian pairs would turn away every
joint pair offered, and the file would say the joint tree never ran when it ran and solved.
So the limit may not evict the last pair of a kind, and a kind nobody is holding goes in
whatever its size. The panel says how many of each are in the file.

The two trees of each search grow towards each other from the start and the goal, so what
the picture is for is the gap between them: which one got how far, and where they stopped
short of meeting.
The geometry drawn is the convex decomposition the collision check actually used rather than
the source meshes, because those differ — a viewer showing the pretty meshes would show the
gun comfortably clear of something the planner was certain it had hit.

It is written whatever the segment failed on. Where no tree was built — the segment failed
at a locator and never attempted a transit, the clock ran out before a search began, or OMPL
held the sampling slot with no band in force — what lands there is the cell,
the straight chord between the two endpoints with its clearance along it, and the reason.

**One segment's search is bounded by the clock as well as by its budgets.** Every other
budget bounds a part of the search — runs, seconds per run, gun openings, detour legs —
and they multiply: a transit that fails everywhere spends its phase-one runs at each
opening, then the Cartesian searches, then the detour's three legs over every opening each
of them can be flown at.
Each of those numbers is defensible on its own and their product is hours, on a segment
that may simply have no route. `--segment-minutes` (60) is the figure that bounds it:
past it nothing further is started, whatever routes are already in hand are still ranked,
refined and shipped, and a segment with none is recorded with its reason and the run
carries on to the next — which is what already happens to a segment that fails outright.
Per-run limits are cut to the time remaining, so the last run stops at the deadline rather
than a run's length past it.

**The straight move can be asked for room, not just for clearance.** Every transit is
tried as one straight joint move first, at each gun opening in turn, because it is normally
the best answer there is and a collision sweep costs nothing beside a phase of solves. The
only question asked of that move was whether it collided — and a move that slides along a
panel at the collision margin does not collide, so it ships, and the searches that would
have gone round it are never run. `--direct-clearance-mm` puts a floor under it: a straight
move coming closer than this to the parts is passed over, the next opening is tried, and if
none of them keeps the room the transit goes to the searches like any other.

The reading is taken over the same walk that proved the move clear — the joint grid at
`--check-step-deg` and the tool-space bisection under it — so a dip between two grid
samples counts here exactly as it counts for the collision check, and the walk stops at the
first sample under the floor. Two limits are worth knowing. A floor at or under
`--obstacle-clearance-mm` (5) can never fire, a move closer than that being a collision
already. And a floor is only measurable out to the clearance probe, which the planner
widens to cover it; beyond the probe every state reads the same.

It bounds the *shortcut*, not the route. Nothing enforces the floor on what the searches
come back with — that is the clearance penalty's job, and the penalty is a price rather
than a limit. The default is 4, which is under the 5 mm obstacle clearance, so it only
bites on a transit planned at a looser margin -- one with a weld at either end. 0 leaves
the collision check as the whole of the test.

**Brief contact with the band is no longer ignored.** There used to be a gate ahead of the
labelling: a leg qualified for linear motion only if an unbroken near stretch covered
`--near-panel-min-mm` of tool travel, or `--near-panel-min-pct` of its samples read near,
and a leg meeting neither shipped `PTP` throughout however close it ran. Both options and
the gate are gone. The band is the whole of the decision now, asked of each move and of
nothing larger.

What that changes in the output: a transit that clips the band once picks up a linear run of
the two moves either side of that state, where before the leg came out entirely `PTP`.
Expect more phases per transit and some very short `LIN` ones. What it does not change is
the reverse case — a stretch genuinely alongside the panel was already labelled linear and
still is. If the short runs are unwanted, `--near-panel-mm` is the control: it is the one
number the labelling reads, and narrowing it takes the marginal states out of the band
rather than overruling them after the fact.

**Routes from the Cartesian tree.** The tree runs on every transit the band is on for,
whether or not phase one found anything, and its route is ranked against phase
one's -- the cheaper of the two ships, and the log names which search it came from. It is
not a fallback: the two searches differ less in whether they succeed than in what they come
back with. OMPL samples joint space uniformly and returns the first route its seed leads it
to, so beside a panel that is usually the one standing well off it, there being nothing to
draw the search into the gap; the tree steers along the tool's own line and stays in exactly
that corridor. A phase one that solved is therefore no evidence that the tree had nothing
better, and running only one of them leaves the cheaper route uncosted. What it costs is the
budgets below on every transit rather than only on the ones nothing else could reach; the
segment clock is what bounds that. On a detour it runs on the two legs out of the
locators, where it is the only solver there is; the traverse between the fallback poses
goes to the joint solver instead. Its route is dense: states about `--check-step-mm` of
tool travel apart, each gap a straight
tool move, plus one stationary joint move where its two trees meet. Like phase one, it
searches more than once, and **it does so per gun opening**. Each opening of the same
rotation phase one used gets new seeds until one solves within
`--cartesian-solve-seconds`, at which point that opening is given up; once it has solved,
further seeds until `--cartesian-process-seconds` has passed since that first route.
`--cartesian-gun-openings` openings are attempted, or all of them where the rotation is
shorter. The cheapest route over every opening attempted is the one that goes on.

Per opening because the tree steers by where the tool can go, and a tip 150 mm open sweeps
a corridor a closed one never enters: a search that failed is evidence about the opening it
ran at and about no other. The budgets therefore multiply — at the defaults a transit the
tree cannot solve spends 3 x 120 s here before the detour is reached — which is what
`--cartesian-gun-openings` is for. Set it to 1 for the old behaviour, where both figures
were counted from the first search of the transit and so were one window shared by every
opening: a single failing search spent the whole of it and the openings after it were never
tried.

With `--cartesian-recut` on (the default), the route is then cut wherever it leaves the
band. Each stretch outside the band is bounded by its own first and last state, which
become waypoints just outside the band, and every state between them is dropped, linear or
not. The near-panel stretches keep the states the tree validated. The gap between each pair
of cuts is replanned as joint motion: if the straight joint move between the cuts is clear,
that move is used with no search; otherwise the gap gets the regular phase one and phase
two. A gap they cannot join keeps its Cartesian states. Two cases are left alone: a stretch
with nothing between its cuts, and a route with no state in the band at all, since
replanning that would repeat the search phase one has just failed. Each gap that needs a
search can cost up to the full phase-one and phase-two budget.

The route then goes through exactly the same labelling as an OMPL route. With
`--cartesian-recut false`, nothing turns the out-of-band stretches into joint motion
beforehand: those moves label `PTP` by the endpoint rule, and refinement turns them into
long joint moves by cutting across them once both ends of a cut lie outside the band.

**How "near" is measured.** The clearance query only looks as far as its probe, and when it
finds nothing within that it returns the probe distance itself. So a state counts as near
only when its reading is at or under `--near-panel-mm` *and* short of the probe; a reading at
the probe means nothing was found, not that something is exactly that far away.

Each threshold the program tests against gets its own clearance manager, sized to that
threshold and no wider. So the band is decided by a 50 mm probe, `--linear-introduce-mm` by
a 120 mm one, the clearance penalty by one as wide as `--stepped-penalty-zero-mm`, and the
scoped weld clearance's floor by a 5 mm one — that reader has since been removed, but the
band, the reach and `--direct-clearance-mm` still ask at their own widths. That matters
because a wider probe inflates
every shell's bounds before the broadphase runs: measured on a 11020-shell cell, averaged
over the 45 states of one route, one query costs 180 ms at 145 mm, 153 at 120, 81 at 50,
59 at 10 and 52 at 5. The readings are the same ones
the single shared probe gave — a manager reports its own probe when nothing is within it,
so a state outside the threshold fails the comparison either way — and each manager keeps
its own cache, because a reading only means anything beside the probe that took it.

A probe is sized to its threshold plus a thousandth of a millimetre, which is enough to let
a state standing exactly at the threshold read its real distance rather than saturate. The
figure used to be 25 mm, which made the widest probe 145 mm instead of 120 and bought
nothing: both callers keep the comparison and throw the distance away.

Past the probe every state reads the same, which is why the introduce limit is a yes-or-no
and not a ranking: a state 130 mm clear and one a metre clear are both simply out of
range, and a rule that compared one overreach against another would be comparing two
readings that carry no distance.

Until this was fixed the probe was sized to exactly `--near-panel-mm`, and a saturated
reading passed the "at or under" test. Every state read as near, legs reported 100% in
range, and nearly every move came out `LIN`, except on legs planned after the first
fallback search had widened the probe.

Welds get no straight lead-in or lead-out of their own; linear motion near a weld comes from
this rule like anywhere else.

## Velocity profile

Every waypoint is a full stop, and each move runs **bang-bang**: each joint accelerates at
its limit until it either reaches its velocity limit or has to start braking. So the profile
is a triangle for a short move and becomes a trapezoid only once the velocity limit is
actually reached, at `d = v²/a`:

```
t = 2·√(d/a)      d ≤ v²/a     triangular, never reaches v
    d/v + v/a     d > v²/a     trapezoidal, cruises at v
```

Both give `2v/a` at the crossover, so the two branches meet continuously. A move is
coordinated — all joints start and stop together — so its duration is the slowest joint's.

Limits are set with `--joint-max-velocity` and `--joint-max-acceleration`, each taking
comma-separated values in joint order, or a single value applied to every joint. Defaults
are 2π/3 rad/s and 2.5 rad/s² for J1–J5, and 11π/9 rad/s and 11 rad/s² for J6.

**Time is no longer linear in distance**, which is the point. The previous model spread one
trapezoid across a whole phase with the ramps as a fixed *fraction* of each move, which
implied acceleration scaling with move length and made splitting a move free. Now splitting
costs real time — for a triangular move, √2 per doubling:

| 1.0 rad split into | 1 move | 2 | 4 | 10 |
| --- | --- | --- | --- | --- |
| Duration | 1.265 s | 1.789 s | 2.530 s | 4.000 s |

Expect emitted times to roughly double against the old model. Scheduling one sample study's
two transits both ways, they went from 1.940 s and 1.907 s to 4.604 s and 3.773 s — 2.18×
overall. The old figures were optimistic because they charged nothing for stopping.

`--linear-speed-mm-s` remains as a commanded tool-speed cap on `LIN` moves; the joint limits
still govern whenever they are slower. No Cartesian acceleration is modelled, because the
manifest supplies none.

`--stop-time-weight` sets how heavily a stop is charged in the time the optimiser scores
routes by, and nowhere else. Every waypoint is a full stop, so removing one nearly always
scores quicker, and the clearance penalty only has that saving to outweigh when a waypoint
holds the route off the parts. Each joint scores

```
(2v/a) * (d / D) ** (1 - w/2)     d <= D = v^2 / a
d / v + v / a                     d >  D
```

and the move takes its slowest joint, as the real timing does. At `w = 1` the first line
is the real triangular time, `2 * sqrt(d / a)`, and the two lines meet at `2v/a` for any
`w`. Where every move involved is too short to cruise, splitting one into `n` equal moves
really takes `sqrt(n)` times as long and scores `sqrt(n) ** w` times, the same at every
distance: two halves score 1.414x the whole at 1, 1.189x at 0.5 and 1.0x at 0, and `w = 2`
scores every such move alike. Moves that cruise score their real time. Where the whole move
cruises and its pieces do not, the ratio falls between the two. The score is subadditive
for any `w` in 0 to 2, so splitting a move never scores cheaper than making it whole.

Two simpler forms were tried and do not work. Scaling the acceleration limits leaves the
ratio at sqrt(2) whatever the acceleration, and a penalty that multiplies time sees no
difference. Blending toward cruise time, `cruise + w * (full - cruise)`, fades on short
moves, which have almost no cruise: at `w = 0.5` halves scored 1.37x at 5° but 1.28x at
90°. Cruise-only scores (shortcut's dense path, ranking raw solver routes) have no stops and
do not change.

### Joint 3 is coupled to joint 2

A linkage holds link 3 at a fixed angle to the floor as joint 2 moves, so the number the
robot's J3 register carries is not the relative rotation a URDF models. Measured against
this cell's own kinematics, link 3's elevation is a function of `q3 − q2` alone: it reads
the same at `(q2, q3)` of `(−0.3, −0.3)`, `(0, 0)` and `(0.3, 0.3)`, and rises from −22.9°
to +35.2° as `q3 − q2` runs from −0.6 to +0.6 rad. So the register reads `q3 − q2`,
increasing as the arm points up, and that is the value written to `waypoints.json` — in
radians, like every other joint there.

**Timing is a separate question.** The drive still moves joint 3 through the URDF's own
relative rotation, so its motion profile runs on `q3` unmodified, exactly like every other
joint. Only the output value is converted — planning, collision checking and timing all work
in the kinematic values throughout.

### Limits in the environment

The same figures are pushed into the Tesseract environment with
`ChangeJointVelocityLimitsCommand` and `ChangeJointAccelerationLimitsCommand`, and the
per-joint velocity is written into the URDF. This matters because Tesseract **synthesises
limits it was not given** — this cell previously came up with ±1.5 rad/s² on every joint,
which nobody specified and which is nowhere near the real machine. Anything reading limits
from the environment (a time parameteriser, say) would otherwise be working from invented
numbers. The gun joint keeps its placeholder velocity, since the manifest describes no
dynamics for it.

## Welds

At a weld locator the robot stops. The transit runs weld to weld and is free to curve away
from the panel immediately; there is no straight lead-in or lead-out. Per the brief the gun
is treated as stationary through the weld, and because the gun state defines a phase this
comes out as a phase boundary:

| Phase | motion | contact_allowed | gun_opening_mm |
| --- | --- | --- | --- |
| the weld itself — one waypoint, robot stationary | `LIN` | true | the opening the transit below was solved at |
| transit to the next locator | `LIN` and `PTP` phases, per [Linear motion near the parts](#linear-motion-near-the-parts) | false | chosen; `gun_opening_leave` tried first |

No motion is planned for the closing itself. The weld phase has a single waypoint, so its
`LIN` describes no move; it is where the opening changes. That waypoint is put back onto the
weld's imported pose after validation, while the transits either side end on the pose
shifted by `--weld-shift-mm`. A tour that ends on a weld gets one more single-waypoint weld
phase at the end of its last segment.

If the robot cannot stand collision free at the full shift, the shorter stand-offs between
it and the imported pose are searched, along the same line, and the clear one with the most
clearance is used instead (ties go to the larger stand-off). That pose then replaces the
shifted one everywhere: the transits end on it and the endpoint check reads it. Clear is not
assumed to be monotonic — backing off frees the tip but can put the throat into tooling — so
this is not a bisection:

1. scan the range every `--weld-shift-scan-mm` (0.5);
2. split every gap between two blocked samples in half, and again, until the spacing is at or
   below `--weld-shift-resolution-mm` (0.05). This carries on after something is clear,
   because the first window found need not be the best. A clear window narrower than the
   final spacing can still fall between samples and be missed;
3. in each clear window, climb from its best sample towards more clearance, halving the step
   until it is at or below the resolution. This finds the best point near that sample, not
   necessarily a narrower peak elsewhere in a wide window.

The log names every clear window and the stand-off chosen. If nothing is clear the weld fails
as before, diagnosed at the full shift. `--no-weld-shift-search` turns it off.

**The gun opening is searched the same way, along its own axis.** A weld's two openings
describe the **transits either side of it**, not a squeeze — the squeeze is not modelled at
all, the robot being stationary through the weld — which is why a study chains them, one
weld's `gun_opening_leave` being the next weld's `gun_opening_arrive`. Two cases leave the
arrival opening undecided: a locator that declares none, and one whose declared opening
places the robot nowhere. Both sweep the gun's travel with the same scan, gap splitting and
climb as above, at `--weld-opening-scan-mm` (10) down to `--weld-opening-resolution-mm` (1),
keeping the reachable opening with the most clearance.

An absent opening and a declared `0` are different claims and are told apart: absent is one
nobody has chosen, `0` is a weld made with the gun shut. They used to be the same value, so a
manifest missing the field silently planned the weld closed.

The two axes are searched in order rather than as one grid, and the order is the point. A
stand-off is invisible downstream — the waypoint is put back on the imported pose before
anything is written — while an opening is process data that ships. So the declared opening at
the declared stand-off is tried first and ships wherever it works, then the declared opening
across the stand-offs, and only then other openings. Only if no opening works at the chosen
stand-off are the two searched together, one stand-off sweep per opening on the coarse grid.
The log flags every weld whose declared opening was overridden. `--no-weld-opening-search`
turns it off, and such a weld then fails as it did before.

**The departure opening is not searched; it is written back.** It says which opening the
transit *out of* the weld is flown at, and that transit now chooses its own from a rotation
of several. So the declared value seeds that search as a preference, and once the transit is
solved the weld phase is corrected to what it was actually solved at. Otherwise the gun would
have to change at the moment the robot starts moving, rather than while it stands still at
the weld — the one place the change is deliberately not simulated. The arriving side needs
nothing done to it: a transit into a weld carries its opening on its own phases, and the next
segment corrects that weld the same way.

`contact_allowed` marks the phases where the gun is deliberately up against a panel. It
records intent: no margin is relaxed for those phases, so a weld whose gun tip genuinely
overlaps the panel geometry will fail to plan rather than be waved through. On the
re-exported sample study every weld locator does exactly that — the tip sits 24.9 to
76.6 mm inside `Assy_ST240_RH` — so those locators needed a negative
`--obstacle-clearance-mm`, before `--weld-shift-mm` backed weld poses off their panels and
`--weld-clearance-mm` gave the moves to and from a weld a margin of their own; see
[Clearance from the parts](#clearance-from-the-parts).

## The moving gun tip

The gun's joint is **angular**, not a linear stroke: 0.330 rad about an axis 499.8 mm from
the TCP on most of the studies to hand (529.8 mm on the rest), giving 164.2 mm (174.3 mm)
of electrode opening. Openings in the manifest are quoted in
millimetres, so every opening is converted through that lever arm, which is measured from
the manifest rather than hardcoded — the TCP sits 3.3 mm from both the fixed and the moving
electrode mesh, confirming it is the electrode gap and the right point to measure from.

Two approximations are accepted. A quoted opening is really the TCP-to-tip distance measured
along the TCP's z axis, down to the tip's lowest point — which the rounding of the tip puts
below its end — whereas this treats it as the chord swept by the TCP. Measured against the
tip mesh the two disagree by 0.5%: 0.26 mm at a 50 mm opening, 1.1 mm at full stroke, which
is far inside the tens of millimetres of error already present in the convex geometry.
Openings are clamped to the joint's travel, since an opening at full stroke converts to a
hair past the limit.

**The tip is a state variable, not an IK variable.** The gun joint branches off the chain at
the wrist, so it is not part of the kinematic group and inverse kinematics cannot touch it —
but it is set alongside the robot joints on every state, and each phase is planned with the
tip where that phase will actually hold it. Before this it sat permanently closed regardless
of what any phase asked for.

Where the tip sits genuinely decides what the robot can do. Sampling 600 random poses, 16
changed collision state with the gun — **in both directions**: some are blocked closed and
clear wide open, others the reverse. So a destination can be unreachable at the opening the
robot arrives with, and the transit planner plans over several of them. `--min-gun-openings`
(5) make up the rotation phase one deals its runs round; `--extra-gun-openings` (3) more
are held back from it, for the detour to walk leg by leg. Both are drawn in preference order — the opening the
robot departs with, the one it has to arrive holding, then closed, widest and half open,
then bisections of the widest range nothing has been tried in yet, rounded to
`--gun-opening-round-mm` — and an opening that repeats one already offered, or that puts a
pose of the leg in collision, is skipped without counting against either total. The two
numbers therefore count openings that can be planned at rather than openings proposed.

**A narrow gun is worth something, so it is priced.** A wider opening is neither a
collision nor slower, so nothing in the search prefers a narrow one — and the clearance
penalty actively prefers a wide one, since swinging the tip out of the way is the cheapest
clearance there is to buy. On the shop floor the preference runs the other way: a tip
further open is more of the gun in places nobody measured and a wider gap between the cell
as planned and as built. `--gun-opening-weight` (1.5) is what a second counts as with the
gun at full travel against 1x with it shut, linear in between, and it multiplies the whole
penalised cost of a route rather than just the part the clearance penalty added — a
transit nowhere near the panels would otherwise have nothing to scale and could open the
gun for free. It decides between candidate routes found at different openings and nothing
else: wherever the opening is fixed it is the same factor on both sides of every
comparison and cancels, so the refinement passes are untouched. 1 switches it off.

**The opening is chosen twice: once to find the route, once to fly it.** Everything above
picks an opening in order to *find* a route, and a clear straight move is simply taken at
the first opening that clears it. Once the route is fixed the opening is still free, so
`--retune-gun-openings` (4) is a pass over each leg once it is found and reduced, at the
end of the search: the same screened
preference order, each candidate validated along the *whole* leg rather than at its ends —
the tip is part of the machine that has to fit, so an opening both endpoints are clear at
can still foul something halfway — and then priced with the weight above. The cheapest
wins, ties keeping the opening the leg was planned at, and the route itself is never
re-planned. The shortcut and polish, deferred until every segment is searched, then run at
whichever opening this chose -- and the stand-off trials inside them may move it again.
0 leaves each leg where it was found.

Each run is checked and priced under the profile it will actually be flown under, rather
than having it re-derived from the band. The route is fixed by this point, so travel,
ramps, the tool speed cap and the crossing count are the same at every opening and cancel
out of the comparison; what genuinely varies is the clearance penalty, which reads the tip
where the gun has put it, and the weight above. Re-deriving would break that, because the
band moves with the gun — the clearance a state reads depends on where the tip is — so the
*profiles* would become a function of the opening and feed back into the comparison as
though they were a real difference between one opening and another.

**Phase one chooses between openings rather than working through them.** Its runs are
spent whichever way they go, so they are dealt round the rotation, one opening each and
back to the first when it runs out, and the cheapest solution of the whole set ships
whichever opening it came from — a tie going to the earlier opening, which is the one the
robot already holds. The old order gave the entire phase to the first opening and reached
the second only once the first had failed outright, by which time most of what the transit
had to spend was gone.

**Phase two is no longer a stage of a transit.** The reserve of openings is walked by the
detour below, leg by leg; phase two survives as the "any route" search inside the Cartesian
recut's gap joins, and its budget is what the detour's traverse spends.
Changing the gun is a real operation on the machine, so a single opening for the whole
transit is always preferred; only when none works does the gun change, and then only at a
pose the robot is stationary at. Each leg is planned at one opening, the gun not changing
partway through a move.

**A transit with no direct route is retried as `w1 -> f1 -> f2 -> w2`.** `f1` is the start
locator's own fallback pose and `f2` the end locator's, each a place to stand just clear of
the pocket that end sits in — so the route is two extractions with a traverse between them,
and it is what runs where a second, longer OMPL phase used to. That phase asked the same
planner the same question again, from a new seed at a gun opening it had not reached; but a
transit that has beaten the straight move, every phase-one run and the Cartesian tree is not
one waiting for a longer look at the same space. It is one whose two ends cannot see each
other, and the answer to that is to stop asking for one move. Nothing was given up by the
swap: the openings that phase would have walked are walked here per leg.

**Each leg gets the solver that suits it.** The leg between a locator and that locator's own
fallback goes to the Cartesian tree alone. The tree steers along the tool's own straight
line, which is the shape a pull-back out of a pocket has; OMPL samples joint space uniformly
with nothing drawing it into the gap beside the fixture, so there it is both the slower
solver and the one likelier to come back swinging the gun across the panel. The leg between
the two poses runs through open air and gets the straight chord and then the joint solver,
on phase two's budget (`--phase-two-max-runs` runs of `--phase-two-solve-seconds`) at one
opening at a time. It does not get the Cartesian tree: a tool-line edge cannot turn a
wrist, and the two locators of a transit need not share a wrist branch.

**The extractions are settled first, and a solved leg is never re-solved.** They are the
constrained legs, so a failure there points at one pose rather than at the detour as a
whole, and settling them first means the traverse is offered openings an extraction has
already been shown to fly at. Each leg then walks the openings led by those its neighbours
hold, so no gun change is introduced where none is needed, and the first that carries it
settles it. Consecutive legs at one opening are joined and refined as one route — the corner
at the pose between them is exactly the kind the refinement passes exist to cut — so a
detour the gun never changes on ships as one leg, not three. What the commitment costs is
coverage: a leg that flies at no opening ends the transit rather than sending the search
back to re-derive a pose, and the failure names the leg and how many of the three were in
hand. A fallback pose inside the joint 5 stop band cannot change the gun, so the legs either
side of it are locked to one opening between them; two such poses lock the whole detour to
one.

**Each pose is looked for in two places, both starting at its own locator.** First out along
that locator's retreat axis — the direction pointing into the gun's own bulk, which is the
way out of the pocket rather than deeper into it — and, where that finds nothing, out from
the same locator towards where its nearest neutral pose puts the tool. Both step outward
`--fallback-step-mm` at a time. The arrangement before this walked a single list — retreat
from the start, retreat from the end, then a line out of the midpoint — and offered the
results as interchangeable candidates for one via, which made the end locator's extraction
the proposed remedy for a start locator that could not be backed out. They were never
alternatives.

**A walk runs the whole line and keeps the airiest pose on it.** It stops early only where a
candidate is reachable, collision free and `--fallback-distance-mm` clear, which is good
enough by definition; otherwise it keeps stepping and returns the highest-clearance pose it
found. That figure is where a walk may stop, not what it demands, and the difference is the
whole of it: a weld pose sits a few millimetres off its panel, so in a tight cell nothing
within reach of the pocket is 100 mm clear of anything. Measured on Path 2's
`73078-11-R_3t`, across the 65 states the Cartesian tree had already validated around that
locator, the best clearance anywhere was **35.7 mm** and not one reached 100 — so every step
of the retreat walk was refused as too close and the pose that shipped came from the neutral
walk instead, 1.44 m away and 106° off the retreat axis. The gun does come clear backing out
of that weld; it does not come 100 mm clear.

**A single missed inverse-kinematics solve no longer ends a walk either.** It used to, on
the reasoning that everything further along the line was unreachable too — sound for a walk
heading radially outward, and wrong for a retreat axis, which runs nearly tangential to the
reach sphere. On that same locator, 440 mm along it moves the tool from 2450 mm to 2441 mm
from the shoulder while tree nodes in the same cell reach 2616 mm, and the walk gave up one
step short of where the next segment's locator found 109 mm. A run of misses totalling 200 mm
is what now calls a direction exhausted; a step in contact resets that run, since a walk
starts inside a pocket and is expected to begin blocked.

This matters beyond the pose itself, because the fallback decides where the Cartesian tree
may look: the extraction's sampling box is the locator-to-fallback box inflated by
`--cartesian-margin-mm`, so a fallback across the retreat axis leaves the search almost no
room in the one direction that gets the gun out. On the failed leg, at the 200 mm margin then
in force, only 26.8% of samples had any component along the retreat axis and 0.18% fell
within one extend of the locator, and the tree rooted at the weld reached 26–60 nodes against
794–1071 for the one in open air.

The margin is now 300 mm. What it really bounds is how far the tool may be backed out of a
pocket: 200 mm let that box reach 266.6 mm from the weld along its own retreat axis, and 300
reaches 370.9 mm, so a pocket deeper than the box is a leg no budget can solve. The cost is
volume — 1.18 to 2.03 m³, taking the share of samples within one extend of the locator from
0.18% to 0.10% — and that cost is only real where the near region still has something to
give. On this leg it did not: the start tree's nodes sit a median 6.7 mm apart and the goal
tree's 26.7 mm, against an extend of 80 mm, so both had already covered their own regions far
finer than one extend and samples landing there bought nothing.

The box is a hard wall and not a preference, which is why that figure decides an extraction.
A steer travels at most one extend from a node the tree already has, so every node it ever
grows lies in the convex hull of the two endpoints and the box — and the box contains them,
so the hull is the box. Nothing can walk the tool further out of a pocket than the margin
allows, however long the search is given.

So there is a **second box**, drawn round the panels and tooling rather than round the leg,
each face `--cartesian-wide-box-mm` (300) clear of that geometry. Only the detour's
extractions ask for it, and only a seed that follows a failure at the same gun opening gets
it: an ordinary extraction comes out of its pocket on the first seed and pays nothing, and a
failed seed is the only evidence there is that the near box is the wrong shape. What is
sampled is the smallest box enclosing it and the endpoint box, rather than it alone — a box
round a fixture need not
contain the leg's own ends, and a search whose samples never come near the place it has to
reach is worse off than one with no extra room at all. The premise is that a long detour is
sometimes the only way round and its shape cannot be guessed beforehand, which is exactly
what a box drawn round the straight line forbids; measured on the failed leg, 2.03 m³ against
9.12 m³, and on another cell the fixture box is 9.34 m³ with every locator inside it.

Two things it is not. It is not a reach model — much of it lies beyond the arm — and that is
affordable only because a sample is a direction and not a destination: the steer moves one
extend from a node it already has, so a target the arm could never stand at costs one steer
and no more than any other. And it is not free of dilution; it takes the share of samples
landing within one extend of the locator from 0.10% to 0.026%. That is normally the whole
argument against a wider box and it is not one here, the near region being saturated
already. Measuring the fixture costs a pass over the statics' prepared hulls — 1.8 s on a
7051-shell cell, 4.8 s on a 128 MB one — paid once per run and only where a seed has
actually failed. `--cartesian-wide-box-mm 0` leaves the second box out.

`--fallback-poses` is how many of the two ends get a pose. A transit has two ends and each
has one fallback, so 2 is every pose there is and anything higher is read as 2; the cap is
applied while the search runs rather than to the list it produces, because each walk solves
inverse kinematics at every step it takes for as long as its line lasts, and a cap that
only hid the pose afterwards would save none of that time. 1 asks for the start end's alone,
which still leaves one leg reaching all the way into the end locator's pocket. 0 looks for
none at all, and a transit with no direct route then fails rather than detouring.

**The departure opening leads because it is already in force.** Using it costs no gun
change at the start of the move, and it is the state the robot was proved to stand at the
departing locator in. The arrival opening is still tried second. The order used to put a
weld's arrival opening first, on the grounds that the weld pose was only ever checked in
it; that holds for the destination, but a transit has to leave its start as well as reach
its end, and the same argument applies there.

**Every pose the leg is pinned to is screened as the list is built**, for the same
reason: both endpoints, and the fallback pose where the route goes through one. Validity at
a given opening is a contact query apiece; letting OMPL find out costs a whole solve, and
every further run at that opening rediscovers it just as slowly. A rejected opening is
logged with its reason — a microsecond screen would otherwise pass in silence where a
failed OMPL run announces itself at length — and the list is filled from further down the
order in its place.

A weld's openings are process data and are never overridden — if the robot cannot reach the
pose at the opening the weld schedule states, that is a failure, not a wider gun. An
ordinary via carries no such requirement, so opening or closing the tip to get there is
legitimate and is tried.

The tip's contacts with the rest of the gun, with J5 and J6, and with the link joint 3
drives are excluded from collision checking. Swinging through some 170 mm of travel
inevitably brings it against its own machinery,
those readings say nothing about whether a move is safe, and leaving them in makes the gun
uncloseable in most poses. The wrist links are found by walking up from the link the gun is
bolted to rather than by matching names.

The gun's motion **during** a weld is deliberately not simulated. The robot is stationary
while the opening steps from arrive to leave, the tip's own travel is clear by inspection,
and not simulating it is what keeps the weld from needing the panel collisions switched off.

## Clearance from the parts

`--obstacle-clearance-mm` sets how close the robot and gun may come to the static objects
before it counts as a collision. It is a Tesseract pair margin, so one number covers all
three intents: **positive** keeps that much clear air, **0** means touching collides, and
**negative** tolerates that much overlap. Verified on the weld study by measuring the true
closest approach along the emitted path — at 0 the route skims to 0.5 mm, at 25 it holds
25.6 mm.

Tightening it costs planning time and can make a transit impossible, since it shrinks the
free space the sampler has to work with. It applies to every moving-link/static-object
pair; self-collision continues to use `contact_ok_distance_mm`.

If a pair is already closer than the requested clearance in the start pose, that pair is
held to the distance actually available there and the run says so, rather than declaring
the start state invalid and refusing to plan at all.

The re-measurement is done one pair at a time, in a scene holding only the two links
involved, and the probe distance backs off from 50 mm to 10 mm to 2 mm if Bullet cannot
allocate for it — raw concave meshes run to millions of triangles here, and a mesh-against-mesh
test at a wide probe builds a contact manifold per candidate triangle pair. Narrowing the
probe only ever makes the answer more conservative, since a pair nothing is found near is
treated as clear at the probe used. If no probe succeeds the pair keeps its default margin
and the start-state check has the final say, rather than a distance being invented for it.

**There is no longer a linear zone at a weld.** A weld used to lead in and out along a
fixed direction in the locator's own frame, for a fixed distance. Every millimetre of it had
to be clear along that one direction with no freedom to curve, which a weld set deep in
panelling may simply have no room for — the symptom was a segment failing partway along a
300 mm linear move. The transit now runs weld to weld and can curve away from the panel
immediately; straight running near the panel is found by measuring the route, in
[Linear motion near the parts](#linear-motion-near-the-parts).

Note that `--weld-shift-mm` still backs the tool off along the locator's **z**. If z is not
the panel normal for these welds then the shift is sliding the tool along the surface rather
than off it, and wants revisiting.

### The clearance a weld pose has earned

A transit with a weld at either end is planned at `--weld-clearance-mm`, 0 by default,
because the gun has to be able to reach the panel it welds. But `--weld-shift-mm` has
already backed that weld 5 mm off its panel before planning, and the imported pose is
restored for export — so the pose the robot actually stands at has real air around it, and
the shift costs nothing in the output. Nothing was reading that figure. The planners were
told the whole transit could graze a panel, and `--scoped-weld-clearance` then took the
difference back afterwards, in a check the planners cannot see.

`--earned-weld-clearance` (on) closes that from the generous side, and is now the **only**
margin in force. Each transit is planned at the tightest clearance its own weld poses
actually have, less `--weld-clearance-slack-mm` (1), clamped into `[--weld-clearance-mm,
--obstacle-clearance-mm]` — so it only ever moves the margin towards the cell's own and
never past it. Measured over ten studies' shipped logs, 37 weld placements read:

| study | welds | min | median | max |
|---|---|---|---|---|
| Path 1 | 2 | 2.7 | 5.6 | 5.6 |
| Path 2 | 2 | 5.6 | 5.6 | 5.6 |
| Path 3 | 3 | 4.5 | 5.6 | 5.6 |
| Path 4 | 2 | 4.5 | 5.6 | 5.6 |
| Path 5 | 3 | 4.5 | 5.6 | 5.6 |
| Path 6 | 2 | 4.5 | 5.6 | 5.6 |
| Path 7 | 4 | **0.1** | 5.4 | 5.5 |
| Path 9 | 11 | 3.2 | 5.2 | 5.5 |
| 260R2 Problem Path | 3 | 4.3 | 4.8 | 5.4 |
| Good 240R1 Spotweld | 5 | 4.3 | 5.2 | 5.4 |

So on most legs the margin moves from 0 mm to about 4 mm, and the clamp is what handles the
rest: Path 7's weld at 0.1 mm earns nothing and its transits come out exactly as they do
today, which is the right answer — there is no air there to plan with.

What this buys is mostly search rather than refusals. One Path 3 segment had 3698 states
refused by the scoping: every one is a state the sampler was told was legal, spent time
reaching, and keeps going back to, because nothing it can see says otherwise. The refusals
reported as `returned a route that is not clear under this cell's own check` were the
visible tail of the same thing — on Path 1's run of 2026-11-10, all five refused routes
named the scope, and that one segment refused 3095 states.

**One figure was never read, and that is why this took two attempts.** The reading is taken
at the openings the leg will be flown at, and nothing checked whether the pose was actually
*in* the part at one of them. A penetration is a finite negative number, so it won the
minimum outright and the clamp pulled the margin back to the declared 0. On Path 1's
`via114 -> 73050-01-R_2t` the via is placed with the gun shut, so the openings consulted are
0 mm and 25 mm; at 0 mm the weld pose is 6.4 mm *inside* a panel — an opening the rotation
screens out for exactly that reason, so the leg is never flown at it — and at its own 25 mm
it reads +2.7 mm. The leg earned 0 mm where it should have earned 1.7. The log line below
only prints when the margin beats the declared figure, and it had **never appeared in a run
of any study**. Such an opening is now skipped and the report says how many were.

`--scoped-weld-clearance` and `--weld-clearance-radius-mm` are **gone**. The scope confined
the relaxation to within 50 mm of each weld and had `Cell.in_collision` restore
`--obstacle-clearance-mm` beyond it — in Python, where the planners cannot see it, which is
what made a route legal to the sampler and refused by the cell. With the margin earned there
is nothing left to take back: the planners are handed one figure, the refinement passes work
to it, and the cell's own sweep judges against it.

What guards the rest is the clearance penalty, which is a price rather than a floor: the
stepped curve charges 200x at touching, 40.75x at 2 mm, 8.90x at 4 mm and 1x at 10 mm, so a
near-panel stretch is expensive where an alternative exists and permitted where none does.
The evidence that this is enough is what the routes actually do. The leg that shipped from
that Path 1 segment is three points, reading 120.0 mm, 52.6 mm and 2.7 mm — the last being
the weld itself — at penalty factors 1.00, 1.00 and 23.58. The only near-panel point on it
is the weld, and polish's reported "1% better" over 282 attempts is a route with nothing
left to gain rather than a pass that could not move it.

The reading is taken at the openings the leg is flown at, and at every weld pose for each of
them: the gun is a state variable the anchor does not carry, so the same pose reads
differently as the tip swings, and a leg holds one opening across both of its ends at a
time. The rest of the gun rotation is left out deliberately — a wider opening that reads
tighter at an endpoint is screened out by the endpoint check that already exists.

It is not a guarantee. The reading is at the endpoints, and a transit's tight spot is often
neither of them: a weld's 5 mm is usually the electrode against the panel it welds, while a
pinch halfway along is the gun's throat against tooling beside it. A leg whose only route
ran under the earned figure fails or detours instead. What bounds that is the clamp: the
margin is never stricter than `--obstacle-clearance-mm`, which is what every leg with no
weld on it already flies to. Locator placement is untouched, there being nothing measured to
derive a margin from until a locator has been placed.

Removing the scope also removed most of the machinery that made it cheap. `Cell` no longer
clones a contact manager held to the scope's floor to answer two questions on one test,
because there is only one question: the contact test at the margins in force. The per-state
collision cache is independent of all that and stays.

### Penalising low clearance

A collision check is a hard yes/no, so a move clearing a panel by half a millimetre is as
legal as one clearing it by half a metre — and the shortest route almost always hugs the
obstacle. The clearance penalty turns proximity into cost instead, applied to *time*.

**There are two curves and the stepped one is the default.** `--stepped-penalty` is on, and
while it is, every `--clearance-penalty-*` option below is ignored — `--no-clearance-penalty`
still turns all penalties off. The stepped curve is given as a rate rather than as a shape:
`--stepped-penalty-multiplier` at touching, falling by `--stepped-penalty-step-factor` every
`--stepped-penalty-step-mm` of extra clearance, reaching 1× at `--stepped-penalty-zero-mm`.
At the defaults — 200× at touching, ×0.2 per 2 mm, spent at 10 mm:

| Clearance | 10 mm | 8 mm | 6 mm | 5 mm | 4 mm | 2 mm | 0 mm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Factor | 1.0× | 1.25× | 2.53× | 4.50× | 8.90× | 40.75× | 200× |

Below zero clearance it continues as a straight line of the same gradient, 160.19× per mm,
rather than letting the exponential turn a deep penetration into a number that swamps every
other term. That region is the collision margins' business, not the penalty's.
`--stepped-penalty-zero-mm` is also how far the proximity query has to see, so lowering it
speeds planning up.

With `--stepped-penalty false` the power curve runs instead: no penalty at
`--clearance-penalty-max-mm` and beyond, a second at `--clearance-penalty-min-mm` and below
costing as much as `--clearance-penalty-multiplier` seconds in open air, and
`x` raised to `--clearance-penalty-exponent` on the span between them, stretched to fit. At its own
defaults — 1× at 100 mm rising as `x⁵` to 8× at 0 mm:

| Clearance | 100 mm | 50 mm | 25 mm | 10 mm | 5 mm | 0 mm |
| --- | --- | --- | --- | --- | --- | --- |
| Factor | 1.0× | 1.22× | 2.66× | 5.13× | 6.42× | 8× |

Both ends are fixed whatever the exponent is, so the peak does not move while the shape is
tuned; the exponent only decides where along the span the curve can tell one clearance from
another. Either curve saturates at its peak rather than continuing to climb; without that
the pass would spend its whole budget fighting over the last millimetre of a clearance
already as bad as it is allowed to get.

The penalty is a *preference*, not a safety mechanism — what the robot is forbidden to do is
still set by `--obstacle-clearance-mm`. The two are complementary: a
hard clearance makes poses illegal and quickly makes a cell unplannable, whereas the penalty
makes them expensive, which is the better tool for "prefer standoff".

Measured on the sample study at a 5 s shortcut budget, sampling the executed path every 1°:

| | Closest approach | Samples inside 50 mm | Travel |
| --- | --- | --- | --- |
| `--no-clearance-penalty` | 0.02 mm / −7.58 mm | 116/406 and 68/115 | 7.45 m / 3.22 m |
| default penalty | 42.9 mm / 48.8 mm | 5/413 and 2/172 | 6.91 m / 4.74 m |

The cost is throughput: a clearance query is cheap in isolation (0.24 ms against 1.04 ms for
a collision check, because only the 18 robot-against-cell pairs are ever considered) but it
is paid per sample, and scoring candidates roughly halves the number of shortcut attempts
that fit in a budget. Raise `--shortcut-seconds` to compensate.

`--clearance-penalty-cutoff-mm` truncates the shallow end of the power curve so the query
looks no further, leaving the rest of the shape unchanged. It does nothing under the default
stepped curve, which is bounded by `--stepped-penalty-zero-mm` already. Truncating
necessarily introduces a discontinuity — on the power curve at its defaults a 20 mm cutoff
steps the factor straight from 1× to 3.29× at 20 mm — which is inherent to the request
rather than a defect. On this cell it saved
nothing measurable, since the query is already dominated by fixed overhead rather than by
how many pairs fall inside the margin.

Implementation note: the clearance query runs on a **clone** of the planning contact
manager, whose default margin is driven to −1 m and whose robot-against-static pairs are
widened to the probe distance. Widening the planning manager's own margins instead would
make every near miss read as a collision. The clone was checked against an independent
measurement — a hard 60 mm obstacle clearance, which makes the planning manager itself
report distances — and the two agree to 0.01 mm from 5.6 mm out to 29.6 mm.

## How precise the collision geometry can be made

The false gun/base contact is a hull artifact, confirmed rather than assumed: the deepest
reported contact point sits at world (−1551, 1897, 26), and a ray-parity test against the
raw `robot_base` triangles puts that point **outside** the solid on every axis tried, with
the nearest real material 7.8 mm away. The hull of `robot_base` shell 0 (5792 vertices
collapsing to 39) bridges a void the gun tip is sitting in.

Splitting on connected components cannot fix that — it separates *parts*, and this is one
part that is not convex. `--hull-cell-mm` therefore adds a second stage: a shell whose mesh
fills less than `--hull-fill` (0.85; it was 0.75 when this was measured) of its bounding box
is cut into cells of roughly that size and each cell hulled separately. Each triangle lands
in one cell and that cell's hull contains it, so no padding is needed to avoid a seam --
`--hull-cell-overlap` is 0 by default. Measured against the 7.1 mm ground truth:

| `--hull-cell-mm` | shells | gun/base reads | check |
| --- | --- | --- | --- |
| 0 (off) | 306 | −62.6 mm | 3.8 ms |
| 300 | 1749 | −62.6 mm | 17.7 ms |
| 200 | 3094 | −62.6 mm | 20.6 ms |
| 120 | 5816 | −62.0 mm | 59.8 ms |

**It does not fix this cell, and the cost is severe.** The void being bridged is about
8 mm across, so resolving it needs cells of that order — which would mean hundreds of
thousands of hulls. At 300 mm the weld study already fails to plan at all, because the
slower checks starve the sampling planner of its time budget. Leave it off unless a
particular cell has a large open feature (a gun throat, a deep fixture pocket) that a
single hull is closing off, which is the case it was built for.

### The cell can only be as fine as the triangles

Cutting a shell into cells sorts whole triangles into buckets, so a shell tessellated more
coarsely than the grid cannot honour the cell size it was given: a flat fixture face
exported as two triangles metres across produced a metres-wide hull no matter how small
`--tooling-cell-mm` was set. That is the same defect as measuring focus distance from a
centroid, on the other side of the fence — and it silently capped how much good any of the
refinement controls could do.

Triangles longer than a cell are therefore bisected down to it first, splitting the longest
edge at its midpoint and replacing the triangle with the two halves, repeatedly. The new
vertex sits on an existing edge, so the subdivided mesh occupies **exactly** the same
space as the original — the hulls built from it can only get tighter, never inflate. On a
2 m plate at a 100 mm cell the largest resulting hull spans 265 mm instead of 2828 mm, and
the surface area is unchanged to the last digit.

Bisecting one edge rather than all three costs two triangles per pass instead of four, and
keeps CAD's long thin triangles from being shattered: a 1000 x 1 mm sliver becomes 81
triangles rather than 256. It leaves hanging nodes where a split triangle meets an unsplit
neighbour, which does not matter here — the pieces only ever reach a hull builder, which
reads points and cares nothing for topology, and the watertightness tests all run earlier
on the whole shell.

Two consequences worth knowing:

* **Shell counts on coarse geometry can rise sharply**, because the cell now means what it
  says. A part that used to be capped by its own tessellation is not any more. The fill
  gate below still keeps solid, well-hulling parts out of it entirely, and outside the
  focus radius the coarser far cell applies, so the growth lands where the accuracy was
  actually wanted.
* **The cached geometry is invalidated** for every link being refined, since the same cell
  now yields different shells. Links with no cell set keep their existing cache entries.

Subdivision stops at 800 000 triangles per shell, which degrades to a coarser result rather
than a wrong one.

### When a hull refuses a weld

The gate above and the cell sizes below are guesses made before planning starts about
which shells are worth refining. A waypoint the planner cannot reach is that guess being
caught out, and the program now answers it directly rather than printing a hint.

A locator fails when the collision check rejects every pose that reaches it. The check
reads hulls, which claim every hollow they span, so the refusal may be the approximation
and not the cell — on the castings here a hulled link has read 23.4 mm of penetration where
the raw meshes read 6.1 mm of real overlap. So the blocking pair is re-measured against the
raw concave CAD, and where that says the pair is clear, the hull that read otherwise is cut
finer and every locator is placed again. `--recut-blocking-hulls false` switches it off.

What makes this cheap is that the hull is *named*. A contact reports `subshape_id`, the
index of the convex piece it hit within each link, and that piece's own triangles are in
the prepared OBJ — they are what Tesseract builds the hull from. So the piece is re-cut
where it stands in the file and every other group is copied through. Lowering a link's
`--<category>-cell-mm` instead would refine thousands of hulls to fix one: measured on a
panel shell, a 20 mm cell gives 901 hulls and a 5 mm cell 15508, against **+7 hulls** for
re-cutting the single piece that was in the way.

| what is re-cut | hulls before | hulls after |
|---|---|---|
| one blocking piece, a 21 mm box, at a 10 mm cell | 1 | 8 |
| the same piece at 5 mm | 1 | 46 |
| the same piece at 2 mm | 1 | 378 |
| the whole shell it belongs to, 20 mm cell -> 5 mm | 901 | 15508 |

The error runs the safe way. Each piece is hulled from triangles the original group also
held, so the union of the pieces is contained in the hull it replaces and every triangle is
still inside one of them: a re-cut can stop reporting a contact that was never there, and
cannot stop reporting one that is.

Nothing is re-cut on a hull reading alone. A pair whose raw geometry really is too close is
the study being wrong and no cell size answers it; a pair that could not be measured is not
evidence either way. Both are reported and left alone — which is also what stops the pass
walking a hull down to `--recut-floor-mm` for a refusal it was never going to fix. Each
attempt halves the offending piece again, up to `--recut-attempts`, and a piece already too
coarsely tessellated to divide says so rather than being asked twice.

### Spending the refinement where it matters

A shell is only refined at all if it fills less than `--hull-fill` of its bounding box.
That gate was inert: `hull_fill` judged watertightness on raw triangle indices, and CAD
tessellation duplicates vertices along shared edges, so **every** shell in the sample cell
read as an open surface and scored 0.0 — 0 of 6 panel shells and 0 of the first 200 fixture
shells were watertight, against 3 and 185 once the vertices are welded. The threshold was
therefore never comparing anything, and `--hull-cell-mm` was on or off for a whole link.
Watertightness is now judged on welded indices.

That fix does not change which shells get refined here, and it is worth being clear that
raising `--hull-fill` will not either: with real fills measured, the panel's shells sit at
0.000 and the fixture's at a median of 0.005, so they are far below any threshold worth
setting. Every shell in both is refined at 0.75 already. The threshold is the right control
for solid, well-filled parts — 14 of the gun body's shells and 12 of `robot_link3`'s score
above 0.9 and are correctly left alone — but for panelling the control that matters is the
cell size.

Cell size is set per *category* — `--robot-cell-mm`, `--gun-cell-mm`,
`--tooling-cell-mm`, `--panel-cell-mm`, each falling back to `--hull-cell-mm` when it is
not given. The categories come from the manifest, not from the CAD names: the first device
is the robot, any later one is the gun, and every static object already carries a
`category` of `panel` or `tooling`. That matters because the links do not all deserve the
same treatment:

* **Panelling** is concave precisely where the gun reaches, and wants the smallest cell
  the check time will bear. On the sample panel, `--hull-cell-mm 25` takes it from 6 shells
  to 1958 and `8` takes it to 10052.
* **Tooling** is large and mostly open, and wants refinement near the panels but not the
  triangle budget of the whole frame. Refinement runs *after* `--max-shells`, so the cap
  stops bounding anything once it is on: at 25 mm the sample fixture goes from 1136 shells
  to 45222, and that is paid on every collision check for the rest of the run.
* **The gun body and moving tip** are convex where they come close to anything, so
  refining them buys accuracy nowhere and costs shells everywhere.
* **The rest of the arm** never approaches the parts closely enough for hull error to
  decide anything.

So a sensible split is aggressive on the panels, moderate on the fixture, and off on the
gun and arm:

```
--hull-cell-mm 0 --panel-cell-mm 8 --tooling-cell-mm 60
```

### Splitting panel cells at bends

A cell limits how far a hull can bridge, not whether it does. A cell that happens to hold
the flat stack around a weld and the slope rising out of it hulls to a wedge filling the
corner between them — which is where the electrode goes. On one ST240 panel a 20 mm cell
did exactly that: the gun sat 2 mm inside the hull and 5.3 mm clear of the real sheet.

`--split-panel-bends` (on by default) re-splits the panel pieces inside the weld radius
wherever they bend:

1. A piece's **thickness** is the spread of its vertices along the direction it mostly
   faces (the principal axis of its face normals, sign ignored, so both faces of a sheet
   agree). A hull stands off the sheet by no more than that. A flat 2t stack reads
   1.5–1.9 mm.
2. A piece thicker than `--panel-bend-mm` (3) is halved by which way its faces point, so
   the flat part and the slope separate and the cut lands on the corner, fillets included.
   Where both halves face the same way — a channel's two walls — it is cut across instead,
   at the widest gap. Each half is measured again, at most five levels deep.
3. The fragments are rejoined wherever the union is still flat to `--panel-bend-mm`.

Both faces of the sheet count, because the electrodes close on it from either side. What it
does not catch is bridging within the plane of a flat piece, such as over a hole. Keep
`--panel-bend-mm` above the thickest stack of sheet, or every flat piece reads as bent.

The extra hulls only appear where the sheet bends, so a coarser `--panel-cell-mm` with
bend splitting can cost fewer hulls than a fine cell without it. On the whole ST240 panel,
split on an even grid: 20 mm gave 546 hulls and overlapped the gun; with bend splitting it
gave 892 and cleared it by 5.2 mm; 40 mm with bend splitting gave 505 and cleared it by
3.0 mm.

### Refining only where the geometry gets close

Cell size is a blunt control: it refines a whole link, and the far side of a fixture costs
exactly as much per shell as the face the gun reaches into. Close proximity is a local
business, so refinement can be confined to a radius around the features that matter, with
a coarser cell beyond it -- `--far-cell-mm` and its per-category forms, an absolute size --
so the geometry out there is still followed, just coarsely.

Both settings rest on the same fact: a source mesh is stored in the coordinates it was
captured in, and the link's own origin is applied in the URDF rather than to the file. So a
world position out of the manifest is directly comparable with a mesh's vertices, and no
transform is involved.

* `--shell-split-weld-prox` focuses **the panels and the tooling** on *the gun, as it sits
  at each weld*. A weld locator is a TCP pose and the gun is rigid with respect to the TCP,
  so the gun's own surface can be placed at every weld and used as the focus. The weld
  point alone is the wrong thing to measure from: the C-frame reaches a long way back past
  the electrodes, so tooling the throat has to swallow sits outside any radius drawn around
  the weld, and that radius refines the wrong side of the part. The radius is therefore a
  distance from the gun's surface and can be much smaller than one drawn from the weld.
  Static objects never move, so those placements stay where they are put.
* `--shell-split-tcp-prox` focuses **the gun body and the moving tip** on the tool centre
  point. The gun and the TCP are rigid with respect to each other, so a radius in the
  capture frame stays meaningful wherever the arm carries them — which is what makes this
  work for a moving link, where a weld position would not. Allow for the electrode stroke
  as well as the approach: the tip travels up to some 170 mm relative to the body, so a
  radius measured from the captured TCP has to cover the opening range too. It needs
  `--gun-cell-mm` above 0 to do anything, which it is by default (60).

**The arm has no equivalent.** It has no fixed feature worth focusing on, and it is the one
category that never comes near anything, so it refines everywhere — which, at
`--robot-cell-mm 0`, means not at all.

Two details are load-bearing:

* The near and far sets are disjoint: a triangle is refined finely or coarsely, never
  both. They used to overlap by a cell, on the theory that a seam would be a hole; it is
  not, since whichever set a triangle lands in, that set's hull contains it, and the
  overlap hulled the material just outside the radius twice, directly over the weld.
* `--far-cell-mm 0` makes each far region a single hull. That is coarser still, and a
  hull of everything far can bridge back *across* the near region: safe for collision, but
  it can wall off a legitimate approach to the weld. The defaults grade the cell instead
  (`--far-cell-mm` 300, and per category, e.g. `--panel-far-cell-mm` 40).

Two things about how the distance itself is measured:

* **It is measured to a triangle's bounding box, not its centroid.** Tessellation produces
  triangles of wildly different sizes — a flat face on a fixture can be two triangles
  metres across — and a centroid says nothing about where such a triangle reaches. On a
  2 m triangle with a corner sitting on the weld, the centroid reads 943 mm and the box
  reads 0. The box distance is a lower bound on the true one, so the error only ever runs
  towards refining something that did not need it.
* **The gun is sampled, and sampling understates closeness.** The cloud is thinned to one
  point per cube of a quarter the radius, and that spacing is added back to the radius as
  an allowance. It is not a strict bound -- a dropped point can lie up to the cube's
  diagonal from the one kept, and the cloud is thinned more than once -- but what it errs on
  is how far refinement reaches, not the collision check. The log reports the spacing and
  the resulting point count.

The radius still has to cover the approach and not just the weld — the linear run into the
weld is exactly where hull error decides something — but since it is measured from the
gun rather than from the weld point, it needs to cover only the clearance either side of
the gun, not the gun's own reach.

The focus points are part of the cache key along with the radius, so moving a weld
re-prepares the geometry refined around the old one rather than silently reusing it. The
key is per link, so widening the gun's radius leaves the panels' cached geometry alone.

The shell counts refinement produces are large, and they are paid for on every collision
check;
`--export-collision-geometry` is the way to see whether the extra shells actually followed
the recess you were after before committing to the runtime.

Each link's cell size and fill threshold are part of its cache key, so changing one link's
settings re-prepares only that link.

Genuinely tighter geometry needs a decomposition that cuts along concavity rather than on
a grid — VHACD or CoACD. Neither ships with `tesseract-robotics`, and this venv has only
numpy, so that would mean taking on a new dependency. Until then the pair-margin
correction is what keeps the false contact from disabling a real collision check.

## Options

A selection; `python main.py --help` lists every flag with its current default.

| Flag | Default | Effect |
| --- | --- | --- |
| `--check-step-deg` | 3 | collision checking resolution along a move, in joint space |
| `--check-step-mm` | 7 | tool-space companion to it; also the station spacing along a linear move |
| `--segment-length-rad` | 0.025 | collision resolution inside the sampling planner, as OMPL's `longest_valid_segment_length`; coarser is quicker and refuses more routes for stepping over something |
| `--phase-one-runs` | 20 | sampling-planner runs per transit (the joint tree by default), keeping the cheapest that solves |
| `--phase-one-solve-seconds` | 30 | how long one of those runs may search. Bounds OMPL, and the joint tree only under `--phase-one-samples 0` |
| `--phase-one-samples` | 180 | how many samples one joint-tree run draws before giving up, so it makes the same attempt on any machine; only `--segment-minutes` bounds its time. About 30 s at the median rate measured on 2026-11-30. 0 uses the seconds |
| `--finish-attempts` | 4 | candidate routes a transit may offer to the finishing passes before it is given up on, cheapest first. A route refused by the stop-band clearing or the final verification is refused for its own shape, so the next one is worth trying; 1 is the old behaviour |
| `--cartesian-solve-seconds` | 120 | time at one gun opening before the tree gives that opening up as having no route, spent on every transit the band is on for; 0 disables the tree. `--cartesian-seconds` still works. Abandons an opening only under `--cartesian-solve-samples 0` |
| `--cartesian-solve-samples` | 70 | samples drawn at one gun opening, over every seed, before the tree gives that opening up; only `--segment-minutes` bounds their time. About 120 s at the median rate measured on 2026-11-30. 0 uses the seconds |
| `--cartesian-process-seconds` | 40 | how long one opening is searched after its first route there, from new seeds, keeping the cheapest |
| `--cartesian-gun-openings` | 3 | least gun openings the tree attempts per transit, capped by `--min-gun-openings`. Multiplies the two figures above |
| `--cartesian-margin-mm` | 300 | how far outside the box its two endpoints span the tree samples. A hard wall on how far the tool may be put from the straight line, so on an extraction it bounds how deep a pocket can be backed out of |
| `--cartesian-wide-box-mm` | 300 | how far clear of the panels and tooling a second, wider box stands, offered to a detour's extraction legs after a seed has failed; the box sampled then encloses both. 0 leaves it out |
| `--cartesian-recut` | true | cut a Cartesian-tree route where it leaves the band and replan the parts outside it with phases one and two |
| `--phase-two-max-runs` | 10 | sampling-planner runs for a gap the recut has to join, and for a detour's traverse, stopping at the first solution. No longer a stage of a transit |
| `--phase-two-solve-seconds` | 240 | how long one of those runs may search. Bounds OMPL, and the joint tree only under `--phase-two-samples 0` |
| `--phase-two-samples` | 1400 | how many samples one of those joint-tree runs draws before giving up, in place of the seconds; about 240 s at the same median rate. 0 uses the seconds |
| `--segment-minutes` | 60 | wall clock for one segment's search; past it the segment is reported as failed and the run moves on. 0 removes the limit |
| `--workers` | 0 | how many attempts run at once, on threads. 0 is one per core bar one, capped at 8. Reaches the Cartesian tree (one thread per gun opening), the joint tree's phase one (one per run) and the refinement, which is deferred until every segment has been searched and then run a segment per thread; OMPL stays sequential. 1 runs everything inline |
| `--refine-attempts` | 1 | how many times each segment's shortcut and polish are run, the quickest kept. Every attempt is a job in the one deferred queue, so attempts fill the threads alongside other segments rather than waiting their turn |
| `--direct-clearance-mm` | 4 | room the straight joint move has to keep to be taken without searching; under it the next gun opening is tried and then the searches. 0 asks nothing beyond the collision check |
| `--min-gun-openings` | 5 | gun openings phase one deals its runs round, the cheapest solution of the set shipping |
| `--extra-gun-openings` | 3 | further openings held back from the direct transit, for the detour to walk leg by leg |
| `--gun-opening-round-mm` | 5 | multiple that every opening the program chooses is rounded to, the widest rounding down since it is a joint limit. A weld's declared opening is never rounded. 0 rounds nothing |
| `--gun-opening-weight` | 1.5 | what a second counts as with the gun at full travel, against 1x shut; multiplies a route's whole penalised cost, so candidates found at different openings compete on it. 1 switches it off |
| `--retune-gun-openings` | 4 | openings each found leg is re-priced at once it is reduced and before it is refined, validated along the whole leg and never re-planned. 0 leaves it at the opening it was found at |
| `--treeview` | on | write a failed segment's search into the study directory as a page that can be opened and looked at |
| `--treeview-all` | off | write that page for every segment, successful ones included, keeping every tree search it made. Written when the segment's search ends, before shortcut and polish |
| `--treeview-searches` | 0 | how many of a segment's tree searches the view keeps, all of them filterable separately in the viewer. A memory limit; past it the smallest kept search makes way, except that the last search of a kind is never evicted, so the Cartesian tree and the joint tree are both always in the file. 0 keeps every one |
| `--treeview-max-poses` | 1500 | how many nodes get the robot's pose baked in, those being most of the file's size. A total over every tree in the file, split between them by node count |
| `--fallback-poses` | 2 | how many of a transit's two ends get a fallback pose of their own, the detour being `w1 -> f1 -> f2 -> w2`. 2 is every pose there is; 0 looks for none, so a transit with no direct route fails rather than detouring |
| `--fallback-distance-mm` | 100 | room a fallback pose must leave around the robot and gun |
| `--no-shortcut` | off | skip shortcutting and polishing |
| `--shortcut-seconds` | 60 | time budget for shortcutting each transit. Bounds the pass only under `--shortcut-attempts 0`; 0 still turns it off |
| `--shortcut-attempts` | 80 | cuts tried per transit before shortcutting stops, so a route gets the same refinement on any machine. About 60 s at the median rate measured on 2026-11-30. 0 uses the seconds |
| `--no-tip-standoff` | off | skip the trials that open the gun wider and back the tool off before the route is polished |
| `--polish-seconds` | 240 | time budget for the final pass over the emitted waypoints. Bounds the pass only under `--polish-attempts 0`; 0 still turns it off |
| `--polish-attempts` | 130 | relocations drawn per transit before polishing stops; `--polish-min-attempts` still holds where larger. About 240 s at the median rate measured on 2026-11-30. 0 uses the seconds |
| `--no-near-panel-linear` | off | every transit move `PTP`; also disables the Cartesian tree |
| `--near-panel-mm` | 50 | clearance at or under which a waypoint is in the band, which is what proposes every `LIN` move |
| `--linear-introduce-mm` | 120 | clearance above which the passes may not introduce `LIN` motion that was not already there; 0 for no limit |
| `--linear-reorient-deg` | 90 | furthest one `LIN` move an optimisation pass creates may turn the tool; 0 or 180+ for no limit |
| `--linear-crossing-penalty-s` | 100 | costing-only surcharge on each move entering the band |
| `--min-shell-mm` | 10 | drop collision shells smaller than this |
| `--max-shells` | 1500 | cap convex shells per link |
| `--hull-cell-mm` | 50 | refine badly-hulled shells into cells this size; 0 disables |
| `--hull-fill` | 0.85 | bounding-box fill below which a shell is refined |
| `--recut-blocking-hulls` | true | re-measure a hull that refuses a waypoint against the raw CAD and cut it finer if it over-reports |
| `--recut-attempts` | 3 | how many times the locators may be placed again against re-cut geometry; 0 keeps the measurement and skips the retry |
| `--recut-floor-mm` | 2 | stop re-cutting once half the hull's own diagonal is under this |
| `--robot-cell-mm` | 0 | cell size for the arm's own links |
| `--gun-cell-mm` | 60 | cell size for the gun body and moving tip |
| `--tooling-cell-mm` | 30 | cell size for static objects the manifest calls tooling |
| `--panel-cell-mm` | 20 | cell size for static objects the manifest calls panel |
| `--split-panel-bends` | true | split panel cells near a weld again wherever the sheet bends; `false` keeps the grid pieces as they are |
| `--panel-bend-mm` | 3 | thickness past which a panel cell counts as bent, and the most its hull can then stand off the sheet |
| `--shell-split-weld-prox` | 60 | refine panels and tooling only this far from the gun at a weld; 0 refines everywhere |
| `--shell-split-tcp-prox` | 175 | refine the gun only this far from the TCP; 0 refines everywhere |
| `--obstacle-clearance-mm` | 5 | clear air to hold from panels and tooling; may be negative |
| `--weld-clearance-mm` | 0 | clearance used instead on moves to or from a weld |
| `--earned-weld-clearance` | on | plan each transit at the tightest clearance its own weld poses actually have rather than at `--weld-clearance-mm` flat, clamped into `[--weld-clearance-mm, --obstacle-clearance-mm]`. This is the only margin in force: the planners are handed it and nothing in Python refuses a state they were told was legal. Measured over ten studies, 37 weld placements read 4.3–5.6 mm at the 5 mm shift; a weld with nothing to spare earns nothing, and an opening at which the pose reads through the part is skipped |
| `--weld-clearance-slack-mm` | 1 | how far under that reading the earned margin sits, so the leg's own endpoints are clear of it rather than exactly on it |
| `--weld-shift-mm` | −5 | shift weld locators along their own z before planning |
| `--no-weld-shift-search` | off | fail a blocked shifted weld rather than search shorter stand-offs |
| `--weld-shift-scan-mm` | 0.5 | first scan spacing of that search; halved while nothing is clear |
| `--weld-shift-resolution-mm` | 0.05 | finest spacing the search refines to |
| `--no-weld-opening-search` | off | fail a weld that declares no gun opening, or whose declared one reaches nowhere, rather than sweeping the gun's travel for one that does |
| `--weld-opening-scan-mm` | 10 | first scan spacing of that sweep, across the gun's travel; also the grid used when opening and stand-off are searched together |
| `--weld-opening-resolution-mm` | 1 | finest opening spacing the sweep refines to |
| `--no-clearance-penalty` | off | avoid only hard collisions, ignoring proximity |
| `--clearance-penalty-max-mm` | 100 | clearance at and above which there is no penalty |
| `--clearance-penalty-min-mm` | 0 | clearance at and below which the penalty peaks |
| `--clearance-penalty-multiplier` | 8 | peak penalty factor |
| `--clearance-penalty-cutoff-mm` | 0 | ignore clearances beyond this; 0 uses the maximum |
| `--stepped-penalty` | on | use the stepped clearance penalty instead of the power curve above, which ignores every `--clearance-penalty-*` option |
| `--stepped-penalty-multiplier` | 200 | stepped penalty at zero clearance |
| `--stepped-penalty-zero-mm` | 10 | clearance at which the stepped penalty reaches 1×; also how far the proximity query has to see |
| `--stepped-penalty-step-mm` | 2 | how much extra clearance counts as one step of falloff |
| `--stepped-penalty-step-factor` | 0.2 | what one step multiplies the penalty by |
| `--joint-max-velocity` | 2π/3, J6 11π/9 | per-joint velocity limits, rad/s, comma separated |
| `--joint-max-acceleration` | 2.5, J6 11 | per-joint acceleration limits, rad/s², comma separated |
| `--linear-speed-mm-s` | 250 | tool speed cap on `LIN` moves |
| `--stop-time-weight` | 1 | how heavily route scoring charges a stop, 0 to 2; splitting a short move into n scores sqrt(n)**W the whole; below 1 removes fewer waypoints for time |
| `--unrefined-output` | off | also write `waypoints-unrefined.json`, pre-optimisation |
| `--probe-point` | off | name the collision hulls containing `LOCATOR:X,Y,Z` and how far the nearest real material is, then stop |
| `--export-collision-geometry` | off | write the hulls actually collided against, and the blocking pair at each unplaceable locator, to `<dir>/collision_geometry/` |
| `--quiet` | off | print only the summary |
| `--write-log` | true | also write everything printed to `weldpath-log.txt` in the study directory |

Exit code is 0 when every segment planned, 1 otherwise.

## Notes and limitations

* Freespace planning is randomised, so a marginal segment can take a different number of
  attempts between runs. A fallback pose per end, searched per transit, makes this much
  less likely; a cell with tighter clearances may need `--phase-one-runs` or
  `--cartesian-solve-seconds` raised, and `--segment-minutes` with them.
* The Python OMPL bindings do not expose the planner's time budget; it is written into
  the C++ struct directly (see [How long each run may
  search](#how-long-each-run-may-search)),
  and the joint tree, the default planner, keeps its own clock.
* Convex decomposition overstates penetration where a hull is a poor fit — on the sample
  cell the gun/base pair reads 62.6 mm against 7.1 mm on the exact meshes. Such pairs get
  a corrected pair margin rather than being disabled, so they are still checked. The
  correction is measured at the start pose and at every input waypoint, but hull inflation
  varies with configuration and a pose between them is not measured. See below for why the
  geometry itself cannot currently be made tighter.
* Shortcutting is randomised and time-boxed, so the emitted path still varies between
  runs — just over a much lower and tighter range. It shortens; it does not find the
  optimum, and a longer `--shortcut-seconds` keeps helping with diminishing returns.
* **Discrete collision checking can miss thin penetrations.** Moves are checked by sampling
  the straight joint-space segment every `--check-step-deg`, and bisected again wherever
  the tool travels further than `--check-step-mm` between samples, so anything thinner
  than that spacing goes unseen. Before the tool-space check existed, at 3° a path on the
  sample study passed validation while reaching 7.6 mm *inside* a panel. A
  positive `--obstacle-clearance-mm` or the clearance penalty both hide this by keeping the
  route away from surfaces, but neither fixes it. The real fix is a swept check — the scene
  already configures `BulletCastBVHManager` as its continuous plugin, and only OMPL under
  `--ompl-continuous-check` uses it.
* The gun opening search covers `--min-gun-openings` plus `--extra-gun-openings`
  candidates, and the retune `--retune-gun-openings` more, rather than treating the
  opening as a continuous dimension — so a transit that needs some other specific
  intermediate opening will not be found. The manifest supplies no gun speed, so the
  *change* of opening is still costed as "avoid unless necessary" rather than in seconds;
  `--gun-opening-weight` prices how far open the gun is held, which is a different
  question.
* Requires `tesseract-robotics` and `numpy`; both are already in `.venv`.
