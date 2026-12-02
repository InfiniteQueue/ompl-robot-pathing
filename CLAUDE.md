# Tesseract weldpath — operating rules

How to work in this repository. Nothing here is a finding about the program; findings
live in `docs/findings.md` and are not binding — see **Reference material** below.

## Tooling

- Python is `./.venv/Scripts/python.exe`. Not `python`, not `py`.
- `gh` is `"C:/Program Files/GitHub CLI/gh.exe"`.
- **There is no scipy.** `numpy` and `tesseract_robotics` are there; assume nothing else.
- Repository files are **CRLF** and `core.autocrlf=true`. A file written with LF endings
  shows up as wholly rewritten.
- Entry point is `main.py`; `tools/cellsweep.py` is the only other script, apart from the
  two tests.
- Shell is PowerShell by default, with Bash available. They take different syntax.

## Tests

**Two tests are tracked, both in `tests/`.** Run either with
`./.venv/Scripts/python.exe tests/<name>.py`, from anywhere — each stubs what it needs,
so neither wants a cell or a study and both finish well inside a second.

| | what it holds |
|---|---|
| `detour_seed_test.py` | a detour's legs draw each gun opening's seed from a block of its own, and the block names the opening rather than the order the legs happened to try it in |
| `stage_trace_test.py` | the stage trace a parallel run writes is byte for byte the file a sequential run would have written, route numbering included |

There is no runner and no framework: each prints what it found, exits non-zero, and says
what broke.

**Everything else is untracked.** Other `*_test.py` files exist only inside session
scratchpad directories under `%TEMP%\claude\...` -- ten on 2026-11-26, about forty-five
at one point -- which are temporary and per-session. Anything written there is gone as far
as the next session is concerned, and
`docs/findings.md` refers to suites — `tree_test`, `recut_test` — that cannot be run
from a clean checkout.

So: a suite written to the scratchpad is a working tool, not a deliverable. If a test is
meant to hold a guarantee over time, it has to be committed, as that one was.

## Studies and data

- `C:\Users\christopherf\Documents\AutoPathGenerator\Path 1`, `Path 2` and `Path 3` are
  **read only**. Work on a scratch copy, with `meshes` as a directory junction.
- **Study directories get reused.** A `Path N` folder is overwritten when another study is
  run into it, so a scratch copy's junction goes stale with nothing said and a folder's
  manifest need not match the failure views sitting beside it. Check that they agree
  before concluding anything from them.
- **Never write to the export directory** — `C:\Users\christopherf\Documents\TestFiles\Test
  Studies\Tesseract` — without saying so first.

## Running things

- Ask before any test expected to take longer than **three minutes**.
- A recorded search can be stepped through instead of re-run. `plan_joint` and
  `plan_cartesian` each build their generator with `np.random.default_rng(budget.seed)`.
  `plan_joint` draws the same amount from it every iteration and from nothing else, so
  for the joint tree a seed replays the sample sequence exactly: reconstruct the draw
  sequence and iteration *k*'s sample is the configuration drawn on its *k*th draw.
  Geometry does not change the samples drawn by position. It does change which tree each
  sample is given to (`JointBudget.balance` favours the one with fewer nodes; at 0 they
  alternate), and so which root a `--joint-tree-direction-share` sample is drawn from;
  and which nodes an extend grows from (`--joint-tree-candidates` tries others when the
  nearest cannot move) and so, through `--joint-tree-j2-bias`, which is applied from
  that node, the exact point aimed at. **Not
  so for `plan_cartesian`:** `cartesian._steer` draws `branch_seeds` scattered IK seeds
  from the same generator whenever an extend's continuing solve fails, so after the first
  such failure its later samples depend on the geometry and the gun opening as well. The
  seed is in the log line and in each solve entry of a `.treedata.js`; two joint searches
  reading the same seed asked the same question whatever their labels say.
- Report what the run actually did. If it failed, say so with the output; if a step was
  skipped, say that.

## Git

- `.gitignore` does **not** cover `__pycache__` or `*.pyc`, so they have to be left out of
  commits by hand. Leave `weldpath/carve/`, `build/` and `dist/` untracked.
- Check the state of any open PR before doing git work. **Confirm before any push.**

## Reference material

Three documents, and they are not equivalent:

| | what it is |
|---|---|
| `MANUAL.md` | the internals manual, gitignored and local. Written for the author, not for Claude. Its section headings carry line numbers, which drift. |
| `README.md` | the user-facing manual. 64 of its 66 commits are Claude's (counted 2026-11-26), so it is not an independent source. |
| `docs/findings.md` | a dated log of measurements and decisions. These may become outdated quickly. **Not a specification.** |

`docs/findings.md` was this file until 2026-11-13, which meant it arrived as standing
instruction on every turn and got cited as settled fact. It is not that. Two of its
figures were wrong for weeks while being quoted — a 513 s `contactTest` profile that does
not reproduce, and a shell count of 11688 for a cell that builds 11020.

Consequences, which are the rules that matter here:

- **Do not cite any of the three as current.** Quote the code, or a run you just made.
- Be suspicious of explanations in code comments for the same reason.
- Check a flag, attribute or module name against the live object (`dir(type(x))`) or a
  grep before using it. Guessed names have been wrong repeatedly.
- Make a new test fixture reproduce a known-good result before reading anything off it.
- Before reporting a measured number, ask what else is inside it.
- Do not write conclusions back into this file. Findings go in `docs/findings.md`, dated,
  as findings.
