# nonogram-solver-01

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/emasinves0-commits/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/emasinves0-commits/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver for the make.fun
[nonogram-solver-01](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty. It reads a set of puzzles (row and column run-length clues) and
writes a satisfying grid for each one.

## How it works

Plain line solving cannot finish these puzzles (the generator keeps only
puzzles where it stalls), so the solver layers several exact techniques:

- **Line DP solvers** — dynamic programming over run placements gives, for
  any row or column, the cells forced filled/empty across all placements,
  weighted marginals under per-cell beliefs, and capped placement counts.
- **Propagation** — forced cells cascade through perpendicular lines until
  a fixed point, with per-line result caching.
- **Belief propagation** — line marginals are combined into cell beliefs
  (warm-started, with an early stop when messages settle).
- **Batch decimation** — the most confident cells are fixed in batches;
  on contradiction, flip sets over the least confident batch cells are
  tried before backtracking.
- **Probing** — when decimation stalls, both values of promising cells
  are trialled and the cells forced under both outcomes are harvested.
- **Complete endgame** — below a few hundred unknowns, probing passes
  plus branching on the placements of the most constrained line finish
  the puzzle exactly.

Every search limit is a work budget (line-solver calls), never the wall
clock, so repeated executions produce byte-identical output. Puzzles get
a first pass with an area-scaled budget; failures are retried with the
remaining budget. Unsolved puzzles still receive a format-valid
best-effort grid.

## Run

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

Input: `<input>/<id>/puzzle.txt` — first line `W H`, then `H` row-clue
lines and `W` column-clue lines (`0` means an empty line).
Output: `<output>/<id>/solution.txt` — `H` lines of `W` characters,
`#` filled, `.` empty.

## Results

On locally generated sets from the kit generator (5 sets × 10 puzzles),
the solver finishes 47/50 puzzles, including every practice puzzle, in a
few seconds of CPU per set.

## License

MIT
