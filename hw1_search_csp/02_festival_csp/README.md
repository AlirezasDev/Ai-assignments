# Film Festival Scheduling (CSP)

A constraint satisfaction problem (CSP) for scheduling film festival screenings across ordered slots (`S1 < S2 < S3 < S4 < S5`) and cinema halls. The script compares plain Backtracking against Backtracking with MRV, LCV, and Forward Checking. It uses only the Python standard library.

## Formulation

- Variables: one variable per film listed in a `screen` line of [profile.txt](profile.txt): `F01` through `F07`. (`F08` appears in [films.json](films.json) but is not scheduled.)
- Domains: all `(slot, hall)` pairs from `available_slots x allowed_halls` for each film.
- Constraints:

| Constraint | Type | Rule |
|---|---|---|
| `fixed FILM SLOT HALL` | Unary | Variable must equal `(SLOT, HALL)` (here `F03 = (S2, Studio)`) |
| Hall collision | Binary | No two films can share the same `(slot, hall)` |
| Director gap | Binary | Films by the same director cannot be in consecutive slots (`\|slot(a) - slot(b)\| != 1`) |
| `conflict FILM1 FILM2` | Binary | Conflicting films cannot share a slot (`slot(a) != slot(b)`) |
| `after FILM_AFTER FILM_BEFORE` | Binary | Precedence rule (`slot(after) > slot(before)`) |
| `maxConcurrent N` | N-ary | At most `N` films in the same slot (`N = 2`) |

## Results

| Metric | Simple | Heuristic (MRV + LCV + FC) | Change |
|---|---:|---:|---:|
| Attempted assignments | 23 | 7 | -16 (-69.6%) |
| Backtracks | 2 | 0 | -2 (-100%) |
| Valid schedule | Yes | Yes | - |

Output schedules:

```text
Simple mode                       Heuristic mode (MRV + LCV + FC)
------------------------          -------------------------------
 F01 -> S1, IMAX                   F07 -> S1, IMAX
 F07 -> S1, Main                   F01 -> S1, Main
 F03 -> S2, Studio                 F03 -> S2, Studio
 F02 -> S3, IMAX                   F02 -> S3, IMAX
 F04 -> S3, Studio                 F05 -> S3, Main
 F05 -> S4, Main                   F06 -> S5, IMAX
 F06 -> S5, IMAX                   F04 -> S5, Studio
Attempted assignments: 23         Attempted assignments: 7
Backtracks: 2                     Backtracks: 0
```

## Files

- [festival_csp.py](festival_csp.py): CSP constructor, constraint definitions, Forward Checking, MRV/LCV solver, and CLI.
- [films.json](films.json): film catalog with directors, allowed halls, and available slots.
- [profile.txt](profile.txt): screening rules and festival constraints.
- [CSP_REPORT.pdf](CSP_REPORT.pdf): Persian report explaining the modeling, constraint types, outputs, and comparison.

## Run

From `hw1_search_csp/02_festival_csp/`:

```bash
python festival_csp.py --mode simple
python festival_csp.py --mode heuristic
```
