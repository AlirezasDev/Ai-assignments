# Film Festival Scheduling — Constraint Satisfaction Problem (CSP)

A pure-Python **Constraint Satisfaction Problem (CSP)** formulation and solver for scheduling film festival screenings across ordered time slots (`S1 < S2 < S3 < S4 < S5`) and cinema halls, comparing plain **Backtracking** against **Backtracking with MRV, LCV, and Forward Checking**.

No external dependencies are required — only the Python standard library.

---

## CSP Formulation

- **Variables:** One variable per film listed in a `screen` rule in [profile.txt](profile.txt): `F01`, `F02`, `F03`, `F04`, `F05`, `F06`, `F07` (`F08` is in [films.json](films.json) but not screened).
- **Domains:** All valid `(slot, hall)` pairs from each film's `available_slots × allowed_halls`.
- **Constraints:**

| Constraint | Type | Rule |
|---|---|---|
| `fixed FILM SLOT HALL` | Unary | Variable must equal `(SLOT, HALL)` (e.g., `F03 = (S2, Studio)`) |
| Hall Collision | Binary | No two films may share the same `(slot, hall)` pair |
| Director Gap | Binary | Two films by the same director cannot occupy consecutive slots (`\|slot(a) - slot(b)\| != 1`) |
| `conflict FILM1 FILM2` | Binary | Conflicting films cannot share the same slot (`slot(a) != slot(b)`) |
| `after FILM_AFTER FILM_BEFORE` | Binary | Precedence constraint (`slot(after) > slot(before)`) |
| `maxConcurrent N` | Higher-order (N-ary) | At most `N` films may be screened in any single slot (`N = 2`) |

---

## Results Comparison

| Metric | Simple Backtracking | Heuristic (MRV + LCV + FC) | Improvement |
|---|---:|---:|---:|
| **Attempted assignments** | 23 | **7** | **−16 (−69.6%)** |
| **Backtracks** | 2 | **0** | **−2 (−100%)** |
| **Valid schedule found** | Yes | Yes | — |

### Output Schedules

```text
Simple Mode                       Heuristic Mode (MRV + LCV + FC)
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

---

## Files

| File | Description |
|---|---|
| [festival_csp.py](festival_csp.py) | Complete CSP constructor (TODOs 1–8), Forward Checking (TODO 9), MRV/LCV solver, and CLI runner. |
| [films.json](films.json) | Film catalog with directors, allowed halls, and available slots. |
| [profile.txt](profile.txt) | Festival screening rules and constraints. |
| [CSP_REPORT.pdf](CSP_REPORT.pdf) | Full Persian report covering CSP modeling, constraint classification, outputs, and comparison. |

---

## How to Run

From inside the `hw1_search_csp/02_festival_csp/` directory:

```bash
python festival_csp.py --mode simple
python festival_csp.py --mode heuristic
```
