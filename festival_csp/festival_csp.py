from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple


SLOT_ORDER = {
    "S1": 1,
    "S2": 2,
    "S3": 3,
    "S4": 4,
    "S5": 5,
}

Value = Tuple[str, str]  # (slot, hall)


def slot_index(slot: str) -> int:
    """Return the numeric order of a slot."""
    return SLOT_ORDER[slot]


@dataclass(frozen=True)
class Film:
    cid: str
    title: str
    director: str
    allowed_halls: Tuple[str, ...]
    available_slots: Tuple[str, ...]


class FilmCatalog:
    """Load film information from films.json."""

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.films: Dict[str, Film] = {}

        for item in raw:
            film = Film(
                cid=item["cid"],
                title=item["title"],
                director=item["director"],
                allowed_halls=tuple(item["allowed_halls"]),
                available_slots=tuple(item["available_slots"]),
            )
            self.films[film.cid] = film

    def __getitem__(self, cid: str) -> Film:
        return self.films[cid]


class FestivalProfile:
    """Load scheduling rules from profile.txt."""

    def __init__(self, path: str):
        self.films: List[str] = []
        self.fixed: List[Tuple[str, str, str]] = []
        self.after: List[Tuple[str, str]] = []
        self.conflicts: List[Tuple[str, str]] = []
        self.max_concurrent: Optional[int] = None

        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue

                parts = line.split()
                command = parts[0]

                if command == "screen":
                    self.films.append(parts[1])
                elif command == "fixed":
                    self.fixed.append((parts[1], parts[2], parts[3]))
                elif command == "after":
                    self.after.append((parts[1], parts[2]))
                elif command == "conflict":
                    self.conflicts.append((parts[1], parts[2]))
                elif command == "maxConcurrent":
                    self.max_concurrent = int(parts[1])
                else:
                    raise ValueError(f"Unknown command: {command}")

        if self.max_concurrent is None:
            raise ValueError("profile.txt must contain maxConcurrent.")


UnaryFn = Callable[[Any], bool]
BinaryFn = Callable[[Any, Any], bool]
NaryFn = Callable[[Dict[str, Any]], bool]


@dataclass
class BinaryConstraint:
    xi: str
    xj: str
    fn: BinaryFn


class CSP:
    """Store variables, domains, and constraints."""

    def __init__(self):
        self.variables: List[str] = []
        self.domains: Dict[str, List[Any]] = {}
        self.unary_constraints: Dict[str, List[UnaryFn]] = {}
        self.binary_constraints: List[BinaryConstraint] = []
        self.nary_constraints: List[Tuple[Tuple[str, ...], NaryFn]] = []

    def add_variable(self, var: str, domain: Iterable[Any]) -> None:
        self.variables.append(var)
        self.domains[var] = list(domain)
        self.unary_constraints[var] = []

    def add_unary_constraint(self, var: str, fn: UnaryFn) -> None:
        self.unary_constraints[var].append(fn)

    def add_binary_constraint(self, xi: str, xj: str, fn: BinaryFn) -> None:
        self.binary_constraints.append(BinaryConstraint(xi, xj, fn))

    def add_nary_constraint(self, scope: Iterable[str], fn: NaryFn) -> None:
        self.nary_constraints.append((tuple(scope), fn))

    def get_binary_constraints(self, xi: str, xj: str) -> List[BinaryConstraint]:
        result = []
        for constraint in self.binary_constraints:
            if (
                (constraint.xi == xi and constraint.xj == xj)
                or (constraint.xi == xj and constraint.xj == xi)
            ):
                result.append(constraint)
        return result

    def neighbors(self, var: str) -> Set[str]:
        result: Set[str] = set()
        for constraint in self.binary_constraints:
            if constraint.xi == var:
                result.add(constraint.xj)
            elif constraint.xj == var:
                result.add(constraint.xi)
        return result

    def binary_pair_consistent(
        self,
        xi: str,
        x_value: Any,
        xj: str,
        y_value: Any,
    ) -> bool:
        for constraint in self.get_binary_constraints(xi, xj):
            if constraint.xi == xi:
                ok = constraint.fn(x_value, y_value)
            else:
                ok = constraint.fn(y_value, x_value)

            if not ok:
                return False

        return True

    def is_consistent(
        self,
        var: str,
        value: Any,
        assignment: Dict[str, Any],
    ) -> bool:
        for fn in self.unary_constraints[var]:
            if not fn(value):
                return False

        for other_var, other_value in assignment.items():
            if not self.binary_pair_consistent(
                var, value, other_var, other_value
            ):
                return False

        trial = dict(assignment)
        trial[var] = value

        for scope, fn in self.nary_constraints:
            partial = {x: trial[x] for x in scope if x in trial}
            if not fn(partial):
                return False

        return True

    def assignment_is_complete(self, assignment: Dict[str, Any]) -> bool:
        return len(assignment) == len(self.variables)

    def assignment_is_valid(self, assignment: Dict[str, Any]) -> bool:
        if not self.assignment_is_complete(assignment):
            return False

        for var, value in assignment.items():
            others = {k: v for k, v in assignment.items() if k != var}
            if not self.is_consistent(var, value, others):
                return False

        return True


class FestivalCSPConstructor:
    """Build the festival scheduling CSP."""

    def __init__(self, catalog: FilmCatalog, profile: FestivalProfile):
        self.catalog = catalog
        self.profile = profile
        self.csp = CSP()

    def build(self) -> CSP:
        self.add_variables()
        self.add_hall_collision_constraints()
        self.add_director_gap_constraints()
        self.add_max_concurrent_constraint()
        self.add_fixed_constraints()
        self.add_conflict_constraints()
        self.add_after_constraints()
        return self.csp

    def build_domain(self, film_id: str) -> List[Value]:
        """Build all allowed (slot, hall) values for one film."""
        # TODO 1: Return every combination of available slot and allowed hall.
        film = self.catalog[film_id]
        return [(slot, hall) for slot in film.available_slots for hall in film.allowed_halls]
    def add_variables(self) -> None:
        """Add one CSP variable for each screened film."""
        # TODO 2: Add each film ID with the domain returned by build_domain().
        for film_id in self.profile.films:
            self.csp.add_variable(film_id, self.build_domain(film_id))
    def add_hall_collision_constraints(self) -> None:
        """Prevent two films from using the same hall at the same time."""
        # TODO 3: Add the required binary constraints for all film pairs.
        film_ids = self.profile.films
        for i, film_a in enumerate(film_ids):
            for film_b in film_ids[i + 1 :]:
                self.csp.add_binary_constraint(film_a, film_b, lambda a, b: not (a[0] == b[0] and a[1] == b[1]))
    def add_director_gap_constraints(self) -> None:
        """Prevent films by the same director from using consecutive slots."""
        # TODO 4: Add the required constraint for same-director film pairs.
        film_ids = self.profile.films
        for i, film_a in enumerate(film_ids):
            for film_b in film_ids[i + 1 :]:
                if self.catalog[film_a].director != self.catalog[film_b].director:
                    continue

                self.csp.add_binary_constraint(film_a, film_b, lambda a, b: abs(slot_index(a[0]) - slot_index(b[0])) != 1)
    def add_max_concurrent_constraint(self) -> None:
        """Limit the number of films shown in the same slot."""
        # TODO 5: Add a higher-order constraint using profile.max_concurrent.
        limit = self.profile.max_concurrent

        def within_slot_limit(assignment: Dict[str, Value]) -> bool:
            counts: Dict[str, int] = {}
            for slot, _hall in assignment.values():
                counts[slot] = counts.get(slot, 0) + 1
            return all(count <= limit for count in counts.values())

        self.csp.add_nary_constraint(self.csp.variables, within_slot_limit)

    def add_fixed_constraints(self) -> None:
        """Apply fixed FILM SLOT HALL rules."""
        # TODO 6: Add the required unary constraints.
        for film_id, slot, hall in self.profile.fixed:
            self.csp.add_unary_constraint(film_id, lambda value, required_slot=slot, required_hall=hall: value == (required_slot, required_hall))
    def add_conflict_constraints(self) -> None:
        """Apply conflict FILM1 FILM2 rules."""
        # TODO 7: Prevent each conflict pair from using the same slot.
        for film_a, film_b in self.profile.conflicts:
            self.csp.add_binary_constraint(film_a, film_b, lambda a, b: a[0] != b[0])
    def add_after_constraints(self) -> None:
        """Apply after FILM_AFTER FILM_BEFORE rules."""
        # TODO 8: Enforce slot(FILM_AFTER) > slot(FILM_BEFORE).
        for film_after, film_before in self.profile.after:
            self.csp.add_binary_constraint(film_after, film_before, lambda after_value, before_value: slot_index(after_value[0]) > slot_index(before_value[0]))

class BacktrackingSolver:
    """Backtracking solver with MRV, LCV, and Forward Checking."""

    def __init__(
        self,
        csp: CSP,
        use_mrv: bool = False,
        use_lcv: bool = False,
        use_forward_checking: bool = False,
    ):
        self.csp = csp
        self.use_mrv = use_mrv
        self.use_lcv = use_lcv
        self.use_forward_checking = use_forward_checking
        self.num_attempted_assignments = 0
        self.num_backtracks = 0

    def solve(self) -> Optional[Dict[str, Value]]:
        assignment: Dict[str, Value] = {}
        domains: Dict[str, Set[Value]] = {
            var: set(values) for var, values in self.csp.domains.items()
        }

        # Apply unary constraints before search.
        for var in self.csp.variables:
            domains[var] = {
                value
                for value in domains[var]
                if self.csp.is_consistent(var, value, {})
            }
            if not domains[var]:
                return None

        return self._backtrack(assignment, domains)

    def _first_unassigned(self, assignment: Dict[str, Value]) -> str:
        for var in self.csp.variables:
            if var not in assignment:
                return var
        raise RuntimeError("No unassigned variable.")

    def select_unassigned_variable(
        self,
        assignment: Dict[str, Value],
        domains: Dict[str, Set[Value]],
    ) -> str:
        """Select an unassigned variable using MRV."""
        candidates = [
            var for var in self.csp.variables if var not in assignment
        ]
        return min(candidates, key=lambda var: (len(domains[var]), var))

    def count_lcv_eliminations(
        self,
        var: str,
        value: Value,
        assignment: Dict[str, Value],
        domains: Dict[str, Set[Value]],
    ) -> int:
        """Count how many neighbor values would be removed by var=value."""
        eliminated = 0

        for neighbor in self.csp.neighbors(var):
            if neighbor in assignment:
                continue

            for neighbor_value in domains[neighbor]:
                if not self.csp.binary_pair_consistent(
                    var, value, neighbor, neighbor_value
                ):
                    eliminated += 1

        return eliminated

    def order_domain_values(
        self,
        var: str,
        assignment: Dict[str, Value],
        domains: Dict[str, Set[Value]],
    ) -> List[Value]:
        """Order values using LCV."""
        return sorted(
            domains[var],
            key=lambda value: (
                self.count_lcv_eliminations(
                    var, value, assignment, domains
                ),
                value,
            ),
        )

    def forward_check(
        self,
        var: str,
        value: Value,
        assignment: Dict[str, Value],
        domains: Dict[str, Set[Value]],
    ) -> bool:
        """Remove inconsistent values from unassigned binary neighbors."""
        # TODO 9: Update neighbor domains and return False if one becomes empty.
        for neighbor in self.csp.neighbors(var):
            if neighbor in assignment:
                continue

            domains[neighbor] = {
                neighbor_value
                for neighbor_value in domains[neighbor]
                if self.csp.is_consistent(neighbor, neighbor_value, assignment)
            }

            if not domains[neighbor]:
                return False

        return True
    def _backtrack(
        self,
        assignment: Dict[str, Value],
        domains: Dict[str, Set[Value]],
    ) -> Optional[Dict[str, Value]]:
        if self.csp.assignment_is_complete(assignment):
            return dict(assignment)

        if self.use_mrv:
            var = self.select_unassigned_variable(assignment, domains)
        else:
            var = self._first_unassigned(assignment)

        if self.use_lcv:
            values = self.order_domain_values(var, assignment, domains)
        else:
            values = sorted(domains[var])

        for value in values:
            self.num_attempted_assignments += 1

            if not self.csp.is_consistent(var, value, assignment):
                continue

            assignment[var] = value
            new_domains = {
                x: set(vals) for x, vals in domains.items()
            }
            new_domains[var] = {value}

            branch_ok = True
            if self.use_forward_checking:
                branch_ok = self.forward_check(
                    var, value, assignment, new_domains
                )

            if branch_ok:
                result = self._backtrack(assignment, new_domains)
                if result is not None:
                    return result

            del assignment[var]
            self.num_backtracks += 1

        return None


def print_schedule(solution: Optional[Dict[str, Value]]) -> None:
    """Print the schedule in chronological order."""
    if solution is None:
        print("No valid schedule found.")
        return

    print("\nFinal Schedule")
    print("-" * 40)

    rows = sorted(
        solution.items(),
        key=lambda item: (
            slot_index(item[1][0]),
            item[1][1],
            item[0],
        ),
    )

    for film_id, (slot, hall) in rows:
        print(f"{film_id:>4} -> {slot:>2}, {hall}")


def build_solver(csp: CSP, mode: str) -> BacktrackingSolver:
    """Create the requested solver configuration."""
    if mode == "simple":
        return BacktrackingSolver(csp)

    if mode == "heuristic":
        return BacktrackingSolver(
            csp,
            use_mrv=True,
            use_lcv=True,
            use_forward_checking=True,
        )

    raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["simple", "heuristic"],
        default="simple",
    )
    parser.add_argument("--films", default="films.json")
    parser.add_argument("--profile", default="profile.txt")
    args = parser.parse_args()

    catalog = FilmCatalog(args.films)
    profile = FestivalProfile(args.profile)
    csp = FestivalCSPConstructor(catalog, profile).build()
    solver = build_solver(csp, args.mode)
    solution = solver.solve()

    print_schedule(solution)
    print("Attempted assignments:", solver.num_attempted_assignments)
    print("Backtracks:", solver.num_backtracks)


if __name__ == "__main__":
    main()
