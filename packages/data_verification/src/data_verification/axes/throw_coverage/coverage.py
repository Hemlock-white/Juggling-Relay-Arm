"""Throw Coverage axis: episodes per (landing x, landing y, flight time) cell, and where the rollout runs' throws fall.

Each requirement splits the landing area into numBinsLandingX x numBinsLandingY cells (column i, row j) and the flight
time into numBinsFlightTime ranges (layer t), with the edge rule of ``grid.py``. A cell is covered when at least
minEpisodesPerCell dataset episodes have their throw inside it. A rollout run is covered on this axis when, for every
requirement, its throw falls in a covered cell.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, decimal_literal, index_literal
from ...grid import cell_edge, dec, lattice_index
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate

Cell = tuple[int, int, int]
Throw = tuple[Decimal, Decimal, Decimal]

REQUIREMENTS_QUERY = """
SELECT ?req ?name ?x0 ?x1 ?y0 ?y1 ?t0 ?t1 ?nx ?ny ?nt ?min WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis cp:hasRequirement ?req .
    ?req a cp:ThrowRequirement ; cp:throwName ?name ;
         cp:landingXMin ?x0 ; cp:landingXMax ?x1 ; cp:landingYMin ?y0 ; cp:landingYMax ?y1 ;
         cp:flightTimeMin ?t0 ; cp:flightTimeMax ?t1 ;
         cp:numBinsLandingX ?nx ; cp:numBinsLandingY ?ny ; cp:numBinsFlightTime ?nt ; cp:minEpisodesPerCell ?min .
}
"""

# Throws of the finished runs of ?rollout (bound by the caller).
RUN_THROWS_QUERY = """
SELECT ?run ?index ?status ?name ?x ?y ?t WHERE {
    ?rollout cp:hasRun ?run .
    ?run cp:index ?index ; cp:status ?status ; cp:hasThrow ?throw .
    FILTER (?status IN ("succeeded", "failed"))
    ?throw cp:name ?name ; cp:landingX ?x ; cp:landingY ?y ; cp:flightTime ?t .
}
"""


@dataclass
class Requirement:
    iri: URIRef
    throw: str
    ranges: tuple[tuple[Decimal, Decimal], ...]
    """(low, high) of landing x, landing y and flight time."""
    bins: Cell
    min_episodes: int

    @property
    def valid(self) -> bool:
        return all(lo < hi for lo, hi in self.ranges) and all(n >= 1 for n in self.bins)

    @property
    def size(self) -> int:
        return self.bins[0] * self.bins[1] * self.bins[2]

    def lattice(self, throw: Throw) -> Cell:
        return tuple(lattice_index(v, lo, hi, n) for v, (lo, hi), n in zip(throw, self.ranges, self.bins))

    def inside(self, cell: Cell) -> bool:
        return all(0 <= i < n for i, n in zip(cell, self.bins))

    def index(self, cell: Cell) -> int:
        return (cell[2] * self.bins[1] + cell[1]) * self.bins[0] + cell[0]

    def cell(self, k: int) -> Cell:
        nx, ny, _ = self.bins
        return k % nx, (k // nx) % ny, k // (nx * ny)

    def bounds(self, cell: Cell) -> list[tuple[float, float]]:
        return [
            (float(cell_edge(lo, hi, n, i)), float(cell_edge(lo, hi, n, i + 1)))
            for i, (lo, hi), n in zip(cell, self.ranges, self.bins)
        ]

    def cell_iri(self, k: int) -> URIRef:
        return URIRef(f"{self.iri}/cell/{k}")

    def describe(self, cell: Cell | None = None) -> str:
        (x0, x1), (y0, y1), (t0, t1) = self.bounds(cell) if cell else [(float(lo), float(hi)) for lo, hi in self.ranges]
        return f"landing x={x0:.3g}..{x1:.3g} m  y={y0:.3g}..{y1:.3g} m  flight time={t0:.3g}..{t1:.3g} s"


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    rows = graph.query(REQUIREMENTS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset})
    result = [
        Requirement(
            row.req, str(row.name), ((dec(row.x0), dec(row.x1)), (dec(row.y0), dec(row.y1)), (dec(row.t0), dec(row.t1))),
            (int(row.nx), int(row.ny), int(row.nt)), int(row.min),
        )
        for row in rows
    ]
    return sorted(result, key=lambda r: r.throw)


def required_throws(graph: Graph, dataset: URIRef) -> set[str]:
    return {r.throw for r in requirements(graph, dataset)}


def episode_throws(graph: Graph, dataset: URIRef) -> dict[str, dict[int, Throw]]:
    """throw name -> episode index -> (landing x, landing y, flight time)."""
    throws: dict[str, dict[int, Throw]] = {}
    for episode in graph.objects(dataset, CP.hasEpisode):
        index = int(graph.value(episode, CP["index"]))
        for throw in graph.objects(episode, CP.hasThrow):
            values = [graph.value(throw, p) for p in (CP.landingX, CP.landingY, CP.flightTime)]
            if None not in values:
                throws.setdefault(str(graph.value(throw, CP.name)), {})[index] = tuple(dec(v) for v in values)
    return throws


def cell_counts(req: Requirement, throws: dict[int, Throw]) -> Counter:
    """Cell index -> number of episodes in it."""
    cells = [req.lattice(throw) for throw in throws.values()] if req.valid else []
    return Counter(req.index(cell) for cell in cells if req.inside(cell))


# ---- Dataset check -----------------------------------------------------------


@dataclass
class ThrowCellCounts:
    throw: str
    req: Requirement
    counts: list[int]
    """Episodes per cell, by cell index."""

    @property
    def cells_covered(self) -> int:
        return sum(n >= self.req.min_episodes for n in self.counts)


@dataclass
class ThrowCheck(AxisCheck):
    coverage: list[ThrowCellCounts] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for c in self.coverage:
            lines += [f"[{c.throw}] {c.req.describe()}  covered {c.cells_covered}/{c.req.size} cells (>= {c.req.min_episodes} each)", ""]
        return lines

    def tables(self) -> list[ReportTable]:
        rows = []
        for c in self.coverage:
            (x0, x1), (y0, y1), (t0, t1) = c.req.ranges
            rows.append([
                c.throw, f"{float(x0):g} .. {float(x1):g}", f"{float(y0):g} .. {float(y1):g}", f"{float(t0):g} .. {float(t1):g}",
                " x ".join(str(n) for n in c.req.bins), f">= {c.req.min_episodes}", f"{c.cells_covered}/{c.req.size}",
                "met" if c.cells_covered == c.req.size else "NOT met",
            ])
        columns = ["Throw", "Landing x (m)", "Landing y (m)", "Flight time (s)", "Grid", "Episodes per cell", "Cells covered", "Status"]
        return [ReportTable("Throw Coverage", columns, rows)] if rows else []


def check_throws(graph: Graph, dataset: URIRef, axis: str) -> ThrowCheck:
    """Episodes per cell; a Violation per cell below the minimum; the cells as derived nodes."""
    result = ThrowCheck(axis)
    throws = episode_throws(graph, dataset)
    for req in requirements(graph, dataset):
        if not req.valid:
            continue  # the SHACL requirement shape reports it
        counts = cell_counts(req, throws.get(req.throw, {}))
        result.coverage.append(ThrowCellCounts(req.throw, req, [counts[k] for k in range(req.size)]))
        for k in range(req.size):
            cell, iri = req.cell(k), req.cell_iri(k)
            (x0, x1), (y0, y1), (t0, t1) = req.bounds(cell)
            for p, o in (
                (RDF.type, CP.ThrowCell), (CP.ofRequirement, req.iri), (CP["index"], index_literal(k)),
                *_lattice_triples(cell),
                (CP.cellLandingXMin, decimal_literal(x0)), (CP.cellLandingXMax, decimal_literal(x1)),
                (CP.cellLandingYMin, decimal_literal(y0)), (CP.cellLandingYMax, decimal_literal(y1)),
                (CP.cellFlightTimeMin, decimal_literal(t0)), (CP.cellFlightTimeMax, decimal_literal(t1)),
                (CP.episodeCount, index_literal(counts[k])),
            ):
                result.derived.add((iri, p, o))
            if counts[k] < req.min_episodes:
                message = f"'{req.throw}' cell {cell} {req.describe(cell)} has {counts[k]} episode(s); needs at least {req.min_episodes}"
                result.findings.append(Finding("Violation", message, [str(iri)], axis))
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class ThrowRunCell:
    cell: Cell
    inside: bool
    episodes: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class ThrowRuns:
    throw: str
    req: Requirement
    cells: dict[Cell, ThrowRunCell] = field(default_factory=dict)
    """Cells that rollout throws fell in."""
    counts: list[int] = field(default_factory=list)
    """Dataset episodes per cell, by cell index."""

    def total(self, covered: bool) -> tuple[int, int]:
        """(successes, runs) of the runs in covered or uncovered cells."""
        cells = [c for c in self.cells.values() if c.covered == covered]
        return sum(c.successes for c in cells), sum(c.runs for c in cells)

    @property
    def runs_outside(self) -> int:
        return sum(c.runs for c in self.cells.values() if not c.inside)


@dataclass
class ThrowComparison(AxisComparison):
    throws: list[ThrowRuns] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for t in self.throws:
            (won, covered), (won_not, uncovered) = t.total(True), t.total(False)
            lines.append(f"[{t.throw}] {t.req.describe()}, {' x '.join(map(str, t.req.bins))} cells, >= {t.req.min_episodes} episodes each")
            if t.runs_outside:
                lines.append(f"  {t.runs_outside} run(s) had a throw outside your ranges")
            lines.append(f"  covered: {covered}/{covered + uncovered} runs ({pct(covered, covered + uncovered)})")
            lines += [f"  success: {rate(won, covered)} covered vs {rate(won_not, uncovered)} not covered", ""]
        return lines

    def tables(self) -> list[ReportTable]:
        rows, notes = [], []
        for t in self.throws:
            (won, covered), (won_not, uncovered) = t.total(True), t.total(False)
            if t.runs_outside:
                notes.append(f"{t.throw}: {t.runs_outside} run(s) had a throw outside your ranges")
            rows.append([
                t.throw, " x ".join(str(n) for n in t.req.bins), f">= {t.req.min_episodes}",
                f"{covered}/{covered + uncovered} ({pct(covered, covered + uncovered)})", rate(won, covered), rate(won_not, uncovered),
            ])
        columns = ["Throw", "Grid", "Episodes per cell", "Runs covered", "Success covered", "Success not covered"]
        return [ReportTable("Throw Coverage: rollout runs", columns, rows, notes)] if rows else []

    def hint_lines(self) -> list[str]:
        lines = []
        for t in self.throws:
            for c in sorted(t.cells.values(), key=lambda c: (c.successes - c.runs, c.cell)):
                failed = f"{c.runs} run(s), {c.runs - c.successes} failed"
                if c.covered:
                    continue
                if c.inside:
                    lines.append(f"  {t.throw}: record more throws with {t.req.describe(c.cell)} (has {c.episodes}, needs {t.req.min_episodes}; {failed})")
                else:
                    lines.append(f"  {t.throw}: {failed} outside your ranges; widen the ranges in the spec and in the recording")
        return (["Throws: where to record more episodes:", *lines, ""]) if lines else []


def compare_throws(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> ThrowComparison:
    result = ThrowComparison(axis, {})
    reqs = [r for r in requirements(graph, dataset) if r.valid]
    if not reqs:
        result.errors.append("The spec has no valid throw requirement; nothing to compare")
        return result
    demonstrated = episode_throws(graph, dataset)
    runs: dict[str, dict[int, Throw]] = {}
    outcome: dict[int, bool] = {}
    nodes: dict[int, URIRef] = {}
    for row in graph.query(RUN_THROWS_QUERY, initNs={"cp": CP}, initBindings={"rollout": rollout}):
        index = int(row["index"])
        outcome[index], nodes[index] = str(row.status) == "succeeded", row.run
        runs.setdefault(str(row.name), {})[index] = (dec(row.x), dec(row.y), dec(row.t))
    result.run_covered = {index: True for index in outcome}
    for req in reqs:
        counts = cell_counts(req, demonstrated.get(req.throw, {}))
        compared = ThrowRuns(req.throw, req, counts=[counts[k] for k in range(req.size)])
        for index, throw in sorted(runs.get(req.throw, {}).items()):
            lattice = req.lattice(throw)
            inside = req.inside(lattice)
            episodes = counts[req.index(lattice)] if inside else 0
            cell = compared.cells.setdefault(lattice, ThrowRunCell(lattice, inside, episodes, inside and episodes >= req.min_episodes))
            cell.runs += 1
            cell.successes += outcome[index]
            if not cell.covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/throw/{nodes[index].rsplit('/', 1)[-1]}/{req.throw}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in (
                (RDF.type, CP.ThrowPlacement), (CP.ofRun, nodes[index]), (CP.ofRequirement, req.iri),
                *_lattice_triples(lattice), (CP.covered, Literal(cell.covered)),
            ):
                result.derived.add((placement, p, o))
            if inside:
                result.derived.add((placement, CP.inThrowCell, req.cell_iri(req.index(lattice))))
        result.throws.append(compared)
        (won, _), (won_not, uncovered) = compared.total(True), compared.total(False)
        if uncovered:
            nodes_not_covered = [f"{req.throw}/cell/{c.cell}" for c in compared.cells.values() if not c.covered]
            message = f"'{req.throw}': {uncovered} run(s) had throws the dataset does not cover ({uncovered - won_not} failed)"
            result.findings.append(Finding("Warning", message, nodes_not_covered, axis))
    return result


def _lattice_triples(cell: Cell) -> list[tuple[URIRef, Literal]]:
    return [(p, Literal(i, datatype=XSD.integer)) for p, i in zip((CP.cellI, CP.cellJ, CP.cellLayer), cell)]
