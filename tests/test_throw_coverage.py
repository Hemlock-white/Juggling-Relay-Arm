"""Throw Coverage axis: ingest, verify and compare on small made-up datasets (no simulator needed)."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "my_specs" / "juggling_catch" / "throw_coverage.ttl"
SMALL_SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/mine#> .
spec:axis a cp:ThrowCoverageAxis ; cp:hasRequirement spec:req .
spec:req a cp:ThrowRequirement ; cp:throwName "ball" ;
    cp:landingXMin {x0} ; cp:landingXMax 0.1 ; cp:landingYMin -0.1 ; cp:landingYMax 0.1 ;
    cp:flightTimeMin 0.4 ; cp:flightTimeMax 0.6 ;
    cp:numBinsLandingX {bins} ; cp:numBinsLandingY 2 ; cp:numBinsFlightTime 2 ; cp:minEpisodesPerCell 1 .
"""
CENTRES = list(itertools.product((-0.05, 0.05), (-0.05, 0.05), (0.45, 0.55)))  # one throw in each of the 2 x 2 x 2 cells


def make_dataset(root: Path, throws: list[tuple[float, float, float]], column: str = "throw.ball") -> Path:
    vector = lambda n: {"dtype": "float32", "shape": [n], "names": None}  # noqa: E731
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 50, "total_episodes": len(throws), "features": {"object_position.ball": vector(3), column: vector(3)},
    }))
    rows = [(e, f, throw) for e, throw in enumerate(throws) for f in range(2)]
    pq.write_table(pa.table({
        "episode_index": pa.array([e for e, _, _ in rows], pa.int64()), "frame_index": pa.array([f for _, f, _ in rows], pa.int64()),
        "object_position.ball": pa.array([[0.65, -0.07, 1.05]] * len(rows), pa.list_(pa.float32())),
        column: pa.array([list(t) for _, _, t in rows], pa.list_(pa.float32())),
    }), root / "data" / "file-000.parquet")
    return root


def make_log(path: Path, runs: list[tuple[tuple[float, float, float], bool]], factor: str = "throw") -> Path:
    lines = [{"type": "header", "version": 1}]
    for i, (throw, caught) in enumerate(runs):
        lines.append({"type": "episode", "episode": i, "status": "succeeded" if caught else "failed", "factors": {factor: {"ball": list(throw)}}})
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def store(cwd: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "store.py"), *map(str, args)], cwd=cwd, capture_output=True, text=True)


@pytest.fixture
def spec(tmp_path: Path) -> Path:
    path = tmp_path / "throw.ttl"
    path.write_text(SMALL_SPEC.format(x0=-0.1, bins=2))
    return path


def ingest(tmp_path: Path, throws) -> None:
    result = store(tmp_path, "ingest", "--dataset", make_dataset(tmp_path / "ds", throws))
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_cell_covered_passes(tmp_path: Path, spec: Path) -> None:
    ingest(tmp_path, CENTRES)
    result = store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "covered 8/8 cells" in result.stdout
    assert (tmp_path / "stores/ds/figures/throw__ball_throw.png").is_file()


def test_missing_cell_is_reported(tmp_path: Path, spec: Path) -> None:
    ingest(tmp_path, CENTRES[:-1])
    result = store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec, "--json", "r.json")
    assert result.returncode == 1
    assert "covered 7/8 cells" in result.stdout
    assert "cell (1, 1, 1)" in (tmp_path / "r.json").read_text()


def test_throw_outside_the_ranges_warns_and_does_not_count(tmp_path: Path, spec: Path) -> None:
    ingest(tmp_path, [*CENTRES[:-1], (0.05, 0.05, 0.75)])
    result = store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec)
    assert result.returncode == 1 and "covered 7/8 cells" in result.stdout
    assert "outside the required ranges" in result.stdout


def test_range_edges_belong_to_the_grid(tmp_path: Path, spec: Path) -> None:
    ingest(tmp_path, [*CENTRES[:-1], (0.1, 0.1, 0.6)])
    assert store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec).returncode == 0


def test_dataset_without_throws_is_an_error(tmp_path: Path, spec: Path) -> None:
    make_dataset(tmp_path / "ds", CENTRES, column="other.ball")
    assert store(tmp_path, "ingest", "--dataset", tmp_path / "ds").returncode == 0
    result = store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec)
    assert result.returncode != 0 and "throw.ball" in result.stdout + result.stderr


@pytest.mark.parametrize(("x0", "bins", "message"), [(0.2, 2, "landingXMin must be < landingXMax"), (-0.1, 0, "numBinsLandingX must be at least 1")])
def test_bad_spec_is_an_error(tmp_path: Path, x0: float, bins: int, message: str) -> None:
    ingest(tmp_path, CENTRES)
    (tmp_path / "bad.ttl").write_text(SMALL_SPEC.format(x0=x0, bins=bins))
    result = store(tmp_path, "verify", "--store", "stores/ds", "--spec", tmp_path / "bad.ttl")
    assert result.returncode != 0 and message in result.stdout + result.stderr


def test_compare_separates_covered_and_uncovered_throws(tmp_path: Path, spec: Path) -> None:
    ingest(tmp_path, CENTRES[:4])  # only landing x < 0
    store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec)
    log = make_log(tmp_path / "run.jsonl", [(CENTRES[0], True), (CENTRES[1], True), (CENTRES[5], False), (CENTRES[6], True), ((0.3, 0.0, 0.5), False)])
    result = store(tmp_path, "compare", "--store", "stores/ds", "--spec", spec, "--rollout-log", log, "--json", "c.json")
    assert "covered: 2/5 runs" in result.stdout, result.stdout + result.stderr
    assert '"1,0,1"' in (tmp_path / "c.json").read_text()
    assert "2/2" in result.stdout and "1/3" in result.stdout
    assert "record more throws with" in result.stdout and "outside your ranges" in result.stdout
    assert list((tmp_path / "stores/ds/figures/compare").glob("*_throw.png"))


def test_rollout_without_throws_is_rejected(tmp_path: Path, spec: Path) -> None:
    ingest(tmp_path, CENTRES)
    store(tmp_path, "verify", "--store", "stores/ds", "--spec", spec)
    log = make_log(tmp_path / "run.jsonl", [(CENTRES[0], True)], factor="object_position")
    assert store(tmp_path, "compare", "--store", "stores/ds", "--spec", spec, "--rollout-log", log).returncode != 0


def test_group_spec_matches_the_task_ranges() -> None:
    """my_specs/juggling_catch covers exactly the throws the robot is evaluated on, and the recorder aims at its cells."""
    from decimal import Decimal

    from rdflib import Graph

    from data_verification.graph import CP
    from juggling.config import FULL_RANGE
    from juggling.coverage import BINS, balanced_cells, cell_of, cell_range

    graph = Graph().parse(SPEC, format="turtle")
    req = next(graph.subjects(None, CP.ThrowRequirement))
    value = lambda p: float(Decimal(str(graph.value(req, CP[p]))))  # noqa: E731
    for name, (lo, hi) in (("landingX", FULL_RANGE.x), ("landingY", FULL_RANGE.y), ("flightTime", FULL_RANGE.flight_time)):
        assert (value(f"{name}Min"), value(f"{name}Max")) == (lo, hi)
    assert tuple(value(f"numBins{n}") for n in ("LandingX", "LandingY", "FlightTime")) == BINS
    for k in range(27):
        r = cell_range(k)
        assert cell_of([sum(axis) / 2 for axis in (r.x, r.y, r.flight_time)]) == k
    counts = [balanced_cells(150).count(k) for k in range(27)]
    assert min(counts) >= value("minEpisodesPerCell")
