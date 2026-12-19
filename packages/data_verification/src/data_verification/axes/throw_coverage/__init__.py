"""Throw Coverage axis: do the demonstrations cover where and when the ball arrives?

The course's three axes describe how a scene looks when an episode starts. When the object is thrown, the start says
little: what the robot has to handle is the landing point and the time it has. This axis checks both.

Files:
  ontology.ttl        ThrowCoverageAxis, its requirement, throws, cells, run placements
  shapes.ttl          SHACL rules on the dataset (every episode has the throw, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has the throw)
  coverage.py         per-cell episode counts (verify) and run placements (compare)
"""

from __future__ import annotations

import math
from pathlib import Path

from rdflib import Graph, Literal, URIRef

from ...dataset import THROW_KEY_PREFIX, THROW_NAMES, read_first_frame_vectors
from ...graph import CP, add_throw
from ...rollout_log import RolloutLog
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_throws, compare_throws, required_throws

_RANGES = [(CP.landingXMin, CP.landingXMax), (CP.landingYMin, CP.landingYMax), (CP.flightTimeMin, CP.flightTimeMax)]
_NUMBER_FIELDS = [field for pair in _RANGES for field in pair]
_WHOLE_FIELDS = [CP.numBinsLandingX, CP.numBinsLandingY, CP.numBinsFlightTime, CP.minEpisodesPerCell]


class ThrowCoverageVerifier(Verifier):
    name = "throw_coverage"
    axis_class = CP.ThrowCoverageAxis
    package = __name__

    def recorded_names(self, graph: Graph, dataset: URIRef) -> list[str]:
        return sorted(str(n) for n in graph.objects(dataset, CP.recordedThrow))

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        errors = []
        for name, episodes in sorted(read_first_frame_vectors(root, THROW_KEY_PREFIX, len(THROW_NAMES)).items()):
            graph.add((dataset, CP.recordedThrow, Literal(name)))
            for episode_index, values in sorted(episodes.items()):
                if all(math.isnan(v) for v in values):  # no throw by design (relay v2 pick practice)
                    graph.add((URIRef(f"{dataset}/episode/{episode_index}"), CP.withoutThrow, Literal(name)))
                    continue
                if not all(math.isfinite(v) for v in values):
                    errors.append(f"Episode {episode_index}: non-finite throw for '{name}'")
                    continue
                add_throw(graph, URIRef(f"{dataset}/episode/{episode_index}"), name, *values)
        return errors

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        for run in log.runs:
            for name, values in run.throws.items():
                add_throw(graph, URIRef(f"{rollout}/run/{run.index}"), name, *values)
        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.ThrowCoverageAxis)):
            return []
        label = lambda n: spec.value(n, CP.throwName)  # noqa: E731
        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, _NUMBER_FIELDS, _WHOLE_FIELDS, label)
        if errors:
            return errors
        for req in spec.subjects(None, CP.ThrowRequirement):
            name = label(req) or req
            for low, high in _RANGES:
                lo, hi = number(spec, req, low), number(spec, req, high)
                if None not in (lo, hi) and not lo < hi:
                    errors.append(f"{name}: {_local(low)} must be < {_local(high)}, got {lo:g}..{hi:g}")
            for field in _WHOLE_FIELDS:
                value = number(spec, req, field)
                if value is not None and value < 1:
                    errors.append(f"{name}: {_local(field)} must be at least 1, got {value:g}")
        if not errors and not any(spec.subjects(None, CP.ThrowRequirement)):
            errors.append("Spec declares no cp:ThrowRequirement; nothing to check")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        return [
            f"Dataset has no 'throw.{name}' column, which the spec requires (record with python -m juggling.record)"
            for name in sorted(required_throws(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_throws(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_throws(graph, rollout, dataset, comparison, self.name)


def _local(prop: URIRef) -> str:
    return prop.split("#")[-1]
