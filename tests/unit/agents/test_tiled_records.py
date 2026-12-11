from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from bluesky import plan_stubs as bps
from bluesky_adaptive.plans import optimize, optimize_in_run, sample_suggestions
from bluesky_adaptive.protocols import AcquisitionPlan, OptimizationProblem
from tiled import catalog
from tiled.client import Context, from_context
from tiled.client.container import Container
from tiled.server.app import build_app

from tst_sim_tools.agents.tiled_records import (
    OPTIMIZATION_KEY,
    OPTIMIZATION_SPEC,
    RUN_UID_FIELD,
    RUNS_KEY,
    SUGGESTION_ID_FIELD,
    OptimizationTiledWriter,
)


class ScriptedOptimizer:
    """Suggest points first, first + 1, ... in order."""

    def __init__(self, first: int = 0) -> None:
        self._next = first

    def suggest(self, num_points: int | None = None) -> list[dict[str, Any]]:
        start, self._next = self._next, self._next + (num_points or 1)
        return [{"_id": i, "x": float(i)} for i in range(start, self._next)]

    def ingest(self, points: Sequence[Mapping]) -> None:
        pass

    def get_best_points(self) -> Sequence[tuple[Any, Mapping, Mapping]]:
        return []


class Evaluation:
    """Score a point by its parameter, optionally with one more outcome."""

    def __init__(self) -> None:
        self.extra_outcome = False
        self.fail = False

    def __call__(self, uid: Any, suggestions: Sequence[Mapping], /) -> list[dict[str, Any]]:
        if self.fail:
            raise RuntimeError("detector timed out")
        extra = {"width": 1.0} if self.extra_outcome else {}
        return [{"_id": s["_id"], "score": 10.0 - s["x"], "intensity": 100.0, **extra} for s in suggestions]


class InRunEvaluation(Evaluation):
    """The same outcomes, for points acquired inside the run that ``optimize_in_run`` opens."""


def acquire(suggestions, actuators, sensors=None, md=None, **kwargs):
    yield from bps.null()
    return f"acquisition-{suggestions[0]['_id']}"


def acquire_in_run(suggestions, actuators, sensors=None, **kwargs):
    yield from bps.null()
    return tuple(suggestion["_id"] for suggestion in suggestions)


@pytest.fixture
def processed(tmp_path: Path) -> Generator[Container]:
    tiled_catalog = catalog.in_memory(
        writable_storage={"filesystem": str(tmp_path / "data"), "sql": f"duckdb:///{tmp_path / 'catalog.db'}"}
    )
    with Context.from_app(build_app(tiled_catalog)) as context:
        yield from_context(context).create_container("processed")


def make_problem(
    evaluation: Evaluation, *, first: int = 0, optimization_uid: str = "opt-1"
) -> OptimizationProblem[str]:
    return OptimizationProblem(
        optimizer=ScriptedOptimizer(first),
        actuators=[],
        sensors=[],
        evaluation_function=evaluation,
        acquisition_plan=cast(AcquisitionPlan[str], acquire),
        optimization_uid=optimization_uid,
    )


def test_writer_appends_each_run_to_its_optimization_across_writers(run_engine, processed: Container) -> None:
    problem = make_problem(Evaluation())

    run_engine(optimize(problem, iterations=2, n_points=2, callbacks=[OptimizationTiledWriter(processed)]))
    # A new writer, as in a later session, adds to the recorded optimization
    run_engine(sample_suggestions(problem, [{"_id": 4, "x": 4.0}], callbacks=[OptimizationTiledWriter(processed)]))

    record = processed["opt-1"]
    assert [spec.name for spec in record.specs] == [OPTIMIZATION_SPEC]
    assert record.metadata["bluesky-adaptive"]["optimization_uid"] == "opt-1"

    runs = record[RUNS_KEY].read()
    first_run, second_run = runs["run_uid"].iloc[[0, 2]]
    assert list(zip(runs["run_uid"], runs["document"], strict=True)) == [
        (first_run, "start"),
        (first_run, "stop"),
        (second_run, "start"),
        (second_run, "stop"),
    ]
    starts = runs[runs["document"] == "start"]
    assert starts["entry_point"].tolist() == ["optimize", "sample_suggestions"]
    stops = runs[runs["document"] == "stop"]
    assert stops["exit_status"].tolist() == ["success", "success"]
    assert stops["num_points"].tolist() == [4, 1]

    points = record[OPTIMIZATION_KEY].read()
    assert points[SUGGESTION_ID_FIELD].tolist() == ["0", "1", "2", "3", "4"]
    assert points[RUN_UID_FIELD].tolist() == [first_run] * 4 + [second_run]
    assert points["score"].tolist() == [10.0, 9.0, 8.0, 7.0, 6.0]
    assert record[OPTIMIZATION_KEY].metadata["object_keys"] == {"parameters": ["x"], "outcomes": ["score", "intensity"]}


def test_writer_continues_an_optimization_under_another_driver(run_engine, processed: Container) -> None:
    writer = OptimizationTiledWriter(processed)
    run_engine(optimize(make_problem(Evaluation()), n_points=2, callbacks=[writer]))
    # The same optimization, driven by optimize_in_run with its own acquisition plan and evaluation function
    in_run = OptimizationProblem(
        optimizer=ScriptedOptimizer(first=2),
        actuators=[],
        sensors=[],
        evaluation_function=InRunEvaluation(),
        acquisition_plan=cast(AcquisitionPlan[tuple], acquire_in_run),
        optimization_uid="opt-1",
    )
    run_engine(optimize_in_run(in_run, n_points=2, callbacks=[writer]))

    record = processed["opt-1"]
    starts = record[RUNS_KEY].read().query("document == 'start'")
    assert starts["entry_point"].tolist() == ["optimize", "optimize_in_run"]
    assert record[OPTIMIZATION_KEY].read()[SUGGESTION_ID_FIELD].tolist() == ["0", "1", "2", "3"]


def test_writer_records_why_a_run_failed(run_engine, processed: Container) -> None:
    evaluation = Evaluation()
    problem = make_problem(evaluation)
    writer = OptimizationTiledWriter(processed)
    run_engine(optimize(problem, callbacks=[writer]))

    evaluation.fail = True
    with pytest.raises(RuntimeError, match="detector timed out"):
        run_engine(optimize(problem, callbacks=[writer]))

    stops = processed["opt-1"][RUNS_KEY].read().query("document == 'stop'")
    assert stops["exit_status"].tolist() == ["success", "fail"]
    assert "detector timed out" in stops["reason"].iloc[1]
    assert processed["opt-1"][OPTIMIZATION_KEY].read()[SUGGESTION_ID_FIELD].tolist() == ["0"]


def test_writer_rejects_a_run_it_already_recorded(run_engine, processed: Container) -> None:
    documents: list[tuple[str, dict]] = []
    callbacks = [OptimizationTiledWriter(processed), lambda name, doc: documents.append((name, doc))]
    run_engine(optimize(make_problem(Evaluation()), callbacks=callbacks))
    replay = OptimizationTiledWriter(processed)

    with pytest.raises(ValueError, match="The start of run .* is already recorded"):
        replay(*documents[0])


def test_writer_rejects_a_suggestion_it_already_recorded(run_engine, processed: Container) -> None:
    run_engine(optimize(make_problem(Evaluation()), callbacks=[OptimizationTiledWriter(processed)]))
    # Another optimizer that reuses the optimization UID suggests "0" again
    restarted = make_problem(Evaluation())

    with pytest.raises(ValueError, match="Suggestion '0' of optimization 'opt-1' is already recorded"):
        run_engine(optimize(restarted, callbacks=[OptimizationTiledWriter(processed)]))


def test_writer_requires_a_migration_for_new_columns(run_engine, processed: Container) -> None:
    evaluation = Evaluation()
    problem = make_problem(evaluation)
    writer = OptimizationTiledWriter(processed)
    run_engine(optimize(problem, callbacks=[writer]))

    evaluation.extra_outcome = True
    with pytest.raises(ValueError, match="migrate the recorded one to the new columns"):
        run_engine(optimize(problem, callbacks=[writer]))

    assert processed["opt-1"][OPTIMIZATION_KEY].read().columns.tolist().count("width") == 0


def test_writer_rejects_a_run_that_redefines_its_optimization(run_engine, processed: Container) -> None:
    problem = make_problem(Evaluation())
    writer = OptimizationTiledWriter(processed)
    run_engine(optimize(problem, callbacks=[writer], metadata={"sample": "s1"}))

    with pytest.raises(ValueError, match="defines optimization 'opt-1' differently"):
        run_engine(optimize(problem, callbacks=[writer], metadata={"sample": "s2"}))

    assert processed["opt-1"].metadata["sample"] == "s1"
    assert processed["opt-1"][RUNS_KEY].read()["document"].tolist() == ["start", "stop"]
