"""Record Bluesky Adaptive optimizations in a ``processed`` Tiled container, from the documents of their runs.

An agent sends the documents of its optimization runs to its subscribed callbacks, separately from the RunEngine
that writes the acquisition runs. :class:`OptimizationTiledWriter` is such a callback. Each optimization, identified
by ``start["bluesky-adaptive"]["optimization_uid"]``, gets one container that its runs only ever append to::

    processed/<optimization_uid>/   spec "BlueskyAdaptiveOptimization", metadata: the optimization's definition
        optimization                one row per evaluated point: its suggestion ID, parameters and outcomes
        runs                        one row per start and per stop document of the optimization's runs

The record holds what every driver of an optimization shares, whether ``optimize``, ``optimize_in_run`` or the Queue
Server runner: the optimizer's parameters and outcomes. How a run acquires and evaluates points differs between
drivers: its loop and the loop's arguments, its acquisition plan and evaluation function, and the acquisition UIDs
they pass between them. The record leaves those out, so one optimization can continue under any driver. Acquisition
runs that record their optimization's UID link the record to its raw data.

Everything stored comes from the documents, so the same documents written to an empty container produce the same
container.
"""

import json
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
from tiled.client.container import Container
from tiled.client.dataframe import DataFrameClient

OPTIMIZATION_SPEC = "BlueskyAdaptiveOptimization"
OPTIMIZATION_KEY = "optimization"
RUNS_KEY = "runs"
# Field of the suggestion ID in the events of bluesky-adaptive's optimization runs, the key of the optimization table
SUGGESTION_ID_FIELD = "adaptive_suggestion_id"
# Columns added to the optimization table. bluesky-adaptive rejects parameter and outcome names with this prefix.
RUN_UID_FIELD = "adaptive_run_uid"
TIME_FIELD = "adaptive_time"
RUNS_SCHEMA = pa.schema(
    [
        ("run_uid", pa.string()),
        ("document", pa.string()),
        ("time", pa.float64()),
        ("entry_point", pa.string()),
        ("exit_status", pa.string()),
        ("reason", pa.string()),
        ("num_points", pa.int64()),
    ]
)
"""Schema of the runs table. A start row fills ``entry_point``, a stop row the three columns after it."""
# Event fields whose meaning depends on the driver: its loop's iteration, and the UID its acquisition plan returned
_DRIVER_FIELDS = frozenset({"adaptive_iteration", "adaptive_acquisition_uid"})
# The "bluesky-adaptive" start keys that define the optimization for every driver
_DEFINITION_ADAPTIVE_KEYS = ("optimization_uid", "optimizer", "optimizer_metadata")
# Top-level start keys that are not metadata of the optimization: those the loops set for each run, and copies of
# "bluesky-adaptive" keys that bluesky-adaptive keeps for backward compatibility
_RUN_KEYS = frozenset({"uid", "time", "plan_name", "iterations", "n_points", "checkpoint_interval", "suggestions"})
_LEGACY_KEYS = frozenset({"evaluation_function", "acquisition_plan", "optimizer", "sensors", "actuators"})
_ARROW_TYPES = {"number": pa.float64(), "integer": pa.int64(), "boolean": pa.bool_(), "string": pa.string()}


def optimization_definition(start: Mapping[str, Any]) -> dict[str, Any]:
    """Return the definition of the optimization an optimization run's start document belongs to.

    The definition is what every driver of the optimization shares: under ``"bluesky-adaptive"``, the optimization
    UID, the optimizer, and the metadata of an optimizer that describes itself, such as its objective and
    constraints, plus the agent's metadata at the top level. It leaves out what depends on the run or its driver:
    the run's UID and time, its loop and the loop's arguments, the suggestions given to it, and its acquisition plan,
    evaluation function, sensors and actuators.

    Parameters
    ----------
    start
        Start document of an optimization run.

    Returns
    -------
    dict[str, Any]
        The definition, as JSON values.
    """
    definition = {key: value for key, value in start.items() if key not in _RUN_KEYS | _LEGACY_KEYS}
    adaptive = start["bluesky-adaptive"]
    definition["bluesky-adaptive"] = {key: adaptive[key] for key in _DEFINITION_ADAPTIVE_KEYS if key in adaptive}
    return json.loads(json.dumps(definition))


def _optimization_schema(data_keys: Mapping[str, Mapping[str, Any]]) -> pa.Schema:
    """Return the optimization table's schema for the data keys of a run's primary stream."""

    def arrow_type(data_key: Mapping[str, Any]) -> pa.DataType:
        dtype_numpy = data_key.get("dtype_numpy")
        if not dtype_numpy:
            return _ARROW_TYPES[data_key["dtype"]]
        numpy_dtype = np.dtype(dtype_numpy)
        # Strings vary in length between runs, which does not change the column
        return pa.string() if numpy_dtype.kind in "SU" else pa.from_numpy_dtype(numpy_dtype)

    columns = [(key, arrow_type(data_key)) for key, data_key in data_keys.items()]
    return pa.schema([*columns, (RUN_UID_FIELD, pa.string()), (TIME_FIELD, pa.float64())])


@dataclass
class _Table:
    """An appendable table and the keys of its rows."""

    client: DataFrameClient
    schema: pa.Schema
    keys: set[Hashable]

    def append(self, key: Hashable, row: Mapping[str, Any], what: str) -> None:
        """Append ``row``, which ``what`` describes in the error raised if its key is already recorded."""
        if key in self.keys:
            raise ValueError(f"{what} is already recorded.")
        self.client.append_partition(0, pa.Table.from_pylist([row], schema=self.schema))
        self.keys.add(key)


@dataclass
class _Optimization:
    node: Container
    definition: dict[str, Any]
    runs: _Table
    points: _Table | None = None


@dataclass
class _Run:
    optimization: _Optimization
    uid: str


class OptimizationTiledWriter:
    """Write the optimization runs of Bluesky Adaptive agents to a ``processed`` Tiled container.

    Subscribe an instance to an agent with ``agent.subscribe(writer)``. The layout is described in the module
    docstring.

    - **Definition.** The first run of an optimization creates its container, whose metadata is
      :func:`optimization_definition` of the run's start document. Every later run must have the same definition.
    - **optimization.** One row per event of a run's ``"primary"`` stream: its suggestion ID, parameters and
      outcomes, plus the columns ``adaptive_run_uid`` and ``adaptive_time``. The event's iteration and acquisition
      UID depend on the driver and are left out. The first run's descriptor fixes the columns and their types, and
      the table's metadata holds their ``data_keys`` and the ``object_keys``. Later runs must have the same columns
      and types. The suggestion ID is the table's key.
    - **runs.** One row per start and per stop document, with the columns of :data:`RUNS_SCHEMA`. The run UID and
      the document name are the table's key.

    An optimization's container is only ever appended to. Runs of an optimization whose container exists, such as one
    continued in another session, add to it. Rows are written as their documents arrive, so other clients can follow
    an optimization while it runs. Keys are tracked in memory, so write each optimization with one writer at a time.

    Parameters
    ----------
    processed
        Container that receives one container per optimization.

    Raises
    ------
    ValueError
        When a run's definition, or the columns or types of its ``"primary"`` stream, differ from those of its
        optimization, which needs a new optimization or a migration of the existing one. When a run or a suggestion
        ID is already recorded, or a run has a stream other than ``"primary"``.
    """

    def __init__(self, processed: Container) -> None:
        self._processed = processed
        self._optimizations: dict[str, _Optimization] = {}
        self._runs: dict[str, _Run] = {}
        self._descriptors: dict[str, tuple[_Run, _Table]] = {}

    def __call__(self, name: str, doc: Mapping[str, Any]) -> None:
        """Record one document of an optimization run."""
        if name == "start":
            self._start(doc)
        elif name == "descriptor":
            self._descriptor(doc)
        elif name == "event":
            run, points = self._descriptors[doc["descriptor"]]
            suggestion_id = doc["data"][SUGGESTION_ID_FIELD]
            values = {key: value for key, value in doc["data"].items() if key not in _DRIVER_FIELDS}
            points.append(
                suggestion_id,
                {**values, RUN_UID_FIELD: run.uid, TIME_FIELD: doc["time"]},
                f"Suggestion {suggestion_id!r} of optimization {run.optimization.node.item['id']!r}",
            )
        elif name == "stop":
            run = self._runs.pop(doc["run_start"])
            self._descriptors = {uid: entry for uid, entry in self._descriptors.items() if entry[0] is not run}
            self._append_run_document(
                run,
                "stop",
                time=doc["time"],
                exit_status=doc["exit_status"],
                reason=doc.get("reason", ""),
                num_points=doc.get("num_events", {}).get("primary", 0),
            )
        else:
            raise ValueError(f"Optimization runs have no {name!r} documents.")

    def _start(self, doc: Mapping[str, Any]) -> None:
        optimization_uid = doc["bluesky-adaptive"]["optimization_uid"]
        definition = optimization_definition(doc)
        optimization = self._optimizations.get(optimization_uid)
        if optimization is None:
            optimization = self._open(optimization_uid, definition)
            self._optimizations[optimization_uid] = optimization
        if definition != optimization.definition:
            raise ValueError(
                f"Run {doc['uid']!r} defines optimization {optimization_uid!r} differently from its recorded runs. "
                "Start a new optimization, or migrate the recorded one to the new definition."
            )
        run = _Run(optimization, doc["uid"])
        self._append_run_document(run, "start", time=doc["time"], entry_point=doc["bluesky-adaptive"]["entry_point"])
        self._runs[doc["uid"]] = run

    def _open(self, optimization_uid: str, definition: dict[str, Any]) -> _Optimization:
        """Return the optimization's container, creating it with ``definition`` if it does not exist."""
        if optimization_uid not in self._processed:
            node = self._processed.create_container(optimization_uid, metadata=definition, specs=[OPTIMIZATION_SPEC])
            runs = node.create_appendable_table(RUNS_SCHEMA, key=RUNS_KEY)
            return _Optimization(node, definition, _Table(runs, RUNS_SCHEMA, set()))
        node = self._processed[optimization_uid]
        runs_client = node[RUNS_KEY]
        recorded_runs = runs_client.read(columns=["run_uid", "document"])
        optimization = _Optimization(
            node,
            json.loads(json.dumps(node.metadata_copy()[0])),
            _Table(runs_client, RUNS_SCHEMA, set(zip(recorded_runs["run_uid"], recorded_runs["document"], strict=True))),
        )
        if OPTIMIZATION_KEY in node:
            client = node[OPTIMIZATION_KEY]
            schema = _optimization_schema(client.metadata_copy()[0]["data_keys"])
            optimization.points = _Table(client, schema, set(client.read(columns=[SUGGESTION_ID_FIELD])[SUGGESTION_ID_FIELD]))
        return optimization

    def _descriptor(self, doc: Mapping[str, Any]) -> None:
        run = self._runs[doc["run_start"]]
        if doc["name"] != "primary":
            raise ValueError(f"Optimization runs record one stream, 'primary', but run {run.uid!r} has {doc['name']!r}.")
        optimization = run.optimization
        data_keys = {key: data_key for key, data_key in doc["data_keys"].items() if key not in _DRIVER_FIELDS}
        schema = _optimization_schema(data_keys)
        points = optimization.points
        if points is None:
            client = optimization.node.create_appendable_table(
                schema,
                key=OPTIMIZATION_KEY,
                metadata={"data_keys": data_keys, "object_keys": doc.get("object_keys", {})},
            )
            points = optimization.points = _Table(client, schema, set())
        else:
            # Rows are appended by column name, so only the columns and their types must match, not their order
            columns = dict(zip(schema.names, map(str, schema.types), strict=True))
            recorded = dict(zip(points.schema.names, map(str, points.schema.types), strict=True))
            if columns != recorded:
                raise ValueError(
                    f"Run {run.uid!r} records the columns {columns!r}, but optimization "
                    f"{optimization.node.item['id']!r} has {recorded!r}. Start a new optimization, or migrate the "
                    "recorded one to the new columns."
                )
        self._descriptors[doc["uid"]] = (run, points)

    @staticmethod
    def _append_run_document(run: _Run, document: str, **columns: Any) -> None:
        run.optimization.runs.append(
            (run.uid, document),
            {"run_uid": run.uid, "document": document, **columns},
            f"The {document} of run {run.uid!r} of optimization {run.optimization.node.item['id']!r}",
        )
