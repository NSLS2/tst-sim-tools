"""Script to initialize the namespace for running Bluesky."""

import matplotlib.pyplot as plt
import nslsii
import numpy as np
import ophyd_async.epics.core._aioca as _ophyd_aioca  # noqa: PLC2701
from bluesky import RunEngine
from bluesky.callbacks.best_effort import BestEffortCallback
from bluesky.plan_stubs import mv, rd
from bluesky.plans import count, grid_scan, list_scan, rel_scan, scan
from bluesky_tiled_plugins import TiledWriter
from IPython import get_ipython

from tst_sim_tools.plans.bmm import (
    acquire_with_energy_scan,
    change_energy_stub,
    scan_energy,
)
from tst_sim_tools.startup.storage import (
    PROCESSED_KEY,
    RAW_KEY,
    TiledChoice,
    child_container,
    data_directory,
    tiled_choice,
)

# FIXME:
# RunEngine imports pyepics. Reusing pyepics' CA context makes
# aioca/ophyd-async signal connections time out against caproto IOCs.
_ophyd_aioca._use_pyepics_context_if_imported = lambda: None  # noqa: SLF001

RE = RunEngine({})
# Before devices connect, so their ophyd-async log records are captured too.
# Files go to $BLUESKY_JSON_LOG_DIR (default /var/log/bluesky); nslsii warns and skips them if it is unwritable.
nslsii.configure_bluesky_json_logging(ipython=get_ipython(), RE=RE)
nslsii.configure_bluesky_tracing()


# --- Tiled setup ---
if tiled_choice != TiledChoice.SIMPLE:
    from tiled.client import from_uri

    if tiled_choice == TiledChoice.PROD:
        print("Will connect to tiled...")
        raw_client = from_uri("https://tiled.nsls2.bnl.gov")["tst/migration"]
    else:
        print("Will connect to tiled-staging...")
        raw_client = from_uri("https://tiled-staging.nsls2.bnl.gov")["tst/raw"]
else:
    from tiled.client import simple

    print("Will connect to local tiled...")
    root_client = simple(directory=data_directory, readable_storage=data_directory)
    raw_client = child_container(root_client, RAW_KEY)
    # Optimization records, for the processed argument of the agents in tst_sim_tools.agents.energy_alignment
    processed_client = child_container(root_client, PROCESSED_KEY)

tw = TiledWriter(raw_client)
RE.subscribe(tw)

from tst_sim_tools.startup.devices import *
