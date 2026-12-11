"""Where data goes: the Tiled server that records runs, and the directory detectors write their files to.

Chosen by the ``TILED`` environment variable: 0 (the default) a local Tiled server, 1 tiled-staging, 2 tiled. The
local server keeps acquisition runs in its ``raw`` container and optimization records in its ``processed`` one.
"""

import os
from enum import IntEnum
from pathlib import Path

from tiled.client.container import Container

RAW_KEY = "raw"
PROCESSED_KEY = "processed"


class TiledChoice(IntEnum):
    """Choice of tiled server to connect to."""

    SIMPLE = 0
    STAGING = 1
    PROD = 2


tiled_choice = int(os.getenv("TILED", "0"))

# Detector files must be readable by the Tiled server that records them; the local one keeps them with its catalog.
data_directory = Path("/tmp/tst_testing") if tiled_choice == TiledChoice.SIMPLE else Path("/nsls2/data/tst/legacy")


def child_container(parent: Container, key: str) -> Container:
    """Return the container ``key`` of ``parent``, creating it if it does not exist."""
    return parent[key] if key in parent else parent.create_container(key)
