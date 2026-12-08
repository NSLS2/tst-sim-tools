"""Where data goes: the Tiled server that records runs, and the directory detectors write their files to.

Chosen by the ``TILED`` environment variable: 0 (the default) a local Tiled server, 1 tiled-staging, 2 tiled.
With 0, detectors write to a new temporary directory, removed when the process exits.
"""

import os
import shutil
import tempfile
from enum import IntEnum
from multiprocessing.util import Finalize
from pathlib import Path


class TiledChoice(IntEnum):
    """Choice of tiled server to connect to."""

    SIMPLE = 0
    STAGING = 1
    PROD = 2


tiled_choice = int(os.getenv("TILED", "0"))

# Detector files must be readable by the Tiled server that records them; the local one keeps them with its catalog.
if tiled_choice == TiledChoice.SIMPLE:
    # A directory of this process's own: workers of other accounts on the host never share one. Its data does not
    # outlive the process.
    data_directory = Path(tempfile.mkdtemp(prefix="tst_testing-"))
    # Not atexit: RE Manager's worker is a forked multiprocessing child, which ends with os._exit and skips atexit
    # handlers. multiprocessing runs this finalizer when its child processes end, and through atexit in any other.
    Finalize(None, shutil.rmtree, args=(data_directory,), kwargs={"ignore_errors": True}, exitpriority=0)
else:
    data_directory = Path("/nsls2/data/tst/legacy")
