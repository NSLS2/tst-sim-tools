"""Data acquisition GUI for the simulated TST/BMM beamline, built with daq-ui-kit."""

import argparse
import os
from pathlib import Path
from typing import Any

from daq_ui_kit.common._theme import apply_bnl_theme, saved_theme  # noqa: PLC2701 - no public way to restore the saved theme
from daq_ui_kit.common.about import QtAboutDialog
from daq_ui_kit.common.daq_window import QtDataAcquisitionWindow
from daq_ui_kit.common.logo import bnl_logo
from daq_ui_kit.core.run_engine_clients import RunEngineClient
from daq_ui_kit.devices.tabbed_detectors_widget import QtTabbedDetectorsWidget
from daq_ui_kit.launchers import launch_in_process_daq_window, start_ipython_with_gui
from qtpy.QtWidgets import QApplication, QDialog, QWidget

from tst_sim_tools.devices.detectors import XRTScreenDetector

PROFILES = Path(__file__).parent / "profiles"
# Names the plan history/queue directory under $XDG_STATE_HOME, and the logger the GUI log shows
APP_NAME = "tst_sim_tools"
TITLE = "TST Simulated Beamline"
# Plan tabs beside the detector viewers, by label; plans missing from the client's catalog are skipped
BMM_PLANS = {
    "Energy Scan": "scan_energy",
    "Change Energy": "change_energy_stub",
    "Count": "count",
    "Scan": "scan",
}
_SCREEN_CLASS = f"{XRTScreenDetector.__module__}.{XRTScreenDetector.__qualname__}"
_READ_TIMEOUT = 10.0


def _pv(re_client: RunEngineClient, signal: str) -> str:
    """Return the PV behind ``signal``, from its data key source, e.g. ``ca://PV`` or ``mock+ca://PV``."""
    datakey = re_client.device_registry.node(signal).datakey
    if datakey is None:
        raise KeyError(f"{signal!r} has no data key to find its PV from")
    return datakey["source"].split("://", 1)[1]


def screen_viewers(re_client: RunEngineClient) -> QtTabbedDetectorsWidget:
    """Live viewers of every XRT screen the client knows, reading its flattened ``Image`` waveform over CA.

    Parameters
    ----------
    re_client : RunEngineClient
        Whose device registry lists the screens, and which reads their image shapes.

    Returns
    -------
    QtTabbedDetectorsWidget
        One tab per screen.
    """
    viewers = QtTabbedDetectorsWidget(re_client)
    registry = re_client.device_registry
    for name in registry:
        if _SCREEN_CLASS not in registry[name].classes:
            continue
        # The IOC publishes row-major (height, width) frames
        shape = (
            int(re_client.get_value(f"{name}.driver.hist_shape_height").result(_READ_TIMEOUT)),
            int(re_client.get_value(f"{name}.driver.hist_shape_width").result(_READ_TIMEOUT)),
        )
        image_pv = _pv(re_client, f"{name}.driver.acquire").removesuffix("Acquire") + "Image"
        viewers.add_detector(name, image_pv, raw_waveform=True, use_ca=True, image_shape=shape)
    return viewers


def _about(parent: QWidget) -> QDialog:
    return QtAboutDialog(
        TITLE,
        "tst_sim_tools",
        versions=["bluesky", "ophyd-async", "xrt", "daq-ui-kit"],
        logo=bnl_logo(height=48),
        parent=parent,
    )


def tst_window(
    re_client: RunEngineClient,
    tiled_client: Any = None,
    *,
    end_ipython_on_close: bool = False,
) -> QtDataAcquisitionWindow:
    """Return the TST simulated beamline window for the plans and devices ``re_client`` describes.

    A :class:`~daq_ui_kit.launchers.WindowFactory`; the launchers show the window once it's returned.

    Parameters
    ----------
    re_client : RunEngineClient
        Runs the plans and reads the devices.
    tiled_client : tiled client, optional
        Backs the Scan Browser; without one, it isn't shown.
    end_ipython_on_close : bool, optional
        Whether closing the window ends the IPython session it runs in.

    Returns
    -------
    QtDataAcquisitionWindow
        The window, not yet shown.
    """
    window = QtDataAcquisitionWindow(
        re_client,
        tiled_client,
        title=TITLE,
        about=_about,
        logo=bnl_logo,
        screenshot_name="tst_sim_screenshot",
        show=False,
        end_ipython_on_close=end_ipython_on_close,
    )
    plans = {label: plan for label, plan in BMM_PLANS.items() if plan in re_client.plan_catalog}
    window.add_technique("BMM", plans, screen_viewers(re_client))
    window.tabs.setCurrentIndex(0)
    return window


def _theme(app: QApplication) -> None:
    apply_bnl_theme(app, saved_theme())


def launch_local_viewer() -> QtDataAcquisitionWindow:
    """Open the GUI from an IPython session whose profile already defined ``RE`` and the devices.

    Returns
    -------
    QtDataAcquisitionWindow
        The shown window.
    """
    return launch_in_process_daq_window(tst_window, app_name=APP_NAME, logger_name=APP_NAME, theme=_theme)


def main() -> None:
    """Start IPython with the Qt event loop on a profile, and open the GUI on its RunEngine.

    The profile's ``TILED`` environment variable picks the Tiled server, as for the ``start`` task.
    """
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--profile", default="collection", help="Profile in tst_sim_tools/profiles to start IPython on.")
    parser.add_argument(
        "--history-file",
        help="JSON file the plan history is kept in (default: $XDG_STATE_HOME/tst_sim_tools/plan_history.json).",
    )
    parser.add_argument(
        "--queue-file",
        help="JSON file the plan queue is kept in (default: $XDG_STATE_HOME/tst_sim_tools/plan_queue.json).",
    )
    parser.add_argument(
        "--keep-ipython", action="store_true", help="Keep the IPython session open when the window is closed."
    )
    args = parser.parse_args()

    # Mirror the environment tweaks of the `start` task
    for var in ("SESSION_MANAGER", "PYTHONPATH", "PYTHONUSERBASE"):
        os.environ.pop(var, None)
    try:
        start_ipython_with_gui(
            tst_window,
            app_name=APP_NAME,
            profile=PROFILES / f"{args.profile}.py",
            keep_ipython=args.keep_ipython,
            logger_name=APP_NAME,
            history_file=args.history_file,
            queue_file=args.queue_file,
            theme=_theme,
        )
    except FileNotFoundError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
