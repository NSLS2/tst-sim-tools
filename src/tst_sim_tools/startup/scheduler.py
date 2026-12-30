"""TST XRT namespace for the scheduler's dedicated stock RE Manager."""

from bluesky.plans import count as _count
from bluesky_queueserver import parameter_annotation_decorator

from tst_sim_tools.plans.bmm import change_energy_stub as _change_energy
from tst_sim_tools.plans.bmm import scan_energy as _scan_energy
from tst_sim_tools.startup.collection import RE
from tst_sim_tools.startup.devices import dcm_c1, dcm_c2, diag1, diag2, nano_bpm, si111, si311, tpw, xas_det, xrd_det

_DETECTORS = {"annotation": "list[Detector]", "devices": {"Detector": ["diag1", "diag2", "nano_bpm", "xas_det", "xrd_det"]}}
_CRYSTAL = {"annotation": "Crystal", "devices": {"Crystal": ["si111", "si311"]}}
_ENERGY_RANGE = {"min": 6000, "max": 8000}


@parameter_annotation_decorator(
    {"parameters": {"detectors": _DETECTORS, "num": {"min": 1, "max": 100}, "delay": {"min": 0, "max": 10}}}
)
def tst_count(detectors, num: int = 1, delay: float = 0.0):
    """Take ``num`` readings of the detectors, ``delay`` seconds apart."""
    if not detectors:
        raise ValueError("At least one detector is required")
    yield from _count(detectors, num=num, delay=delay)


@parameter_annotation_decorator({"parameters": {"crystal": _CRYSTAL, "energy": _ENERGY_RANGE, "band": {"min": 0}}})
def bmm_change_energy(crystal, energy: float, band: float = 1.0):
    """Tune the BMM source and DCM to ``energy`` eV with the crystal."""
    if not band > 0:
        raise ValueError("Energy band must be positive")
    yield from _change_energy(tpw, dcm_c1, dcm_c2, crystal, energy, band=band)


@parameter_annotation_decorator(
    {"parameters": {"detectors": _DETECTORS, "crystal": _CRYSTAL, "energies": _ENERGY_RANGE, "band": {"min": 0}}}
)
def bmm_scan_energy(detectors, crystal, energies: list[float], band: float = 1.0):
    """Read the detectors at each of the energies, in eV, tuned with the crystal."""
    if not detectors or not 1 <= len(energies) <= 50:
        raise ValueError("Select at least one detector and 1 to 50 energies")
    if not band > 0:
        raise ValueError("Energy band must be positive")
    yield from _scan_energy(detectors, tpw, dcm_c1, dcm_c2, crystal, energies, band=band)
