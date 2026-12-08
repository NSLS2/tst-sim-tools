"""Namespace RE Manager loads for bluesky-controller: the collection namespace and the plans offered under plan contracts.

RE Manager runs it with ``--controller-fronted=ON --startup-module tst_sim_tools.startup.controller`` and
``controller_permissions.yaml``. Each contract maps the device ids clients may name to the devices of the same name.
"""

from bluesky.plans import count
from bluesky_queueserver import plan_contract

from tst_sim_tools.plans.bmm import change_energy_stub, scan_energy
from tst_sim_tools.startup.collection import *
from tst_sim_tools.startup.devices import dcm_c1, dcm_c2, tpw

_DETECTORS = {name: name for name in ("diag1", "diag2", "nano_bpm", "xas_det", "xrd_det")}
_CRYSTALS = {name: name for name in ("si111", "si311")}
_ENERGY_EV = {"type": "number", "minimum": 6000, "maximum": 8000}
_BAND_EV = {"type": "number", "exclusiveMinimum": 0, "default": 1.0}


@plan_contract(
    id="tst.count",
    version="1",
    request_model={
        "type": "object",
        "properties": {
            "detectors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "num": {"type": "integer", "minimum": 1, "maximum": 100, "default": 1},
            "delay": {"type": "number", "minimum": 0, "maximum": 10, "default": 0},
        },
        "required": ["detectors"],
        "additionalProperties": False,
    },
    devices={"detectors": _DETECTORS},
)
def tst_count(detectors, num=1, delay=0.0):
    """Take ``num`` readings of the detectors, ``delay`` seconds apart."""
    yield from count(detectors, num=num, delay=delay)


@plan_contract(
    id="bmm.change_energy",
    version="1",
    request_model={
        "type": "object",
        "properties": {"crystal": {"type": "string"}, "energy": _ENERGY_EV, "band": _BAND_EV},
        "required": ["crystal", "energy"],
        "additionalProperties": False,
    },
    devices={"crystal": _CRYSTALS},
)
def bmm_change_energy(crystal, energy, band=1.0):
    """Tune the BMM source and DCM to ``energy`` eV with the crystal."""
    yield from change_energy_stub(tpw, dcm_c1, dcm_c2, crystal, energy, band=band)


@plan_contract(
    id="bmm.scan_energy",
    version="1",
    request_model={
        "type": "object",
        "properties": {
            "detectors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "crystal": {"type": "string"},
            "energies": {"type": "array", "items": _ENERGY_EV, "minItems": 1, "maxItems": 50},
            "band": _BAND_EV,
        },
        "required": ["detectors", "crystal", "energies"],
        "additionalProperties": False,
    },
    devices={"detectors": _DETECTORS, "crystal": _CRYSTALS},
)
def bmm_scan_energy(detectors, crystal, energies, band=1.0):
    """Read the detectors at each of the energies, in eV, tuned with the crystal."""
    yield from scan_energy(detectors, tpw, dcm_c1, dcm_c2, crystal, energies, band=band)
