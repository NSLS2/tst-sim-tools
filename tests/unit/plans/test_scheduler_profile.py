import runpy
import sys
from importlib.resources import files
from types import ModuleType

from bluesky_queueserver.manager.profile_ops import (
    existing_plans_and_devices_from_nspace,
    load_allowed_plans_and_devices,
    prepare_plan,
    validate_plan,
)
from ophyd.sim import SynSignal


def test_native_profile_resolves_only_permitted_device_types(monkeypatch, run_engine, documents):
    # Substitute local signals for the IOC and omit Tiled; load the actual worker namespace and permissions.
    devices = ModuleType("tst_sim_tools.startup.devices")
    for name in "dcm_c1 dcm_c2 tpw diag1 diag2 nano_bpm si111 si311 xas_det xrd_det".split():
        setattr(devices, name, SynSignal(func=lambda: 42, name=name))
    collection = ModuleType("tst_sim_tools.startup.collection")
    vars(collection)["RE"] = run_engine
    monkeypatch.setitem(sys.modules, collection.__name__, collection)
    monkeypatch.setitem(sys.modules, devices.__name__, devices)
    root = files("tst_sim_tools.startup")
    namespace = runpy.run_path(str(root / "scheduler.py"))
    plans, inventory, plan_objects, device_objects = existing_plans_and_devices_from_nspace(nspace=namespace, max_depth=1)
    allowed, permitted = load_allowed_plans_and_devices(
        existing_plans=plans,
        existing_devices=inventory,
        path_user_group_permissions=str(root / "scheduler_permissions.yaml"),
    )
    call = {"name": "tst_count", "args": [["diag1"]], "kwargs": {"num": 1}, "user_group": "primary"}
    prepared = prepare_plan(
        call,
        plans_in_nspace=plan_objects,
        devices_in_nspace=device_objects,
        allowed_plans=allowed,
        allowed_devices=permitted,
    )
    collected, collect = documents
    run_engine.subscribe(collect)
    run_engine(prepared["callable"](*prepared["args"], **prepared["kwargs"]))
    assert collected["event"][0]["data"]["diag1"] == 42
    assert "tpw" in permitted["root"] and "tpw" not in permitted["primary"]
    for denied in ({"args": [["si111"]]}, {"args": [["tpw"]]}, {"kwargs": {"num": 101}}):
        valid, _ = validate_plan(call | denied, allowed_plans=allowed["primary"], allowed_devices=permitted["primary"])
        assert not valid, denied

    scan = prepare_plan(
        {"name": "bmm_scan_energy", "args": [["diag2"], "si311", [7112]], "user_group": "primary"},
        plans_in_nspace=plan_objects,
        devices_in_nspace=device_objects,
        allowed_plans=allowed,
        allowed_devices=permitted,
    )
    assert scan["args"][:2] == [[device_objects["diag2"]], device_objects["si311"]]
