# tst-sim-tools

[![CI](https://github.com/NSLS2/tst-sim-tools/actions/workflows/ci.yml/badge.svg)](https://github.com/NSLS2/tst-sim-tools/actions/workflows/ci.yml)

Tools for the TST beamline's simulated "endstation"

## Native Queue Server profile for bluesky-scheduler

Run the XRT simulation IOC from this checkout, on an isolated simulation network (not a beamline CA network):

```sh
pixi run --locked -e ioc python iocs/xrt_xml_ioc.py --xml iocs/bmm.xml --prefix 'XF:31ID1-XRT{BMM:01}'
```

For a wheel installation, install `tst-sim-tools[startup,ioc]` and run `tst-sim-ioc` inside the same isolated simulation network as the worker. It defaults to the included BMM XML and the profile's PV prefix.

In another shell, start the dedicated manager. `STATE` must name an existing private directory writable by the manager and accessible to the scheduler service identity, not ordinary users. `REDIS_ADDR` must be the host:port of a dedicated Redis listener reachable **only** by the manager (for example inside a private network namespace); loopback on a shared host is not access control. Both shells must use the same simulated CA network. `TILED=0` uses temporary local storage.

```sh
TILED=0 MPLBACKEND=Agg BLUESKY_JSON_LOG_DIR="${STATE:?}" pixi run --locked -e qs start-re-manager \
  --startup-module tst_sim_tools.startup.scheduler --use-ipython-kernel OFF \
  --zmq-control-addr "ipc://$STATE/control.sock" --zmq-info-addr "ipc://$STATE/info.sock" \
  --redis-addr "${REDIS_ADDR:?}" --redis-name-prefix tst_scheduler \
  --user-group-permissions "$PWD/src/tst_sim_tools/startup/scheduler_permissions.yaml" \
  --existing-plans-devices "$STATE" --update-existing-plans-devices ENVIRONMENT_OPEN \
  --device-max-depth 1
```

Open the worker environment before requesting the catalog. The scheduler group `primary` may submit `tst_count`, `bmm_change_energy`, and `bmm_scan_energy`. For one reading, submit `{"name":"tst_count","args":[["diag1"]],"kwargs":{"num":1}}` for scheduler approval. Device arguments are worker names returned by `devices_allowed`, not aliases. For the interactive profile and its separate manager, continue to use the existing local development tasks.
