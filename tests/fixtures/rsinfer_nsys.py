#!/usr/bin/env python3
"""Offline imitation of interactive Nsight lifecycle; writes a small SQLite fixture."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

action, *options = sys.argv[1:]
state = Path("nsys-fixture.json")
if action == "--version":
    print("fixture 1")
elif "--help" in options:
    print({
        # Some releases still mention the rejected options in launch help.
        "launch": "--session-new --trace --trace-fork-before-exec --cuda-graph-trace\n"
                  "--sample and --cpuctxsw are not supported by launch; set them on start",
        "start": "--session --output --stop-on-exit --sample --cpuctxsw",
        "stop": "--session",
        "shutdown": "--session --kill",
    }[action])
elif action == "launch":
    i = next(i for i, option in enumerate(options) if not option.startswith("--"))
    switches = {option.split("=", 1)[0] for option in options[:i]}
    for switch in ("--cpuctxsw", "--sample"):
        if switch in switches:
            raise SystemExit(f"ERROR: The {switch} switch is not supported by the launch command")
    p = subprocess.Popen(options[i:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    state.write_text(json.dumps({"command": options[i:], "launch_pid": p.pid}))
    # Model a launch CLI that stays in the foreground until the server stops.
    sys.exit(p.wait())
elif action == "start":
    if not {"--sample=none", "--cpuctxsw=none"}.issubset(options):
        raise SystemExit("fixture expects CPU sampling and context-switch tracing disabled on start")
    if "--stop-on-exit=false" in options:
        raise SystemExit("fixture does not support --stop-on-exit=false without a duration")
    config = json.loads(state.read_text())
    config["out"] = options[options.index("--output")+1]
    state.write_text(json.dumps(config))
elif action == "stop":
    config = json.loads(state.read_text())
    Path(config["out"] + ".nsys-rep").write_text("fixture-rsinfer-cuda-window")
elif action == "export":
    path = options[options.index("--output")+1]
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds(id INTEGER, value TEXT);
        INSERT INTO StringIds VALUES(1,'gdn_fixture'), (2,'cudaLaunchKernel');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId INTEGER, start INTEGER, end INTEGER, demangledName INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,10,20,1),(0,26,40,1);
    """)
    db.commit()
    db.close()
elif action != "shutdown":
    raise SystemExit("unexpected action " + action)
