#!/usr/bin/env python3
import json
import os
import sqlite3
import sys
from pathlib import Path

if sys.argv[1:] == ["--version"]:
    print("Fake Nsight Systems")
elif sys.argv[1:] == ["profile", "--help"]:
    print("--trace --sample --cpuctxsw --cuda-graph-trace --capture-range --capture-range-end "
          "--trace-fork-before-exec --kill --output")
elif sys.argv[1] == "profile":
    j = sys.argv.index("--output")
    env = dict(os.environ, FAKE_TRACE=sys.argv[j+1] + ".nsys-rep")
    os.execvpe(sys.argv[j+2], sys.argv[j+2:], env)
elif sys.argv[1] == "export":
    j = sys.argv.index("--output")
    name = json.loads(Path(sys.argv[-1]).read_text())["kernel_name"]
    with sqlite3.connect(sys.argv[j+1]) as conn:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO StringIds VALUES(1, ?), (2,'gemm')", (name,))
        conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
                     "(deviceId INTEGER,start INTEGER,end INTEGER,demangledName INTEGER)")
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,?,?,?)",
                         [(100 * i, 100 * i + 80, 1) for i in range(12)] +
                         [(1200 + 100 * i, 1280 + 100 * i, 2) for i in range(4)])
else:
    sys.exit("unexpected nsys CLI")
