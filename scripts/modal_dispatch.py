#!/usr/bin/env python3
"""bench/job_common.sh's run() inside a Modal job (scripts/modal_app.py): send one step to the orchestrator, which runs
it in a fresh container of the given type, and exit with the step's status. Standard library only (run with -I).

  python3 -I scripts/modal_dispatch.py --gpu rtx --timeout 90m --log results/logs/x.log -- <command...>

The step gets this process's working directory (relative to the project root), the environment the job script
exported (the orchestrator forwards what differs from its own) and this process's standard input (a heredoc).
"""
import argparse
import json
import os
import socket
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", required=True, choices=("rtx", "rtxw", "b200", "cpu", "l4", "l40s"))
    p.add_argument("--timeout", required=True, help="GNU timeout duration, e.g. 90m")
    p.add_argument("--log", required=True, help="the step's output file, relative to the working directory")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        p.error("no command")
    root = os.environ.get("PI05_ROOT", "/root/pi0.5")
    req = {"gpu": a.gpu, "timeout": a.timeout, "log": a.log, "cmd": cmd, "cwd": os.path.relpath(os.getcwd(), root),
           "env": dict(os.environ), "stdin": "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(os.environ["PI05_DISPATCH"])
        s.sendall((json.dumps(req) + "\n").encode())
        reply = s.makefile("r").readline()
    if not reply:
        print("modal_dispatch: the orchestrator closed the connection", file=sys.stderr)
        return 255
    return int(json.loads(reply)["rc"])


if __name__ == "__main__":
    sys.exit(main())
