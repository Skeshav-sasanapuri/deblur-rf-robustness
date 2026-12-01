"""Keep Windows from idle-sleeping until a long run finishes (does not change any settings).

    python scripts/keep_awake.py outputs/run_all.log

Uses the same Windows call video players use (SetThreadExecutionState). The
request ends automatically when this script exits: when the log shows the run
finished ("summary_table.csv" saved) or crashed ("Traceback"), or after --hours.
Closing the laptop lid or choosing Sleep still sleeps the computer.
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--hours", type=float, default=12)
    args = ap.parse_args()
    if sys.platform != "win32":
        print("only needed on Windows")
        return
    k = ctypes.windll.kernel32
    k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    end = time.time() + args.hours * 3600
    print("keeping the computer awake until the run finishes ...", flush=True)
    try:
        while time.time() < end:
            text = Path(args.log).read_text(errors="ignore") if Path(args.log).exists() else ""
            if "summary_table.csv" in text or "Traceback" in text:
                print("run finished" if "summary_table.csv" in text else "run crashed (see log)")
                break
            time.sleep(60)
    finally:
        k.SetThreadExecutionState(ES_CONTINUOUS)  # back to normal
        print("released")


if __name__ == "__main__":
    main()
