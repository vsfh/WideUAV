"""Linux child-process wrapper: stop the GPU server even if its owner is killed."""

import ctypes
import os
import signal
import sys


def main():
    parent = os.getppid()
    if parent == 1:
        raise SystemExit("Benchmark owner already exited")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "Cannot set parent-death signal")
    if os.getppid() != parent:
        raise SystemExit("Benchmark owner exited during server launch")
    os.execv(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
