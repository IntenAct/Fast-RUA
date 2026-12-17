# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""Adapt only the audited pyAgxArm connection. Leave SDK packet construction and filtering intact."""

import time
from collections import Counter


class StrictCanSend:
    """Propagate python-can send failures immediately, including queue full and interface down.

    The pinned CanCommImpl.send swallows ENOBUFS and ENETDOWN. Its last_error is also cleared
    by any successful receive. A failed frame in a multi-frame target must instead abort the
    command, with no automatic retries or connection teardown.
    """

    def __init__(self, arm):
        comm = arm.get_context().get_comm()
        self.bus = comm.send_bus
        if self.bus is None or self.bus is not comm.recv_bus:
            raise RuntimeError("Unexpected SDK transport")
        self.counts = Counter()
        self.last_tx = None
        self.fault = None
        self.guard = None
        comm.send = self

    def __call__(self, frame):
        if self.fault:
            raise RuntimeError(self.fault)
        try:
            if self.guard is not None:
                self.guard(frame)
            self.bus.send(frame, timeout=0.0)
        except Exception as error:
            self.fault = f"CAN send 0x{frame.arbitration_id:03x} failed ({error})"
            raise
        self.counts[frame.arbitration_id] += 1
        self.last_tx = time.monotonic()

    def status(self):
        counts = self.counts.copy()
        return {
            "tx_frames": counts.total(),
            "tx_by_id": {f"0x{k:03X}": count for k, count in counts.items()},
            "last_tx_monotonic_s": self.last_tx,
            "tx_fault": self.fault,
        }
