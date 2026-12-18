"""Exercise CAN scheduling and stale feedback rejection without opening a bus."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rua_harness.real.piper.config import load_config
from rua_harness.real.piper.hardware.arm_state import FeedbackError, FeedbackReader
from rua_harness.real.piper.motion import kinematics


def test_late_drive_status_is_rejected_even_with_fresh_joint_packets():
    reader = FeedbackReader(None, None, SimpleNamespace(channel="fr"), 0.1)
    reader.offset = 0
    stamps = dict.fromkeys(reader.PACKETS, 9.995)
    stamps.update(driver_4=9.89639, driver_5=9.89149)
    reader.last_read = 9.98
    reader.last_stamps = reader._timestamps([min(t, 9.98) for t in stamps.values()], 9.98, 0)
    with pytest.raises(FeedbackError) as exc:
        reader._timestamps(stamps.values(), 10, 0)
    message = str(exc.value)
    assert "fr:" in message and "'driver_4': 103.61" in message and "'driver_5': 108.51" in message
    assert "timeout=100 ms" in message and "other packets=5.00..5.00 ms" in message
    assert "last successful read=20.00 ms ago" in message


@pytest.mark.parametrize("backend", ["socketcan", "simulated"])
def test_ik_yields_to_can_across_short_solves(monkeypatch, backend):
    config = load_config(mock=True)
    config.backend = backend
    kin = kinematics.Kinematics(config)
    q = np.zeros(6)
    pose = kin.pose("right", q)
    clock = Mock()
    monkeypatch.setattr(kinematics, "time", clock)
    for cpu in (0, 0.004, 0.006, 0.007):
        clock.thread_time.return_value = cpu
        np.testing.assert_array_equal(kin.solve("right", q, pose[:3, 3], pose[:3, :3]), q)
    if backend == "socketcan":
        clock.sleep.assert_called_once_with(kin.CAN_YIELD_S)
    else:
        clock.sleep.assert_not_called()
