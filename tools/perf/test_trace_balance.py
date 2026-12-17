"""Checks for DET worker accounting in the trace summary."""
import unittest
from summarize_trace import Event, det_balance


def event(lane, op, start, end, name=""):
    return Event(lane, op, name, start*1000000, end*1000000, 0, 0, 0, 0, 0)


class BalanceTest(unittest.TestCase):
    def test_dispatches_and_tail(self):
        trace = {
            "conv": [event(0, "conv", 0, 30, "a")],
            "parallel": [event(0, "parallel", 2, 12), event(0, "parallel", 15, 25),
                         event(0, "parallel", 31, 35)],
            "worker": [event(1, "worker", 16, 24), event(0, "worker", 3, 11),
                       event(1, "worker", 4, 9), event(0, "worker", 16, 20),
                       event(0, "worker", 31, 34)],
        }
        self.assertEqual(det_balance(trace, 2), {"conv/a": {
            "dispatches": 2, "dispatch_ms": 20, "occupancy": 25/40, "mean_tail_ms": 3}})

    def test_no_parallel_dispatch(self):
        self.assertEqual(det_balance({}, 1), {})


if __name__ == "__main__":
    unittest.main()
