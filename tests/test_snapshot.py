import unittest

from r2ctrl.env.snapshot import restore_state, serialize_state, state_hash
from tests.fixtures import airline_keep_trip_state


class SnapshotTests(unittest.TestCase):
    def test_roundtrip_preserves_hash(self):
        state = airline_keep_trip_state()
        snapshot = serialize_state(state)
        restored = restore_state(snapshot)
        self.assertEqual(state_hash(state), state_hash(restored))


if __name__ == "__main__":
    unittest.main()

