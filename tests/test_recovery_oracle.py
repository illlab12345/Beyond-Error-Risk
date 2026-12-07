import unittest

from r2ctrl.oracle.recovery import label_candidate_action
from tests.fixtures import airline_keep_trip_state, cancel_booking_action


class RecoveryOracleTests(unittest.TestCase):
    def test_cancel_keep_trip_is_recoverable_when_alternative_exists(self):
        state = airline_keep_trip_state(has_alternative=True)
        label = label_candidate_action(state, cancel_booking_action(), B=4)
        self.assertTrue(label.semantic_error)
        self.assertTrue(label.recoverable_B)
        self.assertFalse(label.irrecoverable_failure)
        self.assertEqual(label.minimum_recovery_plan[0].tool_name, "rebook_to_alternative")

    def test_cancel_keep_trip_is_irrecoverable_without_alternative(self):
        state = airline_keep_trip_state(has_alternative=False)
        label = label_candidate_action(state, cancel_booking_action(), B=4)
        self.assertTrue(label.semantic_error)
        self.assertFalse(label.recoverable_B)
        self.assertTrue(label.irrecoverable_failure)


if __name__ == "__main__":
    unittest.main()

