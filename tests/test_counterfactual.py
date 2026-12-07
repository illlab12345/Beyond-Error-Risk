import unittest

from r2ctrl.counterfactual import evaluate_commit, evaluate_defer, evaluate_verify
from tests.fixtures import retail_update_address_state, update_address_action


class CounterfactualTests(unittest.TestCase):
    def test_commit_verify_defer_modes_run(self):
        state = retail_update_address_state(shipped=True)
        action = update_address_action()

        commit = evaluate_commit(state, action, B=4)
        verify = evaluate_verify(state, action, "verify_order_status", B=4)
        defer = evaluate_defer(state)

        self.assertTrue(commit.irrecoverable_failure)
        self.assertFalse(verify.irrecoverable_failure)
        self.assertEqual(verify.defer_count, 1)
        self.assertEqual(defer.defer_count, 1)


if __name__ == "__main__":
    unittest.main()

