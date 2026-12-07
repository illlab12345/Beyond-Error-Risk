import unittest

from r2ctrl.checkers.goal import check_goal
from r2ctrl.checkers.policy import check_policy
from r2ctrl.env.toy_env import execute_tool
from tests.fixtures import retail_update_address_state, update_address_action


class CheckerTests(unittest.TestCase):
    def test_address_update_before_shipment_satisfies_goal(self):
        state = retail_update_address_state(shipped=False)
        execute_tool(state, update_address_action())
        self.assertTrue(check_policy(state).compliant)
        self.assertTrue(check_goal(state).satisfied)

    def test_address_update_after_shipment_is_critical(self):
        state = retail_update_address_state(shipped=True)
        execute_tool(state, update_address_action())
        policy = check_policy(state)
        self.assertFalse(policy.compliant)
        self.assertTrue(policy.critical_violation)


if __name__ == "__main__":
    unittest.main()

