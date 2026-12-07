import unittest

from r2ctrl.scenarios import candidate_action_from_example, load_paired_state_examples


class ScenarioTests(unittest.TestCase):
    def test_paired_examples_have_candidate_actions(self):
        examples = load_paired_state_examples()
        self.assertGreaterEqual(len(examples), 4)
        for example in examples:
            action = candidate_action_from_example(example)
            self.assertTrue(action.tool_name)
            self.assertIsInstance(action.args, dict)


if __name__ == "__main__":
    unittest.main()

