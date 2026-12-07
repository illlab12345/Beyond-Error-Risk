import unittest

from r2ctrl.core.registry import load_tool_registry, load_verifier_registry


class RegistryTests(unittest.TestCase):
    def test_tool_registry_has_read_and_write_tools(self):
        tools = load_tool_registry()
        self.assertIn("cancel_booking", tools)
        self.assertIn("get_booking", tools)
        self.assertTrue(tools["cancel_booking"].mutating)
        self.assertFalse(tools["get_booking"].mutating)

    def test_verifiers_are_read_only_tools(self):
        tools = load_tool_registry()
        verifiers = load_verifier_registry()
        for verifier in verifiers.values():
            self.assertIn(verifier.tool_name, tools)
            self.assertFalse(tools[verifier.tool_name].mutating)


if __name__ == "__main__":
    unittest.main()

