"""Integration tests: package surface, runner + ledger, vendor-free."""

import pathlib
import unittest

import garvis_native as gn
from garvis_native.runner import Agent, BodyResponse, NativeRunner, ToolRegistry
from garvis_native.tracing import Ledger


class TestIntegration(unittest.TestCase):
    def test_package_surface(self):
        names = (
            "Message",
            "DeterministicLocalProvider",
            "NativeRunner",
            "Ledger",
            "LoopbackSession",
            "VoicePipeline",
            "InMemoryToolServer",
            "McpToolDefinition",
        )
        for name in names:
            self.assertTrue(hasattr(gn, name), name)

    def test_provider_runner_ledger_together(self):
        # Scripted body through the native runner, ledger provenance on top.
        class Body:
            name = "local"

            def respond(self, req):
                return BodyResponse(output_text="done")

        agent = Agent(name="main", instructions="do", body=Body())
        runner = NativeRunner(agents={"main": agent}, tools=ToolRegistry())
        result = runner.run("main", "task")
        self.assertTrue(result.beats)
        led = Ledger()
        entry = led.append(
            origin="garvis", kind="run", payload={"turns": len(result.beats)}
        )
        copy = led.mark_copy(entry.entry_id, origin="echo")
        self.assertFalse(copy.independent_evidence)
        self.assertTrue(led.verify())

    def test_no_vendor_imports_anywhere(self):
        here = pathlib.Path(__file__).resolve()
        root = next(
            p / "garvis_native"
            for p in here.parents
            if (p / "garvis_native").is_dir()
        )
        for f in root.glob("*.py"):
            src = f.read_text().lower()
            self.assertNotIn("import openai", src, f.name)
            self.assertNotIn("from openai", src, f.name)
            self.assertNotIn("anthropic", src, f.name)


if __name__ == "__main__":
    unittest.main()
