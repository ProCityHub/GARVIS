"""Integration tests: package surface, runner + ledger, vendor-free."""

import pathlib
import unittest

import garvis_native as gn
from garvis_native.runner import Agent, BodyResponse, NativeRunner, ToolRegistry
from garvis_native.tracing import Ledger


def _find_package_dir() -> pathlib.Path:
    """Locate the garvis_native package in either repo layout.

    Local slice:  <root>/garvis_native/        with tests/ beside it.
    CI (PR #202): <root>/src/garvis_native/    with tests/native_kernel/.
    The repo root is the first parent holding src/garvis, src/garvis_native,
    or a bare garvis_native package.
    """
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        # Repo root markers: src/garvis (CI) or a bare garvis_native
        # package (local slice). Either way the package sits at
        # src/garvis_native or garvis_native under that root.
        if not (
            (parent / "src" / "garvis").is_dir()
            or (parent / "garvis_native").is_dir()
            or (parent / "src" / "garvis_native").is_dir()
        ):
            continue
        for candidate in (
            parent / "src" / "garvis_native",
            parent / "garvis_native",
        ):
            if (candidate / "runner.py").is_file():
                return candidate
    raise AssertionError(
        f"garvis_native package not found above {here}; "
        f"searched parents: {[str(p) for p in here.parents]}"
    )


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
        root = _find_package_dir()
        files = sorted(root.glob("*.py"))
        self.assertTrue(files, f"no package files found in {root}")
        for f in files:
            src = f.read_text().lower()
            self.assertNotIn("import openai", src, f.name)
            self.assertNotIn("from openai", src, f.name)
            self.assertNotIn("anthropic", src, f.name)


if __name__ == "__main__":
    unittest.main()
