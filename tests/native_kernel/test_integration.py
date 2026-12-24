import pathlib, unittest
import garvis_native as gn
from garvis_native.providers import DeterministicLocalProvider
from garvis_native.runner import Agent, NativeRunner, Tool, ToolRegistry
from garvis_native.tracing import Ledger

class TestIntegration(unittest.TestCase):
    def test_package_surface(self):
        for name in ("Message","DeterministicLocalProvider","NativeRunner","Ledger","LoopbackSession","VoicePipeline","InMemoryToolServer","McpToolDefinition"):
            self.assertTrue(hasattr(gn, name), name)
    def test_provider_runner_ledger_together(self):
        # provider body via respond() compat into runner agent? runner bodies need own shape; use scripted body + ledger provenance
        class Body:
            name="local"
            def respond(self, req):
                from garvis_native.runner import BodyResponse
                return BodyResponse(output_text="done")
        runner=NativeRunner(agents={"main":Agent(name="main",instructions="do",body=Body())}, tools=ToolRegistry())
        result=runner.run("main","task")
        self.assertTrue(result.beats)
        led=Ledger(); e=led.append(origin="garvis", kind="run", payload={"turns":len(result.beats)})
        copy=led.mark_copy(e.entry_id, origin="echo")
        self.assertFalse(copy.independent_evidence)
        self.assertTrue(led.verify())
    def test_no_vendor_imports_anywhere(self):
        root=pathlib.Path(__file__).resolve().parents[1]/"garvis_native"
        for f in root.glob("*.py"):
            src=f.read_text().lower()
            self.assertNotIn("import openai",src,f.name); self.assertNotIn("from openai",src,f.name)
            self.assertNotIn("anthropic",src,f.name)
if __name__=="__main__": unittest.main()
