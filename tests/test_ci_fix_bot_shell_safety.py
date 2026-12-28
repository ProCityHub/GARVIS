import re
from pathlib import Path

# Sensor definition (one home: this test): shell-safety means log-derived
# values reach Python only as single argv elements, never via a shell.
# Root cause of #241: execSync string interpolation of signature/fix-result.
# This test rejects cosmetic fixes: shell:true, execSync, spawn shell, or
# template interpolation into a command string all fail here.
WORKFLOW = Path('.github/workflows/ci-fix-bot.yml')


def test_ci_fix_bot_workflow_uses_argument_arrays_not_shell() -> None:
    workflow = WORKFLOW.read_text(encoding='utf-8')
    assert 'execSync' not in workflow
    assert workflow.count('execFileSync') >= 5
    assert "'--fix-result', JSON.stringify(fixedPattern)" in workflow
    assert "'--finding', signature" in workflow
    assert not re.search(r'shell\s*:\s*true', workflow)
    assert 'child_process' not in workflow or 'execFileSync' in workflow
    for bad in ('exec(', 'spawnSync(', 'spawn('):
        assert bad not in workflow, bad
