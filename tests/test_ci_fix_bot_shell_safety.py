from pathlib import Path


def test_ci_fix_bot_workflow_uses_argument_arrays_not_shell() -> None:
    workflow = Path('.github/workflows/ci-fix-bot.yml').read_text(encoding='utf-8')
    assert 'execSync' not in workflow
    assert workflow.count('execFileSync') >= 5
    assert "'--fix-result', JSON.stringify(fixedPattern)" in workflow
    assert "'--finding', signature" in workflow
