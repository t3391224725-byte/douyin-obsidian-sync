# Task 10 report

Implemented the Windows Task Scheduler installer and its static contract test.

- Task runtime name resolves exactly to `抖音收藏到Obsidian`.
- The action starts `powershell.exe` with `-NoProfile -ExecutionPolicy Bypass -File` and the resolved absolute `scripts/run.ps1` path. Its working directory is the resolved project root.
- The task is daily at 22:30, catches up missed runs, ignores concurrent instances, requires network availability, and has an 8-hour execution limit.
- The principal is the current interactive user at limited privilege; it has no stored password and does not use the system account.
- After a future explicit installation, the script reads the task back and rejects a mismatch in action target, working directory, trigger time, or catch-up setting.

Verification performed without changing Task Scheduler:

- `uv run --locked pytest tests/test_scheduler_script.py -v` — 3 passed.
- PowerShell AST parsing of `scripts/install-task.ps1` — passed.
- `uv run --locked pytest -v` — 140 passed, 1 skipped.
- `git diff --check` — passed.

No `Register-ScheduledTask`, task replacement, enable/disable, deletion, or task start command was executed during this task.
