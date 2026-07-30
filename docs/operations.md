# Douyin Favorites to Obsidian: Operations Guide

This guide operates the local sync project at
`D:\广西民族大学考研\.douyin-obsidian-system`.  Run all project commands in
Windows PowerShell from that directory.  The Obsidian vault is
`D:\广西民族大学考研`; private runtime data is kept outside it at
`C:\Users\33912\AppData\Local\DouyinObsidianSync`.

The sync uses only local models and local Ollama; it uses **no cloud AI API**.
Do not copy browser profile data, cookies, or authorization headers out of the
runtime directory.

## First-time setup

```powershell
Set-Location 'D:\广西民族大学考研\.douyin-obsidian-system'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Setup creates or checks the Python environment, local Whisper and RapidOCR
models, the local `qwen3:4b-instruct` Ollama model, FFmpeg, Chrome, and the
offline test suite.

## QR re-login

If the session expires or Douyin asks you to verify your identity, run:

```powershell
Set-Location 'D:\广西民族大学考研\.douyin-obsidian-system'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\login.ps1
```

Scan the QR code in the dedicated Chrome window, make sure the Favorites page
is visible, then press Enter in the terminal.  CAPTCHA or risk-control prompts
require manual QR re-login only.  **Never bypass** a CAPTCHA, login challenge,
or other Douyin access control.

## Local validation

This checks local prerequisites without opening Douyin or changing the browser
profile:

```powershell
Set-Location 'D:\广西民族大学考研\.douyin-obsidian-system'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\validate.ps1
```

## Initial discovery and quality gate

After a successful QR login, record the newest 100 eligible favorites without
processing them:

```powershell
Set-Location 'D:\广西民族大学考研\.douyin-obsidian-system'
uv run --locked python -m douyin_obsidian discover --limit 100
```

Then run the three-item quality gate:

```powershell
uv run --locked python -m douyin_obsidian run --limit 3
```

Review every completed study note before enabling the scheduler. Check the six
sections `核心问题`, `论证思路`, `关键观点`, `结论`, `可执行建议`, and `观点依据`.
For each natural-language statement, perform a 语义核对 against every numbered
支持性原文片段. Reject added numbers, conditions, tools, causal claims,
recommendations, conclusions, or outside facts. Confirm that unsupported optional
sections use the approved absence message and that uncertain recognition remains
marked. Unreferenced transcript and OCR content is intentionally omitted. If fewer
than three normal videos complete because items are skipped, repeat the same
three-item command until three notes are complete or no eligible pending item
remains.

## Normal manual run

The normal batch limit is 20:

```powershell
Set-Location 'D:\广西民族大学考研\.douyin-obsidian-system'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1
# Equivalent explicit command:
uv run --locked python -m douyin_obsidian run --limit 20
```

Only one run may process work at a time.  Starting a second run while one is
active returns without processing another batch.

To regenerate only selected completed notes, use the exact locked regeneration
command with up to 20 numeric Douyin video IDs. It acquires the same `run.lock` as
the nightly job, atomically claims only those IDs, performs no discovery, and
atomically replaces each existing safe note path after successful processing. Any
failed regeneration keeps the verified old note bytes, path, hash, and
completed-index entry in place and can be retried with the same command. This also
recovers older `pending` rows that still contain published metadata, but only after
the existing note path and file hash are verified. If Windows or the process stops
after the selected rows are claimed, the same command reclaims exactly those
selected IDs on the next run; it does not discover or consume backlog rows:

```powershell
uv run --locked python -m douyin_obsidian regenerate 1234567890123456789 9876543210987654321
```

## Where data is stored

- Logs: `C:\Users\33912\AppData\Local\DouyinObsidianSync\logs`
- SQLite queue: `C:\Users\33912\AppData\Local\DouyinObsidianSync\data\state.db`
- Dedicated Chrome profile: `C:\Users\33912\AppData\Local\DouyinObsidianSync\data\chrome-profile`
- Notes: `D:\广西民族大学考研\抖音收藏\视频笔记\YYYY-MM`
- Index: `D:\广西民族大学考研\抖音收藏\索引.md`

Temporary downloaded video, extracted audio, and sampled frames are deleted
after successful processing or a confirmed skip.  Generated notes and the
index are retained after a video is removed from Favorites.

## Queue status and retries

- `pending`: eligible to be processed on a later run.
- `completed`: a note was published; it is not processed again.
- `skipped`: not a usable normal video (for example image/live/deleted/no
  usable audio); no note is created.
- `failed`: terminal failure after three automatic attempts; no failure-note is
  created in Obsidian.

An interrupted `processing` item is returned to `pending` on the next run.
Other processing failures return to `pending` until the third attempt, then
become `failed`.  To investigate, read the local logs and correct the local
prerequisite or use manual QR re-login; do not bypass platform controls.

## Scheduled task

Activate the scheduler only after live acceptance: the three-video review must
have passed.  The task name is `抖音收藏到Obsidian`; it runs daily at 22:30 and
catches up after a missed run when the user is signed in.

Install and read it back only after acceptance:

```powershell
Set-Location 'D:\广西民族大学考研\.douyin-obsidian-system'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-task.ps1
Get-ScheduledTask -TaskName '抖音收藏到Obsidian' | Select-Object TaskName, State
(Get-ScheduledTask -TaskName '抖音收藏到Obsidian').Settings |
    Select-Object StartWhenAvailable, MultipleInstances, RunOnlyIfNetworkAvailable, ExecutionTimeLimit
```

Manually start one smoke test after inspection:

```powershell
Start-ScheduledTask -TaskName '抖音收藏到Obsidian'
Get-ScheduledTaskInfo -TaskName '抖音收藏到Obsidian'
```

Disable or enable it without deleting its configuration:

```powershell
Disable-ScheduledTask -TaskName '抖音收藏到Obsidian'
Enable-ScheduledTask -TaskName '抖音收藏到Obsidian'
```

Remove it when the automation is no longer wanted:

```powershell
Unregister-ScheduledTask -TaskName '抖音收藏到Obsidian' -Confirm:$false
```
