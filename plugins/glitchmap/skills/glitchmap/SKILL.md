---
name: glitchmap
description: Use when GLITCHMAP adds a "GLITCHMAP reminder" or "GLITCHMAP housekeeping" note to the conversation, or when the user asks about this project's learned failure modes, the .glitchmap store, or the glitchmap plugin.
---

# GLITCHMAP in Claude Code

GLITCHMAP learns this project's recurring failure modes from its own sessions and, once a mode is certified
(independent annotators agree on it, and it fires more often on turns that went wrong than on turns that went right),
it may remind you of it at the start of a turn or after a failed tool call.

## When you see a reminder

- Treat it as a checklist item for this turn: check whether the named failure applies to what you are about to do.
- If it does not apply, ignore it. Do not mention it to the user unless they ask.
- Some sessions are a holdout and get no reminders on purpose; that is how GLITCHMAP measures whether reminders help.

## When you see a housekeeping request

Launch the `glitchmap:glitchmap-diagnoser` subagent **in the background**, once per listed job file, with the file
path as its prompt, and continue the user's task immediately. Do not wait for it, do not read the job files yourself,
do not summarize them to the user. The diagnoser only reads its job file and writes one receipt; GLITCHMAP verifies
every receipt before it changes anything.

## Commands the user may want

- `glitchmap live status` — episodes, labels, jobs, certified modes
- `glitchmap live report` — reminded vs holdout sessions, per mode, with confidence intervals
- `glitchmap show .glitchmap/taxonomy.json` — the learned taxonomy with its certification numbers
- `.glitchmap/config.json` — `backend` (`subagent` | `provider` | `off`), `reminders`, `holdout`, `gate` (`off` | `strict`)

The store lives in `.glitchmap/` in the project (git-ignored, secrets redacted). Nothing is sent anywhere except to the
model that answers the jobs: this session's own model by default.
