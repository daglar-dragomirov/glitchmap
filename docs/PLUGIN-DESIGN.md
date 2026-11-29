# GLITCHMAP as a Claude Code plugin — design and implementation

Status (1.0.0): the Claude Code plugin is implemented in `plugins/glitchmap/` (marketplace file in
`.claude-plugin/marketplace.json`); the live logic is `glitchmap.live` and the hook entry point
`glitchmap.hosts.claude_code` (`glitchmap hook <Event>`). Tested by unit tests and through its own shell launcher; under
a real Claude Code in an isolated config directory the plugin loads and its hooks record episodes (a full session with
model answers needs a logged-in isolated config). A Codex variant is not built. Nothing is published.

Differences from the design below: `PostToolUse` is registered for Bash/Edit/Write/MultiEdit/NotebookEdit (not for
read-only tools); the first induction waits for 6 labeled failed episodes (configurable); a test failure at the end of
a turn uses the failing output as the contrast reference until a later turn passes the same command.

AdaMAST's plugin is reviewed in [ANALYSIS.md §1.5](ANALYSIS.md) (points P1–P6). This design keeps what works there
(zero-config start, per-conversation lineage, exact-quote verification, background learning) and changes what makes
the live mode weaker than the offline one.

## 1. Two modes, one method

| | Offline (`glitchmap` package + CLI) | Live (plugin) |
|---|---|---|
| Input | trace files / an optimizer's runs | the agent's own session, cut into episodes |
| Contrast | correct run or gold on the same input | a failed attempt vs the later successful attempt on the same sub-goal (see §3) |
| Certification | blind annotators, per-mode κ CI + lift CI | **the same code path**, on a frozen snapshot of episodes |
| Use | `plan()` → one targeted mutation | `plan()` → at most one targeted reminder at the right boundary |
| Causal check | difference in differences per mutation | randomized reminder on/off per session (§5) |

The plugin is a thin host layer (`glitchmap.hosts.claude_code`, `glitchmap.hosts.codex`) over the unchanged core
(`Taxonomy`, `Certifier`, `Judge`, `Planner`, `causal_check`). Offline and live taxonomies are the same JSON format
and can seed each other (`Taxonomy.transfer`).

## 2. What ships

```
glitchmap-plugin/
  .claude-plugin/plugin.json      .codex-plugin/plugin.json
  hooks/claude.json               hooks/codex.json
  skills/glitchmap/SKILL.md       how to read a reminder; never print taxonomy internals
  agents/glitchmap-diagnoser.md   background, tools: Read only, frozen prompt + schema, returns one receipt
  bin/glitchmap-hook(.cmd|.ps1)   launcher: runs the locally installed package; never downloads code
```

Install path: the user installs the package themselves (`uv tool install <local path or pinned wheel>`); the launcher
only checks the version and exits quietly with a notice if it is missing. **No network bootstrap inside a hook** (P4).

## 3. Hooks: fewer, cheaper, non-blocking

| Hook | Work | LLM call? |
|---|---|---|
| SessionStart | load the project's active taxonomy (or seed); open an episode log | no |
| PostToolUseFailure | deterministic signals (error, timeout, empty, loop) → evidence; marks a *failed attempt* | no |
| PostToolUse | **not registered** by default (AdaMAST polls on every tool call, P3); opt-in for test/build commands only, to detect fail → pass transitions | no |
| UserPromptSubmit | detect outcome cues in the user's message (correction, "that's wrong", revert request) → label the previous episode; inject at most one reminder if the planner chose one | no |
| Stop | close the episode (outcome label, diff of attempts); queue diagnosis in the background; **does not block** by default | no (queued) |
| SubagentStop | reconcile the diagnoser's receipt: verify quotes, update counts, run certification when due | no |
| SessionEnd | persist; nothing slow (AdaMAST: 3 s timeout, same here) | no |

A blocking final gate (AdaMAST's Stop hook) is available as `gate: "strict"` for users who want it; default off,
because a gate that holds the agent until it writes a private self-check costs tokens on every turn and its value is
not measured.

**Outcome labels without a metric** (answers P5), all from the session, weakest last:
1. a test / build / lint command failed and a later run of the same command passed → the episode between them failed,
   the passing state is its contrast;
2. the user explicitly corrected or rejected the result in the next message;
3. the agent itself retried a tool call with different arguments after a failure;
4. no signal → unlabeled (never counted as a success).
Episodes labeled (1)–(3) give **contrast pairs** — failed attempt vs successful attempt on the same sub-goal — so the
offline induction code runs unchanged.

## 4. Diagnosis and learning: never by the agent that failed

- The working agent never classifies its own trajectory (P2). A background `glitchmap-diagnoser` subagent reads one
  frozen episode file and returns findings with quotes; quotes are verified by the coordinator (`verify_evidence`).
- **Certification is the offline one** (P1): two diagnoser runs with different reading styles annotate the same frozen
  snapshot blind; per-mode κ lower bound ≥ 0.40 and lift lower bound > 0 on labeled episodes, or the mode stays
  provisional and is never used for reminders.
- Learning triggers: first induction at 8 labeled failed episodes (AdaMAST: 5 traces, unlabeled), re-certification
  when candidates exist or the uncovered rate rises, retirement after a silent window — `engine.observe` as is.
- Backends: host subagents (no key, user's host quota, like AdaMAST) or an explicit OpenRouter model; the
  per-session cost is shown in the status line.

## 5. Reminders with a causal check

- The planner picks at most **one** certified mode per boundary (before the final answer, after a failed tool), by
  expected gain for the role at hand; the reminder is one line: name, check question, repair hint.
- Each session is randomized (default 80 % reminders on, 20 % holdout). Per mode, compare its firing rate and the
  failed-episode rate between reminded and holdout sessions; the same `causal_check` / Beta posterior then decides
  whether the reminder stays. A reminder that does not move its mode is dropped automatically (P6).

## 6. Privacy and safety

- Episodes stay in the project's local store (`.glitchmap/`), redacted of secrets by pattern before any model sees
  them; nothing is sent anywhere except to the model the user configured.
- Hooks never modify the user's files, never run network installs, and fail soft (a hook error is logged, never
  surfaced as a blocked turn).
- One registration path per host (plugin *or* package CLI), checked by `glitchmap doctor`, to avoid double events.

## 7. What would show the plugin is worth building

| Check | Measure |
|---|---|
| Live certification works | share of modes certified; κ CI; lift CI on labeled episodes |
| Reminders help | failed-episode rate, reminded vs holdout sessions, per mode, with CI |
| Overhead is small | added tokens and wall time per turn vs plugin off |
| Better than AdaMAST live | same tasks, AdaMAST plugin vs GLITCHMAP plugin vs none (needs the author's go-ahead and budget) |

## 8. Order of work

1. RIDER-4D integration and its experiments (main track).
2. Offline CLI parity with `adamast generate/judge` — done (`glitchmap fit`, `glitchmap diagnose`).
3. Episode extractor + outcome labels from Claude Code transcripts, run **offline** on existing transcripts first.
4. Hooks and subagent; local install only.
