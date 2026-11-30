---
description: Review a requested prose draft for argument, evidence and reader experience without editing it.
subagent: false
---

Review target and requested scope: $ARGUMENTS

This invocation is an explicit review request. Resolve it to one existing prose
file and the requested scope. With no path, use the document clearly identified
in the current conversation; if the target is ambiguous, ask and stop. Do not
choose the newest file or expand a section review into a full-draft review.

Read `AGENTS.md` and `writing-tools/guides/writing-workflow.md` from this checkout. Follow the
requested-review procedure there: freeze the target and guidance, prepare the
separate input packets, dispatch the argument, evidence and reader-experience
assignments, retain their results and validate the criticisms.

Use the existing `general` agents for a full review. Honor an explicitly narrower
assignment. Do not use the code-focused `pr-review` or `pre-submit-review` skills.
Do not treat prose-lint alerts, reviewer agreement or silence as proof of quality.

Review only. Do not edit the draft, apply fixes, write tuicr comments, commit,
publish or trigger another review. Keep source packets and review records outside
this public repository. Report the few actionable findings, editorial choices
and missing checks, together with the reviewed revision and report location.
The author decides what to change.
