# Writing and review workflow

Use this procedure for blog drafts and substantive revisions. The
[voice guide](../AGENTS.md#blog-post-style-guide) governs the prose. This document
governs how to prepare, inspect and revise it; it does not register agents or
replace author approval.

## Invoke in OpenCode

Use `/review-writing <draft-path>` to request review in this checkout. Add a
section or other scope instruction when only part of the draft needs attention.
With no path, the command uses a clearly identified current document or asks.
The command starts a read-only review, not a drafting or automatic-fix cycle.

## Set up the work

Record the intended reader, central question, author position and scope in a
short brief. Separate agreed requirements from possibilities. A word budget
limits this draft; it is not a universal rule about good essays.

Prepare the relevant sources and author-supplied experience. Record what was
actually read and what remains unverified. Separate firsthand accounts, opinion,
hypothetical examples and externally checkable facts. Do not infer an anecdote
from a request for a personal voice.

Keep private research, client material and raw conversations outside this public
repository. A public-facing synthesis requested by the author is not permission
to copy its private source files into the blog.

## Draft a progression

Sketch how the reader's understanding changes. An incident can raise a question,
an example can make a distinction necessary and an objection can change the
proposal. Use the sequence the argument needs, not a mandatory anecdote or a
claim-caveat-verdict template.

Draft connected passages before polishing individual sentences. Reopen the
outline when a transition hides a missing inference. A smooth connection is not
evidence for that inference.

When an idea recurs, identify what the return adds: orientation, development, a
new application or payoff. Remove accidental restatement without renaming a
stable concept merely for variety. Preserve signposting, humor and personal
investment when they help the reader.

These practices adapt explanatory techniques from
[Scott Alexander](https://slatestarcodex.com/2016/02/20/writing-advice/) and
[Dean W. Ball](https://www.hyperdimensional.co/p/out-of-thin-air), not their
identities or political positions. The
[research record](../post-elements/analysis-2026-11-13-writing-tools-and-review.md#source-readings)
contains the eleven-text sample and its limits. The techniques are editorial
hypotheses, not proven causes of reader comprehension.

## Review when requested

Start agent review only when Michael explicitly asks for it. Drafting an outline,
producing a new version or addressing author comments does not authorize a panel.
During drafting, use targeted source or mechanical checks as needed; do not run
extensive review or a full prose-lint cycle after every edit.

For a requested full review, use the three assignments below in fresh read-only
`general` subagent sessions, not three turns in the drafting conversation.
These are assignments for existing agents, not newly registered agent types.
For `general` agents, read-only behavior is an assignment constraint, not a
claim that the runtime has removed their write tools.
Do not invoke the code-focused `pr-review` or `pre-submit-review` workflow for an
essay. Honor a narrower requested review instead of expanding it to a full panel.

Before dispatch, save a byte-for-byte snapshot, its SHA-256 hash, the original
path, a short requirements brief and the applicable guidance in a unique private
run directory. A temporary directory outside this public repository is suitable.
Record each assignment, permitted input paths and child session ID. Reviewers
must not edit files, dispatch further reviewers, post comments or publish.

Read beginning to end before proposing local cuts. Keep these assignments
distinct. Supply each reviewer only its assigned packet:

| Assignment | What to inspect | Context |
| --- | --- | --- |
| Argument and progression | Describe the actual reasoning sequence; test requirements, missing links and consequential objections. Explain what a reader must supply at a gap. | Complete draft, agreed brief and relevant author decisions. |
| Evidence and inference | Check claims against sources, including scope, dates, causal language and implications hidden in transitions or analogies. An example does not establish prevalence. | Complete draft, source records and relevant author accounts. |
| Voice and reader experience | Assess the explanation, continuity and house voice. Classify a repeated idea's function before calling it redundant. | Complete draft, voice guide, reader description and optional voice samples; no prep notes that explain away omissions. |

A reviewer need not find a problem. Separate prompts or model agreement do not
establish independence or correctness. Label a single-agent self-review as such;
do not report it as a completed independent panel.

Use the existing `mise` tasks: sync styles with `vale-sync`, then run
`lint-prose-json <draft>` and `stats <draft>`. Retain stdout, stderr and exit
status outside public source material. Distinguish prose alerts from an
unavailable checker or a command failure. A non-zero lint result does not end
substantive review.

Save each returned review separately, with the run ID and draft hash. Check its
identity, coverage and passage anchors before accepting it. If a required review
fails, retry once with the same packet and the reported failure. A second failure
is a visible gap, not an empty successful review. Separate sessions reduce shared
drafting context; they do not guarantee statistically independent judgments.

## Validate proposed edits

Use an existing review format when one applies. Each finding's reasoning should
identify the exact passage, its apparent job, the specific reader cost or
unsupported inference and whether the finding is a demonstrated defect,
verification gap or editorial judgment.

Recommend the smallest useful change. State what it could lose: evidence,
scope, uncertainty, voice, orientation or payoff. Keeping the passage can be
the right decision. "AI-sounding," "repetitive" and "too long" are not findings
without a specific explanation.

Check the criticism against the surrounding text and sources. Compare facts
and qualifications in both directions before accepting replacement wording.
Deduplicate overlapping concerns. Do not treat an elegant rewrite or several
matching verdicts as evidence that meaning was preserved.

The agent conducting the requested review owns validation, not the initial
reviewer assignments. Keep a read-only review read-only; when revision is also
authorized, correct demonstrated errors within that scope. Reserve changes to the
author's position and unresolved editorial choices for the author. Use at most
one targeted follow-up pass for affected checks, then report what remains.
Do not chase an empty finding list.

## Author handoff and recheck

Open the complete draft in tuicr at the handoff. Read saved author comments
before editing. Keep proposed edits distinct from accepted decisions; closing a
review window does not mean approval.

If the author is already reviewing the draft, keep additional agent review
read-only until their comments are collected. Compare the current draft hash
with the snapshot before reporting. A changed draft makes the review stale;
do not present it as an assessment of the new text.

After revision, check the requested changes and their effects elsewhere. Reread
the ending against the opening. Name which sources were rechecked; do not
describe a targeted recheck as a fresh audit of every claim.

Keep time, document quality and author understanding separate. Neither fewer
alerts nor a more polished document proves that the author learned more.

## Calibration before more tooling

The first use of this guidance is a trial, not validation. Keep accepted,
rejected and revised findings with the author's reasons in private review
records. Include clean passages and useful repetition when testing reviewers,
not only seeded defects. Revise rules that flatten the voice or create busywork.

Do not add a repetition detector, numerical voice score or authorship detector
as a publication gate. A location-only repetition report remains a possible
follow-up after a pilot demonstrates a need. No new agent type, global skill or
filesystem hook is installed by this document. Review starts on the author's
request, not automatically during drafting.
