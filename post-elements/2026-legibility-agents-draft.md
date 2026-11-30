# DRAFT: Agentic Coding Assistants are a Route for Increased Legibility

Status: DRAFT PROSE (introduction only, for author review). Not yet in `_posts/`. Frontmatter,
image, and later sections to follow. Voice check applied: no em dashes in body prose, no Oxford
comma, semicolons over asides, concrete before abstract, no bold-label scaffolding, only sourced
facts. Scott is not named yet (option B, reveal in §2).

---

## Introduction

The last few months at Delphos Labs have been busy in a way that keeps surprising me. We shipped
a second version of our product, rewritten from scratch in Rust. The first version was Python.
I have spent most of my other hours deep in infrastructure, and somewhere in the middle of all
that we moved our entire build system over to Bazel. None of these were small projects. Any one
of them, a few years ago, would have been the kind of thing a team argues about for a quarter
before deciding it is too expensive to attempt.

What strikes me is not that we did them. It is how little the old objections came up.

Take the Rust rewrite. Rewriting a working product into a language nobody on the team has years
of experience in used to be a firing-and-hiring decision. You would need to retrain the people
you have or replace them with people who already know the language, and either way you would pay
for it in months of lost velocity while everyone climbs the wall. Rust has a famous wall. The
borrow checker rejects your code until you learn to think the way it wants you to, and that
apprenticeship was the whole cost. For most teams it was reason enough not to switch. We switched
in a sprint. Our CTO Caleb Fenton wrote about the experience, and his framing has stuck with me:
he built twenty thousand lines of Rust for a language he does not know, using agents, and found
it easier than writing Python. "With Rust," he put it, "the actual compiler did the babysitting."

The Bazel move was the same shape. Bazel is a genuinely powerful build system, the one Google
runs at a scale most of us will never see, and it is also notorious for how hard it is to learn.
The BUILD files are a language of their own. The usual advice is that it only pays off if you are
big enough to staff a team whose job is to keep the build working for everyone else. We are not
that big. We adopted it anyway, and it went well, because the thing that used to make it
expensive, the long climb into an unfamiliar and unforgiving system, was not a climb we had to
make ourselves.

Infrastructure told the same story from a third angle. Infrastructure work has always sat behind
a wall of specialized languages and unfamiliar habits of thought, the kind of thing you get good
at only by doing it for years. That wall came down too.

So here is the pattern I keep turning over. In each case there was a tool worth adopting, and in
each case the reason not to adopt it was the same: it would take too long to become good enough
at it. That cost did not disappear this year. Something else happened. The cost moved. Somebody,
or something, is still paying the price of learning to satisfy a strict and unforgiving tool; it
is just no longer us.

I have written before about where a team should spend its scarce human attention once software
itself gets cheap to produce. This is a companion to that idea, pointed at a narrower question,
and a stranger one. These tools all made a bargain with their users, and the bargain was always
understood to run one way. You accept the tool's rules, you pay in effort and training, and in
return the tool makes your work more orderly, more checkable, more legible. The agent changes who
pays without changing the bargain. And once you see that, you start to notice that the bargain
was never as simple, or as one-directional, as it looked.
