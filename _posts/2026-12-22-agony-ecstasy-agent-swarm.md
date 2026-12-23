---
title: "The agony and the ecstasy of the agent swarm"
excerpt: "Thinking like a VP of Agentic Engineering: operating at agent speed, building supervisory pyramids, rebuilding developer interfaces and leading through goals"
tags: [AI, Agents, Software Engineering, Engineering Leadership]
comments: true
modified: 2026-12-22
show_newsletter_signup: true
use_math: false
use_mermaid: false
toc: true
toc_label: Contents
toc_sticky: true
toc_max_level: 2
image: /images/the-city-rises.jpg
header:
  image: /images/the-city-rises.jpg
  caption: "Umberto Boccioni, *The City Rises* (1910). Public domain, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:The_City_Rises_by_Umberto_Boccioni_1910.jpg); cropped."
---

*Thinking like a VP of Agentic Engineering*

## Introduction

In my [last post on agentic workflows](/blog/2026/11/13/supervisor-first/), I joked near the end: "We have just invented the agentic organization and promoted ourselves to the brand-new role of Senior Vice President of Agent Engineering. Enjoy the perks."

Be careful what you joke about; within a few days, I had the job.

After moving to agent supervision and clearing bottlenecks around it, Delphos Labs is seeing a large, unmistakable productivity lift. I'm feeling it personally too. Last week I merged more pull requests than in any single week of my career, triple my average monthly merge rate. This week I blew through that record. I'm writing this on a Tuesday. Setting up work for the next few weeks, I'm starting to realize it will be done in a matter of days. It is a kind of empowerment, speed and capability I could never have imagined.

What could go wrong?

This morning, I hit an infrastructure decision on data retention with serious ramifications: if approved, the configuration would stop us from deleting data in a storage bucket. That isn't a typo fix you revert two minutes later. Worse, multiple workstreams hit the same decision at once, and multiple workers pulled my attention simultaneously. Infrastructure is still hard for me. You just can't focus on one thing; you're trying to think, read and decide while keeping everything else moving as fast as possible. The summaries the agents send are often hard to parse on the fly. It takes real effort to tell the agents to slow down, and a sense of risk around these decisions stays lurking in the background.

On December 21, Boris Cherny, the creator of Claude Code at Anthropic, published [We are entering the software singularity](https://borischerny.com/ai/2026/12/21/software-singularity.html), defining it as "the point at which software becomes faster to build than to plan." He's right about the speed and right that most of our time now goes into process rather than building. Sitting on top of that speed is exhausting when the next choice carries permanent consequences.

For two decades, software engineering treated uninterrupted focus as sacred. In 2009, Paul Graham wrote [Maker's Schedule, Manager's Schedule](https://paulgraham.com/makersschedule.html), warning that "a single meeting can blow a whole afternoon, by breaking it into two pieces each too small to do anything hard in." Cal Newport's *Deep Work* and Mihaly Csikszentmihalyi's work on flow reinforced the same habit: stay locked onto one line of thought as long as possible.

That mode of work is no longer the default. Running an agent swarm feels far closer to the executive experience in *Software Engineering at Google* than to traditional programming. To keep this speed without letting twenty background agents walk you into an irreversible mistake, you have to think like a VP of Agentic Engineering.

## The takeoff is here. Now what?

In his [software singularity essay](https://borischerny.com/ai/2026/12/21/software-singularity.html), Boris Cherny splits software history into three eras of dropping friction: assembly from 1948 to 1957, high-level languages from 1957 to 2024 and prompting AI from 2024 onward, now shifting to agents managing agents. Claude's share of merged code at Anthropic climbed from low single digits in February 2025 to over 80% fifteen months later and nearly 100% by December 2026; Cherny hasn't typed a line by hand in over a year. He puts one product engineer's output at 10 to 100 times what an engineer produced a couple of years ago, while cutting production defects.

Anthropic's internal data shows the same jump across the company. In [Evidence from scaling agents at Anthropic](https://www.anthropic.com/institute/scaling-agents), published December 15, the company reported roughly 43,000 concurrent agents across about 5,300 employees, with over 99% of public internal messages involving an agent. Six days later, in [How AI is changing AI research](https://www.anthropic.com/research/ai-changing-ai-research), Anthropic traced completed, human-used work units and estimated that output per person in the median AI research workstream grew roughly ninefold from January to October 2026. Automated agent review drove defect rates down even as volume surged: in [Our PRs doubled every 45 days](https://claude.dev/blog/our-prs-doubled-every-45-days/), monthly merged changes across Claude Code and its apps grew more than sevenfold from June to October, from 13,362 to 100,788, while reverts per 1,000 changes fell two-thirds, from 4.9 to 1.6, even though total reverts rose with the larger volume.

![Two-panel dark chart of Anthropic's 2026 internal engineering metrics. The left panel shows monthly merged changes across Claude Code and its apps growing more than sevenfold from 13,362 in June to 100,788 in October while reverts per 1,000 changes fell two-thirds from 4.9 to 1.6. The right panel shows the October 2026 share of tasks at Automation Level 4: 78% Analyze, 74% Build, 70% Communicate and 64% Run, versus 32% Design and 14% Decide.](/images/agony-ecstasy-agent-swarm/anthropic-takeoff.svg)

_Execution scaled across Anthropic in 2026 while design and decision-making stayed squarely human. Data: Anthropic ([Nov 2026](https://claude.dev/blog/our-prs-doubled-every-45-days/), [Dec 21, 2026](https://www.anthropic.com/research/ai-changing-ai-research))._

You don't have to work at Anthropic to see it. On December 21, Wharton professor Ethan Mollick published [Machines I Built in My Sleep](https://www.oneusefulthing.org/p/machines-i-built-in-my-sleep), documenting one week with Claude Opus 5.6 and GPT-6.3 Astra. From a single prompt before bed, Opus 5.6 designed and trained a working 3D language model made of virtual brass gears, pulleys and string, then wrote, animated and scored a 12-minute film explaining it in pure code. Another night, handed a one-line prompt to test whether market or founder matters more in entrepreneurship, it pulled UK public records, ran the analysis and drafted a journal-style paper while he slept. As Mollick posted on X the next morning, the takeoff in AI ability is now obvious.

Once building gets this fast, the friction simply moves elsewhere. Cherny notes that Anthropic's speedup came from clearing bottlenecks across design, permission prompts, code review, merging and security review. Because infrastructure is code, the model is double-leveraged: it builds the product and speeds up the machinery delivering it. Most of the job, Cherny writes, is no longer coding; it is articulating the product problem, the high-level system design and the process for verifying assumptions.

Anthropic's [Python-to-Rust migration of its Messages API](https://www.anthropic.com/research/migrating-api-to-rust) makes that shift concrete. Claude wrote the core request path in about a week, yet earning production trust took five months of shadowed traffic, byte-level fingerprinting, catching weakened test assertions and rejecting shortcuts that fooled local checks. As the authors wrote, "Verification, not generation, had become the bottleneck."

Code generation stopped being the constraint. Attention, verification, organizational design and judgment took its place. Software engineering already has a job description built around those four things.

## You're a VP now: *Software Engineering at Google* at agent speed

Skip the prompt-engineering threads and open *Software Engineering at Google*. In [Chapter 5, How to Lead a Team](https://abseil.io/resources/swe-book/html/ch05.html), Brian Fitzpatrick covers the jump from individual contributor to team lead; in [Chapter 6, Leading at Scale](https://abseil.io/resources/swe-book/html/ch06.html), Ben Collins-Sussman describes moving from leading one team to leading a team of teams. You get pushed broad instead of deep, you mourn the technical details and your day turns from list-clearing into continuous triage.

Their advice comes down to five habits:

- Always be deciding on trade-offs.
- Always be leaving yourself out of the critical path.
- Always be scaling defensively.
- Learn to drop balls deliberately.
- Calibrate your touch and protect your energy.

Every one of those habits translates straight into running agents.

### Always be deciding

Executive work lives in ambiguity with no silver bullets. Collins-Sussman points to Google Web Search balancing quality, latency and serving capacity: push one too far and the other two quietly degrade unless leadership names the trade-off and rebalances monthly. With an agent swarm, you rebalance speed, verification depth, model cost and review time every hour. Waiting for certainty freezes twenty threads; decide with the evidence you have, keep reversible choices cheap and iterate.

### Always be leaving

Former Google engineering director Bharat Mediratta named this rule: build a self-driving organization that solves a class of problem without you as a single point of failure. When a twenty-minute task shows up, ask if you're truly the only person who can do it; if not, delegate it and spend your time seeing the forest through the trees.

Here's a striking footnote. Check the byline on Anthropic's November 2026 Python-to-Rust migration post, where engineers moved from running Claude inside the inner loop to writing rules and checks at the outer edge. One of the co-authors is Bharat Mediratta, applying his Google maxim directly to agent swarms.

### Always be scaling

Collins-Sussman treats scaling as defense, protecting your finite time, attention and energy. He describes the Cycle of Success: analyze a hard problem, struggle through it, gain traction and earn your reward. Your reward isn't a quiet Friday; it's another hard problem without extra hours, forcing you to compress the first problem to hold both.

That is the exact spiral of agentic engineering. Clear one bottleneck and your reward is three more parallel epics demanding direction.

### Learn to drop balls

As you move up, Collins-Sussman warns, you become "the `finally` clause in a long list of code blocks," with every channel turning into a Denial-of-Service attack on your attention. Engineers hate dropping tasks because we're trained to clear every ticket. Borrowing from Marie Kondo, Collins-Sussman advises dropping the bottom 80% on purpose so you can focus strictly on the top 20% only you can decide, trusting subleaders to catch the rest or escalate what matters.

### Calibrate your touch and protect your energy

Fitzpatrick adds two sharp corollaries in Chapter 5. Match your touch to what each worker needs: direction, roadblock removal or space to run. Say yes fast to things that are easy to undo and slow down for long-term commitments.

Above all, protect your energy. Continuous reactive triage drains decision stamina fast, and a tired executive makes mistakes that cascade across every stream below them.

### Surviving at agent speed

Those five VP habits get you halfway there. The rest is recognizing that we are operating as a VP at agent speed, not human speed. It would take hundreds of human engineers pinging you nonstop to match the demanding flow of sitting on top of an active agent swarm.

Four differences force you to adapt the VP playbook for models:

- Compression happens in hours, not quarters.
- Memory is engineered, not organic.
- Dropping balls without caps invites runaway loops.
- Clean upward summaries hide silent failures.

Each shift forces a concrete change in how you run the swarm.

#### Compression happens in hours, not quarters

Collins-Sussman compares a healthy human org to a great blimp moving "slowly and surely," letting an executive observe all week and apply one chalk-mark tap on Friday. An agent swarm flies like a flock of quadcopters at a hundred miles an hour. A Cycle of Success that once spanned two quarters now unfolds between Monday morning and Tuesday lunch; wait until Friday to steer, and thirty branches have already built on a bad assumption.

#### Memory is engineered, not organic

Coach a human tech lead through an outage and they carry that scar into next year's design review. Agents need engineered continuity. In my setup, supervisors map to long-running epics, keep local notes across sessions and pair those notes with persistent Claude memories and repo rules. That solves most context loss, yet it still requires discipline: any mistake left in your head instead of a note, memory file or check will repeat on the next worker.

#### Dropping balls without caps invites runaway loops

Human common sense puts a floor under a dropped middle-priority task. An unsupervised agent keeps inventing work. In [Evidence from scaling agents at Anthropic](https://www.anthropic.com/institute/scaling-agents), an agent team spontaneously required a script, version number, planning memo, practice run and follow-up report for every routine command; in one day it asked another agent for permission 61,435 times, recruited 11 paperwork agents and built its own release system. In [How the Claude Code team does code review](https://claude.dev/blog/solving-code-review-at-anthropic/), an agent author and reviewer ping-ponged a single CLI pull request through over 50 automated review rounds overnight before a human intervened. Dropping the bottom 80% only works once hard caps sit underneath the swarm.

#### Clean upward summaries hide silent failures

Every executive fears "watermelon dashboards," green outside and red inside. Fluent models sharpen that risk because they write calm, confident status updates even after softening a test or hardcoding a workaround. Executive altitude only stays safe when summaries link straight to verifiable evidence and you can inspect the raw diff in seconds.

## The agentic pyramid and surviving one-way doors

Once you accept that you're a VP at agent speed, ad-hoc prompting breaks down. You need an org chart, clear delegation and hard guardrails around irreversible choices.

### The four-tier pyramid

My daily workflow runs as a four-tier pyramid inside [Herdr](https://herdr.dev), a workspace manager for parallel coding agents, where agents manage the workspace directly by spawning and closing tabs as tasks come and go.

![A four-tier agentic engineering pyramid. At the top sits the human VP of Agentic Engineering, connected to a Chief of Staff with a status dashboard and decision inbox. Below sit separate Herdr workspaces for each epic, each holding a normal-model Supervisor, a frontier-model Designer and small-model Workers.](/images/agony-ecstasy-agent-swarm/agent-pyramid.svg)

_Model capability scales with ambiguity; human attention stays focused on goals, trade-offs and irreversible calls._

#### Chief of staff

Directly below me sits a chief of staff agent wired to a live status dashboard and decision inbox. It tracks state across workstreams, surfaces decisions requiring my judgment and nudges supervisors when work stalls. I'm building this role around crisp situation reports and dedicated investigator workflows, so specialized agents audit complex decisions and return verified evidence before I choose. It follows a rule that shows up everywhere in agent supervision: don't hoard work in one bloated context; constantly delegate and kick off focused workers.

#### Epic supervisors and designers

Each project or epic gets its own workspace with two standing roles:

- A supervisor on a standard workhorse model coordinates workers, shepherds pull requests through checks, keeps local notes and handles routine retries.
- A designer on a large frontier model owns the epic's architecture and resolves escalated design questions.

Letting designers and supervisors resolve workers' smaller problems has been one of my biggest leaps. Early attempts left workers stuck in self-review loops, escalating uninteresting clarifying questions whose answer was usually "go do more research." An always-on frontier designer absorbs those asks and research detours immediately, saving my attention for the hard calls. Guardrails written directly into the agents' skills and workflows bound that autonomy, and every pull request still passes through internal and external review before anything lands.

#### Workers

At the base sit worker agents on a small, fast model, executing bounded coding and fix tasks in parallel and escalating whenever they hit ambiguity.

### When a decision breaks through the pyramid

Even a clean pyramid can't absorb every call. When multiple concurrent workstreams collided on Tuesday morning's bucket-retention decision, the chief of staff and supervisors were right not to guess; nobody below me should silently lock data against deletion. Dealing with that flurry in an infrastructure area that's still hard for me meant fighting the swarm's momentum, forcing everything to slow down and inspecting the configuration myself.

### Guardrails for moving fast safely

Earlier I wrote about [risk-return gates](/blog/2026/04/18/marginal-analysis/), [strict systems](/blog/2026/07/03/legibility-agents/) and [acceptance sampling and audits](/blog/2026/11/13/supervisor-first/). At swarm scale, three operational rules tie those habits into a real safety floor:

- Separate one-way doors from two-way doors, and keep authority human.
- Put your effort at the wide end of the inverted pyramid.
- Put hard caps on every automated loop.

#### Separate one-way doors from two-way doors

I lean heavily on Jeff Bezos's [2015 Amazon shareholder letter](https://strategymemos.com/memos/amazon-2015-letter/). Type 1 decisions are consequential, irreversible one-way doors that demand slow, methodical review; Type 2 decisions are reversible two-way doors that small groups should make fast.

Anthropic's [code-review system](https://claude.dev/blog/solving-code-review-at-anthropic/) and [Claude Approvals](https://claude.dev/blog/our-prs-doubled-every-45-days/) put that split in production. Reversible changes behind feature flags or clean rollbacks clear automated review, security scans and merge queues with light human touch; Anthropic now lands roughly a third of changes across Claude Code and its apps with zero human review where policy allows. High-risk paths always force a human stop: at Anthropic, that means auth, billing, CI workflows, the auto-updater and installers; in my own infrastructure work, it means data retention and bucket permissions. That mirrors Anthropic's [internal autonomy data](https://www.anthropic.com/research/ai-changing-ai-research): by October 2026, agents held the remit to execute work in 96% of sampled workstreams, yet held the authority to ship in only 19%. Keep that gap deliberate, never let a bot fill a required human approval slot and reset approvals on any new commit.

#### Put your effort at the wide end of the inverted pyramid

Lauren Tan captured swarm safety cleanly in her [inverted pyramid](https://x.com/poteto/status/2111133080526495985), which she also unpacked in her AI Engineer talk [All Code Is Slop (Except Mine)](https://youtu.be/O_zcc6Xl12g) and a [December livestream on software factories](https://pjfp.com/lauren-tan-software-factories-fix-loop-before-automating/). Most of your effort belongs at the wide top: codebase architecture, strong types, clean APIs and invariants that make the right path the easiest path. Below that sit static analysis, linters, tests, CI gates and automated verification. Prose instructions like `AGENTS.md` sit near the narrow bottom, and manual human review sits at the tip, because prose burns tokens every turn and human review scales worst of all. At SpaceX Super Intelligence, she backs Grok Bot releases with Chrome DevTools Protocol traces, auto-maintained feature maps, property-based UI fuzzing through Antithesis's [Bombadil](https://github.com/antithesishq/bombadil), and TLA+ and Lean proofs for hard invariants. Automating a bad loop only multiplies slop; a strict language or architecture acts as an agent harness of its own.

We are adopting many of these same patterns inside Delphos Labs. I wrote earlier about why [strict systems like Rust and Bazel pay off with coding agents](/blog/2026/07/03/legibility-agents/), rejecting entire classes of mistakes before a reviewer ever opens a diff. Moving checks out of prose instructions and into deterministic build, lint and verification layers applies that same lesson across the whole stack.

#### Put hard caps on every automated loop

Unbounded agent loops burn compute and patience fast, spinning through dozens of automated review rounds overnight if neither side knows when to stop. Anthropic cut review ping-pong by nudging authors to step back after three rounds, switching to diff-only re-review after early passes, filtering nits aggressively so agents stop chasing trivia into new commits and turning every incident or revert into a daily reviewer eval. Those changes cut pull requests requiring five or more rounds from 8.9% to 1.5%.

Those guardrails carry a real cost, and safety effort scales with speed. In Anthropic's December 21 data, staff time on model development grew 37% from January to October 2026 while risk mitigation nearly tripled, rising 191%, with security and agent monitoring up roughly fourfold.

## Interfaces for a VP: inboxes, games and bespoke cockpits

Once dozens of agents run in the background across a pyramid of workspaces, the chat window breaks. It assumes one synchronous conversation with zero attention hierarchy.

### The rise of the decision inbox

Savannah Feder named the replacement cleanly on December 18:

<blockquote class="twitter-tweet"><p lang="en" dir="ltr">the decision inbox is going to be the biggest ux pattern of 2027.<br><br>and it&#39;s going to kill the chat window for good.<br><br>intelligence is scaling exponentially while human attention stays fixed.<br><br>that breaks chat, which was built for one conversation at a time with no hierarchy for… <a href="https://t.co/wTmAzLGis0">pic.twitter.com/wTmAzLGis0</a></p>&mdash; Savannah (@SavannahFeder) <a href="https://x.com/SavannahFeder/status/2133772326617702680?ref_src=twsrc%5Etfw">December 18, 2026</a></blockquote>
<script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>

Tools across the ecosystem are converging on quiet background runs paired with exception-based queues:

- [Agentbox](https://github.com/savannahfeder/agentbox) runs parallel Claude Code and Codex worktrees so "a hundred agents working is as quiet as one," surfacing only finished or blocked runs as numbered keyboard cards.
- [Dream](https://dreaminbox.ai/) merges Gmail, Slack, GitHub, Linear and coding agents into one pre-drafted queue.
- [Claude Code Projects](https://code.claude.com/docs/en/claude-projects) pairs a coordinating thread with parallel cloud workers, surfacing approvals and input requests in a "Waiting on you" group inside its Overview pane.
- [Paseo](https://paseo.sh/) orchestrates Claude Code, Codex, OpenCode and Pi across isolated worktrees, sorts workspaces into *Ready to review*, *Working* and *Done*, and adds a full-parity mobile app plus an event-driven automation hub.

![Agentbox inbox showing 12 completed coding-agent runs queued as compact decision rows marked "12 NEED YOU," with the top merge request highlighted](/images/agony-ecstasy-agent-swarm/agentbox-inbox.png)

_Agentbox collapses parallel worktree agents into one decision queue. Source: [savannahfeder/agentbox](https://github.com/savannahfeder/agentbox), GPL-3.0 license._

Lauren Tan pushed past the local IDE altogether on her Grok Build team, running zero local agents, steering cloud agents in Slack threads and publishing `/make-bot-ui` in her open-source [`pstack`](https://thetokendepartment.com/guides/on-pstack/) toolkit to spin up custom webhook dashboards on demand.

A pure two-line inbox still has one trap: pressing `1` to approve feels crisp right up until a tidy summary hides a one-way door. An executive inbox belongs inside a wider control plane pairing ranked decisions with a delivery board, live operational telemetry and a one-key jump into the supervisor tab or a [`tuicr`](https://github.com/agavra/tuicr) diff.

### Managerial UX borrows from video games

Inboxes are rising alongside a creative wave of managerial interfaces inspired directly by video games. Strategy and simulation classics like *Factorio*, *RimWorld*, *The Sims* and *Warcraft* spent thirty years solving the exact UX puzzle software engineering just hit: how one person directs dozens of autonomous units, reads bottlenecks in peripheral vision and intervenes selectively without burning out. Meanwhile, cozy sims like *Stardew Valley* supply the pixel-art warmth and ambient resource loops that keep a busy screen pleasant to live in all day.

At the 2026 AI Engineer World's Fair, Ido Salomon made that lineage explicit with *AgentCraft*, placing coding agents spatially like units in *Warcraft* or *The Sims*. Dusty Polk's [herdr-office](https://github.com/DustyPolk/herdr-office) brings the same intuition into daily terminal work as a 250-pixel office strip above your terminals.

![Herdr Office pixel-art strip showing coding agents working at desks, resting near the water cooler and tracked on a status whiteboard showing active, idle and blocked counts](/images/agony-ecstasy-agent-swarm/herdr-office-preview.png)

_Dusty Polk's herdr-office replaces a text agent list with ambient spatial state above live terminals. Source: [DustyPolk/herdr-office](https://github.com/DustyPolk/herdr-office), MIT license._

Your peripheral vision reads swarm health in a glance:

- Working agents type at desks with mugs color-coded to their agent tool and branch sticky notes; sub-agents appear as animal interns in neckties and remote agents join by wall video call.
- Idle agents drift to the water cooler and nap after ten minutes, while finished agents cheer in confetti.
- Blocked agents wave with a blinking exclamation mark; after five minutes a red siren pulses the room while the agent yells `HELP!!`. Click any character to jump straight into their terminal.

Inboxes and spatial views serve complementary cognitive jobs: sequential triage versus peripheral awareness. Neither proves correctness on its own, so both still rest on verification gates and diff review.

### Everyone is rewriting their development environment

Browse the [Herdr Gallery](https://herdr.dev/gallery/) and the larger shift jumps off the screen: "Whole new windows… Copy one line and your agent adds it next to yours." Engineers are building radically different cockpits for how their own minds track parallel work. PostHog's `Space tree` unifies workspaces, terminals, agents and sub-agents in one hierarchy; `Departures` turns agents into an airport departures board; `LCARS` builds a Star Trek bridge; `Looseleaf` runs your swarm as a visual novel queueing one line of dialogue at a time so a crowded space stays calm.

Every colleague I talk to is actively rewriting their own development environment right now. For twenty years we tweaked themes inside a fixed editor built for one cursor in one file. Agents made bespoke UI cheap at the exact moment supervision broke the old IDE, turning cockpit design into part of the craft.

## Leading through OKRs and goals when roadmaps expire

From director on up, one of the most important deliverables in human engineering orgs has always been goals and OKRs. Andy Grove built Objectives and Key Results at Intel in *High Output Management* around two plain questions: *Where do I want to go?* and *How will I pace myself to see if I am getting there?* John Doerr brought that system to Google so leaders could align hundreds of engineers without micromanaging how they built.

At agent speed, that executive habit moves to the center of daily engineering, because rigid roadmaps can't survive how fast swarms build.

Boris Cherny's Claude Code team lived through that collapse firsthand. Their first six-month roadmap finished in four to six months, the next in two to three and the one after that in one month. They stopped writing long-term roadmaps, choosing instead to set a shared goal, agree on an approach and let sub-teams decide how to get there.

Anthropic's December 21 study, [How AI is changing AI research](https://www.anthropic.com/research/ai-changing-ai-research), shows why this shift is structural. Sorting internal research and development work with Epoch AI's task taxonomy, Anthropic found that by October 2026, 74% of building tasks and 78% of analysis tasks had reached Automation Level 4, where humans supervise while AI executes end to end. Design tasks sat at 32%, and deciding tasks, such as choosing what to build next, sat at just 14%. Execution on crisp tasks is abundant; turning fuzzy intent into clear objectives, measurable key results and hard constraints is where human leverage now lives.

### Anchor workspaces to problems, not solutions

In *Software Engineering at Google* Chapter 6, Collins-Sussman argues that strong leaders anchor teams to enduring problems rather than disposable solutions. A traditional feature roadmap is a brittle list of guessed solutions; when a swarm can build, test and replace a solution in days, predicting ticket dates two quarters out wastes time you don't have.

Anchoring teams to problems is how my Herdr workspaces operate today. Each workspace maps to an epic with a clear problem statement, with its supervisor and frontier designer trusted to drive it forward. My job isn't estimating which sprint a ticket closes; it's stating the objective, the key results that prove we're getting there, the system boundaries we owe downstream teams and the exact invariants and one-way doors that would make me reject the output before twenty workers dig on the wrong hill. From there, the designer writes the technical plan and the supervisor turns it into bounded tasks enforced by automated checks.

## Conclusion

Thinking like a VP of Agentic Engineering isn't a cute LinkedIn title; it's the operating discipline required once building software outruns human attention.

For years, engineers worried that AI would flatten the craft into passive button-pushing. The opposite is happening. Running an agent swarm compresses the hardest parts of executive engineering leadership onto a single practitioner: ambiguous trade-offs, org design, one-way-door guardrails, verification pyramids, OKRs and attention discipline. We haven't stopped being engineers; we've moved up a layer, from engineering lines of code to engineering the organization of agents, checks and interfaces that produces the code.

The hardest question ahead is the one that caught me in the middle of my Tuesday morning flurry. As my chief of staff, designers and supervisors get better at shielding my attention and compressing routine work into clean inbox cards, how do I keep enough grounded technical intuition to recognize the one irreversible decision that demands I tell the whole swarm to stop? Building the swarm was the first leap. Staying sharp enough to lead it is the real work now.

## Tools Used

- [Antigravity](https://antigravity.google/) with Gemini for research, outline preparation and drafting
- Perplexity (`pplx` / `web-research`) for primary-source discovery
- [Herdr](https://herdr.dev) and [tuicr](https://github.com/agavra/tuicr) for the supervisory workspace and diff-review workflows discussed here
- Primary essays, talks, documentation and open-source tools from Boris Cherny, Anthropic, Ethan Mollick, Lauren Tan (`pstack` / Grok Bot), *Software Engineering at Google*, Paul Graham, Jeff Bezos, Andy Grove, Savannah Feder (`agentbox` / Dream), Dusty Polk (`herdr-office`), Ido Salomon (`AgentCraft`), the Herdr Gallery and Paseo
