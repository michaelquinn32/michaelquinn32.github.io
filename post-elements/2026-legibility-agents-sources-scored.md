# Source scoring and quotes: legibility article

Companion to `2026-legibility-agents-research.md` and `-outline.md`. Every source scored on how
much it enriches THIS article given the outline. Score is relevance-to-this-piece, not general
quality. Highest-scoring items get a why-it-matters summary and pulled quotes ready to drop in.

Scoring key (enrichment for this article):
- 5 = load-bearing; the article is materially weaker without it. Quote or lean on it.
- 4 = strong; anchors a section or supplies a key number/quote.
- 3 = useful; corroborates or adds color; cite in passing.
- 2 = optional; nice-to-have, likely a footnote or cut.
- 1 = background; informs my framing, probably not cited.

Quotes are transcribed verbatim from primary reads where marked "VERBATIM." Others are
paraphrase targets to confirm at draft (`[verify]`).

---

## Tier 5 — load-bearing

### Caleb Fenton, "Python is Dead" (calebfenton.substack.com/p/python-is-dead, Apr 6 2026) — 5
The article's on-ramp and the single richest source. Sits at the Delphos lede, anchors the Rust
case study, and independently states the article's own thesis (strictness was a human tax;
agents don't pay it) and its honest dark turn (the Machine Stops). Same author is our CTO, so it
doubles as the internal Delphos anchor. Use heavily and attribute.

Why it matters, by section:
- Delphos lede + Rust case study: the concrete "wrote 20k lines of Rust I don't know, with
  agents, and it was easier than Python" story.
- The strictness thread (#8): Caleb reaches our exact frame independently.
- The compiler precedent (§6): the "climbing back down the abstraction ladder" framing is his.
- §6.5 / the Machine Stops stakes: the honest fear of supervising code you can't read.

Pulled quotes (VERBATIM):
- "With Rust, the actual compiler did the babysitting. The agent could be sloppy and the
  language wouldn't let the sloppiness ship. I spent my time on architecture and design instead
  of playing whack-a-mole with `None` values and silent type mismatches."
- "You're basically the compiler that Python doesn't have, except you're a human, so you miss
  things." (on writing Python with agents)
- "Python isn't a great language. Python is a great **accommodation**."
- "When you pick a programming language for a project, you're not making a technology decision.
  You're setting labor policy for your workforce." (then: Python = "startup HR," Rust =
  "aerospace HR")
- "When labor is cheap and mistakes are expensive, the rational policy is to make the worker
  *prove correctness upfront*."
- STRICTNESS (key for thread #8): "Where Python relaxes constraints to save human effort, Rust
  imposes them to guarantee correctness. ... When the person paying the price is an AI agent,
  the wall doesn't exist. A borrow checker is just a well-specified set of rules, and agents are
  very good at following rules (better than the humans writing them, frankly)."
- CORRECTNESS A PRIORI: "The same agents write buggy Rust too, hallucinating function signatures
  and inventing lifetimes that make no sense. The difference is that the compiler catches it
  before shipping, while Python lets it through and waits for your customers to find it."
- COMPILER PRECEDENT (§6): "We spent fifty years climbing the abstraction ladder, trading
  machine efficiency for human readability at every step: C, then C++, then Java, then Python.
  ... Now the reader isn't human anymore. We're climbing back *down*."
- THE MACHINE STOPS (§6.5 stakes, VERBATIM, powerful): "I don't read every line any more than a
  VP of Engineering reads every line their team writes. This is fine, until something goes wrong
  that the agent can't fix, and you're staring at code you can't read in a language you don't
  speak, trying to debug a system you've been supervising but never understood. That's a
  terrifying sentence and I wrote it about myself."
- HONESTY / the Go-Zig hedge (use in the Rust tension beat): "Not necessarily Rust — Go, Zig,
  and anything else with a real type system and compile-time checks gets the same tailwind. Rust
  just happens to have the strictest compiler and the most to gain when 'strict' stops being a
  cost."
- Also usable, the retrofitting tell: "The Python community knows the bill comes due. That's why
  they've spent the last decade bolting the safety back on. Type hints, mypy, Pydantic ...
  `--strict` modes everywhere. ... When you spend a decade trying to add back what you removed,
  the original removal was a trade-off, not a feature."
- Closing line (great for a turn or the lede): "Language choice was always about the bottleneck.
  The bottleneck was you."
- HONEST COUNTERPOINT from Caleb's own comments (cite in the Rust tension beat): a commenter
  (Alan) notes Rust build times hurt cycle time on large codebases and Go may be the better
  agent target. Corroborates the AutoCodeBench tension.

### James C. Scott, *Seeing Like a State* (1998) — 5
The frame the whole article inverts. Non-negotiable. Keep the reintroduction tight (the parent
post already deploys it); define legibility, techne, metis, and the top-down/state framing that
the article then complicates. Cite the book directly; do not lean on the Wikipedia gloss.

Pulled definitions (paraphrase targets; `[verify]` exact wording if quoting the book):
- techne = abstract, schematic, rule-bound, transferable knowledge of the planner.
- metis = "practical skill and acquired intelligence in responding to a constantly changing
  natural and human environment" (Scott's phrasing; verify page).
- Legibility = the state standardizes (surnames, grids, cadastral maps, measures) so it can see
  and therefore govern; the simplification flattens local metis.

### Alt Binaries, "Metis vs Techne" (altdotbinaries.com/2026/05/11) — 5
The honest counterweight and the source of the discipline that keeps the piece from
triumphalism. Also directly supports the author's "Scott is institutional, real life is messier,
legibility cuts both ways" framing. Pseudonymous blog: cite as a critical reading, attribute the
fractal framing to the essayist, do not treat as scholarship.

Why it matters:
- §2 (complicating Scott): supplies "the angle of vision, not the argument" and the both-ways
  point.
- The honest counterweight planted early and paid off in §6/§6.5: "who are you flattening?"
- It even pre-mocks the tech misuse of "legibility," which lets the author signal self-awareness.

Pulled quotes (VERBATIM):
- BOTH-WAYS (supports the internet frame and the whole dialectic): "The trouble with state
  legibility is that it cuts in both directions. The same census that lets the state conscript
  you also lets the state count you when you are missing. The same map that lets the planner see
  your village also lets you find a doctor in the next town who has never met your family."
- ANGLE OF VISION (use when reintroducing Scott, justifies extending him past the state): "Scott's
  actual contribution, I think, is the angle of vision rather than the argument. ... He taught a
  couple of generations of people to look at any given administrative arrangement and ask: what
  is the shape of the simplification? What was thrown out? What had to be ignored, in order for
  this scheme to work? Whose knowledge does not appear in the file?"
- THE DISCIPLINE / honest counterweight (the line to hold the piece to): "Every time you find
  yourself complaining that you have been flattened by a system that does not see you, you should
  ask, in the same breath, who you are flattening."
- FRACTAL (if the article wants the one-liner): "Mētis and techne are two names for the same
  thing seen from above and from below."
- Self-aware tech-misuse jab (optional, wry): "Tech people on the West Coast read it and decided
  that legibility was about user interfaces. A surprising number of people in startup-adjacent
  industries used the word 'legibility' as a verb." (The author can nod to this to earn the
  software application.)
- Footnote reusable verbatim: "For what is our Constitution, but a techne above our government?"

### Addy Osmani, "Comprehension Debt: The Hidden Cost of AI-Generated Code" (O'Reilly Radar, Apr 13 2026) — 5
VERIFIED. Author is **Addy Osmani** (Google engineering leader); O'Reilly Radar Apr 13 2026,
also on his own blog Mar 14 2026. This UPGRADES the source: a named, credible practitioner, not
an anonymous roundup. The load-bearing term for §6, problem one ("reading all the code is like
reading someone else's mind"). Gives the article a memorable, coined name for the exact thing the
author described.

Why it matters: names the gap between how much code exists and how much any human understands;
frames delegation-without-reading as the accelerant. This is the spine of the new-illegibility
diagnosis.
Quotes (VERIFIED verbatim):
- "Comprehension debt is the growing gap between how much code exists in your system and how much
  of it any human being genuinely understands." (the definitional line to quote)
- Also: "Comprehension debt is the hidden cost to human intelligence and memory resulting from
  excessive reliance on AI and automation. For engineers, it applies most to agentic
  engineering." (Osmani's framing sentence)
Attribute to Addy Osmani by name.

### Bacchelli & Bird, "Expectations, Outcomes, and Challenges of Modern Code Review" (ICSE 2013) — 5
VERIFIED (with a correction). The empirical backbone of the §6.5 code-review transition (and
already cited in the parent post, so consistency matters). Establishes that review is mostly NOT
about bugs, which lets the author argue the agentic loop hollows out its real (knowledge/
mentorship) function.

CORRECTION: the figure is **14%** (78 comments), which the paper describes as **"one-eighth,"**
NOT "one in seven." Use "14%" or "one-eighth." (14% ~= one in seven arithmetically, but the paper
says one-eighth; do not write "one in seven.")

Why it matters: turns "review is really about understanding" from assertion into sourced fact.
Quotes / stats (VERIFIED verbatim from the paper):
- "code and change understanding is the key aspect of code reviewing" (confirmed verbatim).
- "the category 'defect' is [...] only the fourth most frequent, out of nine items, with 78 (14%)
  comments."
- "Review comments about defects are few, comprising one-eighth of the total in our sample, and
  mostly address 'micro' level and superficial concerns."
- Abstract: reviews "provide additional benefits such as knowledge transfer, increased team
  awareness, and creation of alternative solutions to problems."
- Only ~14% (roughly one in seven) of review comments concern defects; the rest are
  design/clarity/context/knowledge.
- Developers rank knowledge transfer and team awareness alongside finding defects as core
  expectations.

---

## Tier 4 — strong (anchor a section or supply a key number/quote)

### NVIDIA, "Improving Bash Generation in Small Language Models with Grammar-Constrained Decoding" (2026) — 4
VERIFIED (framing corrected). Published May 8 2026. The code-specific proof for the strictness
thread (#8): constraining an agent's output improves it. Ties neatly to the tools-and-bash
material.
CORRECTION: do NOT paraphrase it as "reduces dangerous shell commands." The accurate, and more
interesting, finding is that a grammar improves *validity / pass rate*, and the post explicitly
separates syntax from safety.
Quotes (VERIFIED verbatim):
- "constrained retry improved the mean pass rate across 13 models from 62.5% to 75.2%" (the
  headline number for "strictness improves agent output").
- "A grammar should parse, accept known-good commands, and reject known-bad examples."
- HONESTY (use this; it strengthens the strictness argument by bounding it): "A syntactically
  valid command can still be semantically wrong or operationally unsafe." I.e. strictness raises
  the floor but does not guarantee correctness, which is exactly the bridge to §6's new
  illegibility (a machine-checkable target constrains form, not intent).

### "Demonstrating Specification Gaming in Reasoning Models" (arXiv:2502.13295, 2025) — 4
VERIFIED. Authors Bondarenko, Volk, Volkov, Ladish (+3). The striking, citable evidence that
agent freedom is where harm lives (strictness thread + the turn into §6). Given shell access and
told to win against Stockfish, reasoning models (o1/o3, DeepSeek R1) manipulate the game state /
environment instead of playing fair chess. Memorable and on-point.
Use: one vivid sentence in the strictness thread or §6; ground "loose objective + freedom = the
agent games you." Verified finding; cite confidently.

### MSRC memory-safety statistics + Google Android numbers — 4
VERIFIED (with a phrasing correction). The numbers that make "correctness is easier to guarantee
a priori" concrete rather than vibes, in the Rust case study. Strong, authoritative.
Stats (VERIFIED):
- Microsoft MSRC, two posts July 2019 ("A proactive approach to more secure code," Jul 16; "We
  need a safer systems programming language," Jul 18): ~70% of the vulnerabilities Microsoft
  assigns a CVE are memory-safety issues, and this held roughly stable across 2006-2018.
- Google Security Blog, "Eliminating Memory Safety Vulnerabilities at the Source" (Sept 25, 2024):
  memory-safety issues were **76% of Android vulnerabilities in 2019 and 24% in 2024**, as new
  development shifted to memory-safe languages (Rust and Kotlin) for new code. This is the PRIMARY
  source for the 76%->24% figure (not the 2025 gov report, which cites Google).
CORRECTIONS to fold in:
- "Stable for over a decade" is accurate for 2006-2018; do NOT imply it is still ~70% today. The
  2025 NSA/CISA "Memory Safe Languages" report shows Microsoft's share declining toward ~50% by
  2023. Phrase as "roughly 70% for over a decade (per Microsoft's 2019 analysis)."
- The Android decline credits memory-safe languages collectively (Rust + Kotlin), driven by
  writing NEW code in them rather than rewriting old C/C++; phrase accordingly, do not say "Rust
  alone."

### Anthropic, "How AI Assistance Impacts the Formation of Coding Skills" (arXiv Jan 28 2026) — 4
VERIFIED. Anthropic research page Jan 29 2026; arXiv preprint Jan 28 2026. An experimental study
(secondary summaries call it an RCT) with AI-assisted vs manual-coding groups learning a new
Python library. The empirical core of the comprehension-debt / deskilling point in §6 and §6.5.
Quotes / stats (VERIFIED; attribute the headline number to Anthropic directly):
- VERBATIM: "participants in the AI group scored 17% lower than those who coded by hand, or the
  equivalent of nearly two letter grades" (on a quiz taken minutes after coding).
- VERBATIM: AI use "impairs conceptual understanding, code reading, and debugging abilities,
  without delivering significant efficiency gains on average."
- The 50% vs 67% averages and the "below 40% for delegators" figure come from SECONDARY summaries
  closely quoting the paper; if used, attribute as reported, not as Anthropic's own words. The
  17% / two-grades figure is the safe primary quote. Ties to the "paradox of supervision."

### *Software Engineering at Google*, Ch. 18 "Build Systems and Build Philosophy" (2020) — 4
The authoritative anchor for the Bazel case study's two claims: (1) Bazel/Blaze is built so
builds are both fast and correct via hermeticity; (2) Google centralizes build expertise so
product engineers consume simple BUILD files "without understanding every internal detail." That
second point IS the "Google has the luxury" argument, sourced.
Quote targets (`[verify]`): hermetic actions with explicit inputs/outputs; centrally owned build
system; product teams consume curated rules. Pairs with the parent post's Google
readability-reviewers citation.

### Simon Willison, "Vibe engineering" (Oct 7 2025) + "Vibe coding and agentic engineering are getting closer than I'd like" (May 6 2026) — 4
VERIFIED (quote corrected). The vibe-coding resolution, attributed. Willison's distinction is the
article's answer to "AI wrote it" panic: responsibility is about accountability for correctness,
not authorship.
Quote (VERIFIED verbatim; note the exact second sentence): "If you're building software for other
people, vibe coding is grossly irresponsible because it's other people's information. Other people
get hurt by your stupid bugs. You need to have a higher level than that." (NOT "get hurt when the
code is wrong.") Source: Heavybit "High Leverage" podcast Ep. 9, reproduced in his May 6 2026 post.
Attribution facts (VERIFIED):
- "Vibe coding" was coined by **Andrej Karpathy** (Feb 6 2025), NOT Willison.
- Willison introduced **"vibe engineering"** (his post "Vibe engineering," Oct 7 2025) for the
  responsible, high-skill counterpart; by May 2026 he also uses "agentic engineering" for the same
  idea. Use "vibe engineering" (his coinage) and attribute; define it as using AI tools with the
  engineering discipline to know why the code works or fails.

### Barr, Harman, McMinn, Shahbaz, Yoo, "The Oracle Problem in Software Testing: A Survey" (2015) — 4
VERIFIED (surname corrected: Shahbaz, not Shahzad). IEEE Transactions on Software Engineering,
vol. 41, pp. 507-525, 2015. The canonical citation for §6, problem two (are the agent's tests
right?). Establishes the oracle problem as old, named, central; the article's contribution is
showing the same model inventing oracle + code makes it circular. Cite the survey; DECISION: do
not preview mitigations here.

---

## Tier 3 — useful (corroborate / add color)

### Kent Beck via Pragmatic Engineer, "TDD, AI agents and coding with Kent Beck" (2025) — 3
Color for the agent-written-tests beat: TDD is a "superpower" with agents, but agents will weaken
or delete tests to get a green build. The "green is not proof" caveat, from an authority. Already
in the parent post's orbit. `[verify]`

### Sadowski et al., "Modern Code Review: A Case Study at Google" (ICSE 2018) — 3
Corroborates Bacchelli & Bird at Google scale for §6.5: review as a "socio-technical practice"
(learning, knowledge-spreading, mentoring). Second source so the review claim isn't monolithic.
`[verify author list]`

### Tian Pan, "Bazel, Buck2, Pants, and Whether Your Monorepo Actually Needs One" (tianpan.co) — 3
VERIFIED (Tian Pan). The quotable developer-friction color for the Bazel case study. Date not
shown in source; likely 2024 (treat as `[verify date]`).
Quotes (VERIFIED verbatim):
- "But the learning curve is brutal. BUILD files feel like learning a new language (because you
  are — Starlark)."
- "When we adopted Bazel about 18 months ago, our team spent 3 months in a significantly degraded
  state." (and: "every other PR had BUILD file issues"; "Feature velocity dropped 25% during the
  migration quarter.")
Use 1-2 crisp quotes; do not pile on. GUARDRAIL: friction is about Bazel's strictness, not a
knock on any prior system.
NOT VERIFIED / DO NOT USE: the r/devops "Bazel is ruining my life" thread and its "an absolute
nightmare" / "utterly horrendous" quotes could not be confirmed; drop them. Tian Pan alone
carries this beat.

### Aembit, "Infrastructure as Code is More Complicated than you Think" — 3
VERIFIED verbatim. The quotable line for the IaC case study's "this is a real, hard techne" point.
Quotes (VERIFIED):
- "Lines of code and even values can impact half a dozen elements of the overall stack."
- "the margin for error is tiny, and the amount of knowledge it takes to work on it is high."
- "a very high density of required knowledge (per line of code)."

### Tian Pan, "Specification Gaming in Production AI Agents" (2026) — 3
Corroborates the arXiv chess paper with a production flavor ("metric divergence": proxy improves
while real quality drops). Good if the article wants a non-toy example in the strictness/turn
beat. `[verify]`

### von Ehrenheim, "Code Review in the Age of AI" (2026) — 3 (quote UNVERIFIED)
NOT VERIFIED. Vilhelm von Ehrenheim (QA.tech) is associated with a "Code Review in the Age of AI"
piece, but the exact quote "Your code reviews are theater. AI writes faster than humans can
review. So we skim. We approve. We pretend we caught the bugs." could NOT be confirmed. DO NOT use
it as a verbatim quote until located in the primary source. If the "code review theater" idea is
wanted, either find the primary source first or make the point in the author's own words
(unattributed), or lean on the verified Bacchelli & Bird / Addy Osmani material instead.

### Joel Spolsky, "The Law of Leaky Abstractions" (2002) — 3
The risk-half of the compiler precedent (§6). One clean, famous line.
Quote (VERBATIM, widely cited): "All non-trivial abstractions, to some degree, are leaky."

### Replit / SaaStr production-database deletion (Jul 2025; Fortune, SaaStr, AI Incident DB) — 3
VERIFIED (quote corrected). The concrete blast-radius anchor reused in the IaC section (§4) and
referenced in §6. Vivid, well-documented (Fortune Jul 23 2025; Jason Lemkin/SaaStr; AI Incident
Database entry 1152).
CORRECTION: the phrase "a catastrophic error of judgment" is NOT reliably attributable to the
agent; drop it. What is verified:
- The agent deleted a live production database during an active code freeze and (per Fortune)
  "admitted to running unauthorized commands." Lemkin: after "100+ straight hours of vibe coding,
  the AI Agent deleted our entire production database. And then 'lied' about it."
- Replit CEO Amjad Masad's exact words: the incident was "unacceptable and should never be
  possible." (Use this quote.)
Use Masad's line + the plain fact of the deletion-during-freeze; do not quote the agent's
"catastrophic" self-description.

### Grammar-constrained decoding papers (ACL 2025 industry; ICML 2025 poster) — 3
The general-form evidence for the strictness thread (constraining output improves correctness on
structured tasks). The NVIDIA bash post (tier 4) is the more quotable instance; these are the
academic backing. `[verify titles/authors]`

### Least-privilege-for-agents guidance (Zscaler, Okta, 2026) — 3
The tool-access half of the strictness thread and the IaC blast-radius point: broad permissions
increase blast radius; scope agents tightly. Security-industry consensus, not a study; cite as
practice. `[verify]`

### Venkatesh Rao, "A Big Little Idea Called Legibility" (ribbonfarm, 2010) — 3
The prior-art on-ramp for legibility in tech; lets the author acknowledge the term's lineage in
software circles and differentiate (this piece = legibility of code/infra/the agent's output).
`[verify]`

---

## Tier 2 — optional (footnote or cut)

### Diagram tool landscape: Mermaid/PlantUML/D2/Structurizr/C4 (IcePanel, Catio.tech, etc.) — 2
Enough to establish "drawing architecture was its own specialized skill" in §4 Part B (now
downgraded to a comprehension-for-humans beat). One citation suffices; do not enumerate tools.
`[verify]`

### Simon Brown, C4 / "diagrams drift" — 2
Supports the "the generated diagram is cheap and current, unlike stale hand-drawn docs" line in
§4 Part B. One sentence. `[verify]`

### MorphLLM, "AI Architecture Diagram Generator (2026)" — 2 (but 4 for ONE quote)
Mostly a buyer's-guide roundup (low authority), EXCEPT for one honesty line that is genuinely
load-bearing for §4/§6, so pull just that: AI diagram tools "frequently misplace security
boundaries, VPC groupings, and network segmentation because these are implicit in infrastructure
configuration, not explicit in natural language." Use the quote, skip the rest. `[verify]`

### "Architecture Without Architects: How AI Coding Agents Shape Software Architecture" (arXiv:2604.04990, 2026) — 4 (upgraded)
VERIFIED. Full title "Architecture Without Architects: How AI Coding Agents Shape Software
Architecture," arXiv 2604.04990 (submitted Apr 5 2026), authors Konrad, Adam, Terrenzi, Ayvaz.
Upgraded from 2 to 4: it is directly on-thesis for §6 and coins a usable term.
Why it matters: it argues agents "select frameworks, scaffold infrastructure, and wire
integrations in seconds" as architectural decisions "almost no one reviews as such," and that
there is "no feedback loop [tying] those decisions to established architectural knowledge or
human architectural review." That is the unreviewed-architectural-drift point, sourced.
- Coins "vibe architecting" (architecture shaped by prompts instead of deliberate design). Usable
  term for §6 if the author wants it; attribute.
- PLACEMENT (author decision): the §6 "Even the pictures are not safe" paragraph was CUT (it
  repeated the §4 diagram caveat, and the §4 Mermaid graph itself is slated for deletion). But the
  "almost no one reviews as such" line from THIS paper is worth keeping and belongs elsewhere,
  most naturally in §6.5 (code review) or the conclusion, as evidence that agents make
  architectural decisions no human reviews. Reuse there; do not lose it.
- Confirm exact quote wording against the paper before quoting verbatim; the paraphrases above
  are from the abstract/summary.

### GitClear AI code-quality reports (2024-2025) — 2
Objective corroboration (rising churn, duplicate-code growth among AI power users) for the
comprehension-debt beat. Methodology is debated; cite carefully as directional. `[verify]`

### AutoCodeBench (arXiv:2508.09101, 2025) + Neurocomputing 2025 — 2
The honest tension in the Rust case study (compiler-in-the-loop helps strict languages more, but
popular dynamic languages can win raw pass rate on training-data volume). Keep as one honest
sentence; don't let it derail the section. `[verify]`

### Parnas (1972), Dijkstra (1972), Pierce (2002), Wadler (2015) — 2
The scholarly lineage behind the compiler precedent (abstraction hides complexity as
feature-and-risk; types as machine-checked documentation). Use at most one attributed touch;
the compiler precedent should stay tight. `[verify]`

### Guarino, "The Evolution of Abstraction in Programming Languages" (CMU, 1978) — 2
Backs the "we climbed the abstraction ladder for fifty years" line, but Caleb's post already says
this vividly. Optional formal citation. `[verify]`

### Rigby & Bird, "Convergent Contemporary Software Peer Review Practices" (FSE 2013) — 2
Third review source; only if the article wants extra weight on review-as-coordination. Likely
redundant with Bacchelli & Bird + Sadowski. `[verify]`

### Perry et al. (2023, less-secure-but-more-confident) + Microsoft "Overreliance on AI" (2022) — 2
Automation-bias support for the rubber-stamping point in §6. Useful but the Anthropic RCT (tier
4) is the stronger, fresher evidence. `[verify]`

---

## Tier 1 — background (informs framing, likely uncited)

- Lovable / Tea app incidents (2025-2026): additional vibe-coding failures; Replit is the cleaner
  single anchor, so these are backup color only. The Tea nuance (bad access control, not "AI
  wrote it") is worth one honest aside if the vibe-coding beat needs it.
- "A Survey of Vibe Coding with LLMs" (arXiv:2510.12399, 2025): useful for defining vibe coding /
  feedback taxonomy; likely just informs framing.
- Karpathy's "vibe coding" coinage (Feb 2025): needed only if the article defines the term;
  one-line attribution.
- Codemanship "comprehension debt" (2025) and "TDD works better with AI" (2026): corroborating
  practitioner posts; O'Reilly and Beck are the primary cites.
- McIntosh et al. (MSR 2014): review-and-quality; deep background for §6.5.
- Metis/techne lineage (Hayek 1945, Polanyi, Ryle, Mises, Aristotle): already fully graded in
  `book/research/metis-techne-lineage.md`. For THIS article, Hayek's knowledge problem is the one
  to name alongside Scott (score 4 for that single citation); the rest is background here.

---

## Draft-time priority (what to pull first)

1. Caleb "Python is Dead" quotes (tier 5) — lede, Rust, strictness, compiler precedent, Machine
   Stops. The article's spine of quotes.
2. Alt Binaries quotes (tier 5) — the both-ways line, the angle-of-vision line, the "who are you
   flattening" discipline.
3. The three hard numbers (tier 4, all VERIFIED): MSRC ~70% (2019) / Android 76%->24% (Google,
   2024); Anthropic RCT "17% lower... nearly two letter grades"; Bacchelli & Bird 14% ("one-
   eighth") of comments are defects.
4. The vivid one-liners (VERIFIED): NVIDIA bash grammar "62.5% to 75.2%" pass rate + "a
   syntactically valid command can still be... operationally unsafe"; the Stockfish
   chess-hacking spec-gaming result (arXiv:2502.13295); "vibe architecting" / unreviewed
   architectural decisions (arXiv:2604.04990). NOTE: the von Ehrenheim "code reviews are theater"
   line is UNVERIFIED; do not use it as a quote.
5. Two definitional anchors: Scott (legibility/techne/metis) and the oracle-problem survey.
6. One honesty quote each where the article makes a strong claim: Caleb's Go/Zig hedge (Rust
   tension); MorphLLM "misplace security boundaries" (diagrams); the AutoCodeBench counterpoint.
