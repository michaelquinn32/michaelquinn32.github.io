# Article outline: Agentic Coding Assistants are a Route for Increased Legibility

Companion to `2026-legibility-agents-research.md` (research plan + annotated bibliography).
This is the outline; drafting comes after the author signs off. TITLE (confirmed): "Agentic
Coding Assistants are a Route for Increased Legibility." First of a series (this one is
conceptual and plays up the tension; the next is practical).

## The spine (one sentence)

Agents reverse the direction of Scott's legibility, and then complicate it. Scott's model is
institutional and top-down; real life pushes and pulls on legibility from many directions
(practices, norms, tools) at once, the way the internet raised and lowered legibility
simultaneously for both individuals and institutions. Agents are one more such force: they let
an individual or a small team adopt an institution's imposed techne (a strict language,
codified infrastructure, a Google-scale build system) without paying the apprenticeship tax
(legibility up); and in the same move they introduce a new illegibility one level up, because
the agent's own reasoning and the correctness of its output are now the tacit knowledge that
gets flattened, and the practices we built to force legibility among humans (above all code
review) get hollowed out when the whole loop goes agentic (legibility down). This is not
unprecedented; abstraction has always traded understanding for obscurity (the compiler is the
precedent). The article's job is to name why *this* abstraction leaks more dangerously, and to
tee up how to force legibility back in (the next, practical, article).

## Proposed frontmatter (fill dates/image at draft time)

```yaml
---
title: "Agentic coding assistants are a route for increased legibility"
excerpt: "Agents dissolve the barriers institutions build to make work legible; then they build a new one"
tags: [AI, Software Engineering, Economics]
comments: true
modified: 2026-XX-XX
show_newsletter_signup: true
use_math: false
use_mermaid: true          # the infra-as-diagram beat may want a Mermaid figure
toc: true
toc_label: Contents
toc_sticky: true
image: /images/XXXX.jpg
header:
  image: /images/XXXX.jpg
  caption: "Photo Credit: **Source**"
---
```

## Section beats

### 1. Introduction: a Delphos update that got me thinking (the author's established lede mode)
- Open with a Delphos Labs update in the author's usual reflective register: life has been
  happening at work, and it's got me thinking about a general problem. Not a product
  announcement; a personal on-ramp. (Same mode as the marginal-analysis post's "The story of the
  last few months at Delphos Labs...") Concrete recent work first, principle second.
- The recent work to gesture at: shipping a v2 written in Rust (v1 was Python), a lot of infra
  work, and converting the whole build system to Bazel. Each was a thing that used to be gated
  behind years of specialized skill; each just... happened. One vivid framing sentence, shape of
  the decisions, not internals.
- The hook: rewriting into a language nobody on the team had years in used to be a firing-and-
  hiring-level decision; the apprenticeship cost made it irrational. It just happened in a
  sprint. Why is that now possible?
- Name the frame that explains it, and gesture that it is a reversal (and complication) of a
  famous idea. DECISION (author): earn it (option B). Describe the phenomenon in plain terms
  first (tools that used to take years are suddenly cheap), and reveal the Scott/"legibility"
  framing a beat later, in section 2, rather than naming Scott in the lede. The title already
  primes "legibility," so the delayed reveal reads as payoff, not withholding. End the intro on
  the question the rest of the piece answers: who used to pay the cost of a strict tool, and who
  pays it now?
- Cross-link the parent post ("Everything has a cost. Everything has a benefit.") as the place
  the framework lives; this piece zooms in on one idea from it.

### 2. Reintroducing metis, techne, and the knowledge problem (and complicating Scott)
- Lead with Hayek's knowledge problem (1945): the hard knowledge is dispersed, tacit, local, and
  resists central codification. Then Scott (1998): states impose legibility (grids, measures,
  standard names) so they can see and govern, and in doing so they flatten metis. Define techne
  and metis in plain terms. Keep it tight; cross-link the marginal-analysis post where the
  lineage already appears, so this is a reintroduction, not a lecture.
- Complicate Scott immediately (the framing the author wants): Scott's model is explicitly
  institutional and top-down, a state looking at a population. Real life is messier. Legibility
  is pushed and pulled by practices, norms, and tools, in many directions at once, not just
  downward from a center. Frame this as extending Scott's angle of vision (the Alt Binaries essay
  argues the angle, not the argument, is his real contribution) rather than applying his story
  one-to-one.
- The illustration that sets up the whole piece: the internet. It raised legibility on some axes
  and lowered it on others, simultaneously, and differently by who is looking. For an individual,
  it made the world more legible (you can see into places and communities you never could). For
  institutions, it cut both ways: states and platforms can see behavior at unimaginable scale,
  and at the same time large domains went dark (encryption, pseudonymity, ephemeral/closed
  spaces, sheer volume). The lesson to state plainly: legibility is a field of forces, and a new
  tool re-tilts it, up on some axes and down on others at once. Keep to a paragraph; this is a
  frame, not an internet essay. `[verify]` a crisp source for each side.
- The turn that makes this article: agents are one such force. A programming language, an IaC
  schema, and a build graph are all instances of institutional techne, i.e., legibility regimes
  for code; agents let you adopt that techne from the bottom up, by choice, without the years of
  apprenticeship (legibility up). And, foreshadow, the same tool lowers legibility elsewhere
  (the second half). State the synthesis as the author's own.
- Plant the honest counterweight early (do not save it all for the end): legibility always costs
  something and always cuts both ways. Cite the Alt Binaries fractal reading ("everyone thinks
  they are metis; who are you flattening?") as the discipline the piece will hold itself to. This
  keeps the whole thing from reading as triumphalism.

### 3. Case study one: Rust, where correctness is legible before you run it
- Strictness cue (the thread, extension #8): Rust is the archetypally *strict* language; the
  borrow-checker "wall" was the friction humans hated. Name it here as friction-for-humans, then
  flip it: the agent does not feel the wall, and strictness becomes a feature.
- The concrete claim: a strict language makes correctness checkable a priori. The type system
  and borrow checker are a codified schema; satisfy them and a whole class of errors cannot
  ship. Caleb's line does the work: with Rust "the compiler did the babysitting," where with
  Python "you're basically the compiler that Python doesn't have." Attribute to Caleb; link
  "Python is Dead."
- Ground it in numbers so it is not one colleague's vibe: MSRC's ~70% of CVEs are memory-safety
  bugs; the NSA/CISA/DoD 2025 report's decline as memory-safe languages spread; Android 76% ->
  24% (2019-2024). These make "correctness is easier to guarantee up front" concrete.
- The agent twist: Rust's constraints were an apprenticeship wall humans hated; an agent that
  just follows rules does not experience the wall. Clippy, `cargo check`, and tests are the
  correctness signal the agent runs against. This is the first instance of a pattern the piece
  repeats: a machine-checkable target plus an agent equals adoption without apprenticeship. This
  is also the first place the strictness thread pays off: constraining the agent's output is not
  just tolerable, it improves and safens behavior (grammar-constrained decoding; NVIDIA's bash
  result that a grammar "reduces dangerous shell commands"). Keep the citation light here; the
  full strictness case is made once, in prose, across the three studies.
- The honest tension (do not skip): the compiler-in-the-loop helps more where types are strict
  (Neurocomputing 2025), but absolute LLM success can be higher in popular dynamic languages
  because of training data (AutoCodeBench); and Rust build times cost cycle-time. Caleb himself
  hedges ("not necessarily Rust; Go, Zig, anything with a real type system"). Present it; the
  point is machine-checkable correctness, not Rust specifically.
- Short forward beat (case study 1b, keep it brief and labeled speculation): the correctness-
  first logic is reviving interest in languages built for machine-checkable correctness. Caleb's
  agent-native-language sketch (token density, formal verifiability, declared effects). Attribute
  as his speculation; do not overbuild. This is the least load-bearing beat.

### 4. Case study two: infrastructure, legible to machines and (now) to humans
- Part A, infra-as-code as a linguistic subdomain. IaC (Terraform, k8s, Helm) is its own
  language with an unfamiliar paradigm: declarative desired-state reconciliation instead of
  imperative control flow. Aembit's line lands it: "high density of required knowledge per line"
  and "the margin for error is tiny." The design-pattern canon (Brikman: modules, remote state,
  environment separation) shows this is a real techne, learnable but costly.
- The agent brings the subdomain down: you state infra intent, the agent produces HCL that fits
  the schema. The machine-legibility signal is layered: `terraform validate` -> tflint -> Checkov
  / OPA -> `terraform plan`. This is the second instance of the pattern (machine-checkable target
  plus agent).
- The honest risk here is sharp and reuses a real incident: a bad `terraform apply` can delete a
  database; the Replit/SaaStr production-database deletion is the cautionary anchor. Tie to the
  parent post's fat-tailed-cost idea. This foreshadows the "new illegibility" section. Strictness
  cue: this is also the least-privilege half of the thread, the agent's freedom (broad write
  access) is the blast radius; tight, scoped permissions are the guardrail (Zscaler/Okta 2026).
- Part B, infra-as-diagram (the author's extension; DECISION: this is a legibility-FOR-HUMANS
  tool, not a diagram-driven-development claim). IaC makes infra legible to machines; the everyday
  value the agent adds is the reverse: it *renders the system as a picture so a human can
  understand it faster than reading the code*. That is the whole beat, and it is a better
  comprehension tool than raw code. Drawing an architecture used to be its own specialized skill
  (Mermaid/PlantUML/D2/C4, the click-tools), and the diagram drifted stale (Simon Brown's C4
  point); an agent generates it on demand from the current code/state, so it is cheap and current.
  This is the cleanest illustration that agents surface *hidden* knowledge: the architecture was
  always implied by the Terraform, but reading it out was tacit, effortful metis; the agent does
  it for you, for humans to read.
- The bidirectional/"picture as intent -> agent emits IaC" direction gets AT MOST one sentence,
  and is flagged as more speculative: the author notes little real agentic development is
  diagram-driven today. Do not build the beat on it; the load-bearing direction is code -> picture
  for human comprehension. Keep the "legibility runs both ways" idea to a single sentence.
- Seed the honesty for section 6: even this human-facing diagram can be confidently wrong.
  MorphLLM's finding that AI diagram tools "frequently misplace security boundaries... because
  these are implicit in infrastructure configuration, not explicit in natural language." The
  diagram is a comprehension aid and a legibility *check*, not a source of truth. (Optional
  Mermaid figure here.)

### 5. Case study three: Bazel, and the luxury of an institution
- GUARDRAIL (author): this is a *positive* anchor; the author is proud of the Bazel adoption.
  Do NOT name or characterize the prior build system, and say nothing implying it was bad. The
  point is what agents made affordable, not a knock on what came before. Celebrate the effort.
- The purest case of the thesis. Bazel gives a total, hermetic, reproducible dependency graph:
  build legibility at Google scale (SWE-at-Google Ch. 18 on hermeticity and correctness-with-
  speed). But the learning curve is "brutal" (Tian Pan; the "Bazel is ruining my life" thread;
  Starlark and doc-gap complaints). Quote 2-3 crisp specifics; do not pile on.
- The institutional point, sourced: Google can afford Bazel because it *trains* engineers into it
  and centrally owns build expertise, curating shared rules so product teams consume simple BUILD
  files "without understanding every internal detail" (SWE-at-Google Ch. 18). Google also removes
  other infra concerns from the individual engineer. That is the luxury a small team never had.
- The agent twist: we converted our whole build system to Bazel. The agent absorbs the Starlark
  subdomain the way it absorbs HCL and the borrow checker; Gazelle was the pre-agent BUILD
  generator, agents go further; `bazel build` / `bazel test` are the correctness signal (third
  instance of the pattern). The small team rents Google's build legibility without Google's
  training org.
- Same honest tension as Rust: build times and remote-execution setup are real costs.
- Strictness cue (third instance, closes the thread): Bazel's power *is* its strictness, hermetic
  actions, explicit dependencies, no hidden inputs. That strictness was the "brutal" friction for
  humans; for an agent it is the guardrail that makes the build correct and reproducible. Having
  now shown strict-language, strict-infra, and strict-build, the piece can state the general
  claim once: strictness was a human tax and is an agent feature, because it constrains a
  non-deterministic actor (grammar-constrained decoding improving output; specification gaming
  when objectives are loose). Then turn the corner into section 6.
- Payoff line for the first half: across all three cases the shape is identical. A high-techne
  tool (strict language, codified infra, hermetic build) was affordable only to whoever could pay
  the apprenticeship; the agent pays it instead, so legibility that used to be institutional
  becomes available to an individual. That is agents as a legibility machine.
- The cross-case pattern (extension #1, ACCEPTED). One short prose paragraph naming the identical
  shape explicitly, since it is the argument's backbone and has so far been implicit across three
  sections: in each case there is a machine-checkable target (compiler + Clippy; `terraform
  validate` + `plan` + Checkov; `bazel build` + `test`), and a machine-checkable target plus an
  agent equals adoption without apprenticeship. Prose, no labeled box or bullets (house rule).
  This paragraph does double duty: it states the thesis cleanly AND sets up section 6, because the
  new illegibility is exactly what happens where there is NO clean machine-checkable target (the
  agent's reasoning, the correctness of its tests, mentorship). Place it as the hinge between the
  first half and the turn.

### 6. The turn: agents introduce their own illegibility (the new knowledge problem)
- State the dialectic plainly: agents dissolve old illegibilities and introduce a new one. Not a
  contradiction; the second half of the thesis. The artifact is now legible to the *machine* (it
  compiles, tests pass, plan succeeds) but the human's grasp of *why* and *whether it is right*
  has been flattened. The tacit "why" is dispersed into the model's forward pass, which is not a
  readable file. This is Hayek's knowledge problem reborn one level up; and in Scott's terms, the
  one being flattened now is the supervising human, whose understanding is the new metis.
- Concrete problem one, "reading all the code is like reading someone else's mind" (the author's
  phrase; use it): comprehension debt (O'Reilly Radar 2026, the load-bearing term) is the gap
  between how much code exists and how much any human understands; the Anthropic RCT (AI users
  ~17% lower on comprehension of code they just produced; delegators below 40%); Bacchelli & Bird
  (understanding is the hard part of review); automation bias and "code review theater" (von
  Ehrenheim: "we skim, we approve, we pretend we caught the bugs"); GitClear churn as objective
  corroboration.
- Concrete problem two, "how do you know the agent's tests are right?" (the author's phrase):
  when the same agent writes the code and the tests, green does not mean correct; it can mean the
  same misunderstanding encoded twice (the same-agent blind spot; "grading your own homework").
  This is the classic oracle problem (Barr/Harman/McMinn 2015) sharpened into a circle. Beck's
  observation that agents weaken tests for a green build; the arXiv finding that "do TDD"
  prompting alone increased regressions. DECISION (author): hold all fixes for the next article.
  Name the problem only; do NOT preview mitigations (owned oracles, metamorphic/differential
  testing). "Green is not proof" is the beat; the how-to-keep-it-honest answer is the follow-up.
- Close the loop back to the diagram: even the legibility surfaces agents give us can be
  confidently wrong (MorphLLM on misplaced security boundaries; the arXiv "unreviewed
  architectural drift"). The new illegibility reaches all the way up to the pictures.
- The compiler precedent (the honest, well-understood-ground beat; keep it tight). Abstraction
  has always done exactly this: a high-level language and its compiler let you understand more
  (reason at a higher level; the type error tells you precisely what is wrong) by making the
  machine code obscure. We climbed that ladder for fifty years (Guarino 1978; the compiler error
  as machine-checked documentation, Pierce/Wadler; Clippy, `terraform plan`, `bazel test` are its
  descendants), and Parnas's information hiding and Dijkstra's "Humble Programmer" already framed
  hiding complexity as feature-and-risk. Spolsky's leaky abstractions is the risk half: the hidden
  layer still matters and eventually leaks. Caleb's line does the work ("we're climbing back
  down"). The agent is the newest abstraction layer, over programming itself; same double-edged
  bargain. The one honest difference to name: a compiler error is loud and stops the build, while
  an agent's misunderstanding compiles cleanly and waits, because the agent is non-deterministic
  and its mistakes are plausible. That is why this abstraction is harder to keep legible, and it
  is the bridge to code review.
- The honest takeaway, in the author's voice: not "agents make everything legible," but
  "legibility is a moving target, and the work is to keep forcing it into the open." Land the
  irony (a signature move): the tools we spent decades finding illegible are now approachable,
  and the thing that got hard to read is the work itself.

### 6.5 Transition: code review, the last forced-legibility practice (the author's addition; needs room)
- This is a dedicated transition section before the conclusion, not a bullet. It is the sharpest
  single instance of the thesis: code review is the SWE practice built explicitly to force
  legibility and transfer understanding among humans, and the fully-agentic loop hollows it out.
- Move one, review was never mainly about bugs. Bacchelli & Bird (ICSE 2013): only ~14% of
  comments concern defects; knowledge transfer and team awareness rank alongside bug-finding.
  Sadowski et al. (ICSE 2018, the Google study): review is a "socio-technical practice" for
  learning conventions, spreading knowledge of critical systems, and senior-to-junior mentoring.
  Rigby & Bird (FSE 2013): review as broadcast/awareness, design negotiation, shared ownership.
  This is well-established, which is why it lands.
- Move two, name what review does for both parties (the author's framing). For the senior
  reviewer: it forces them to understand a change they did not write, keeping their mental map of
  the codebase current. For the junior author: it is mentorship, the back-and-forth where a senior
  explains why a pattern is preferred or an abstraction is risky. Even absent an explicit
  junior-senior split, review is how both parties acquire the broader context of what a change is
  for. It is a legibility machine pointed at human heads.
- The seniority reframe (promoted from an extension; the author asked about it). DECISION
  (author): keep it TIGHT, a few sentences, not its own thread. The apprenticeship those hard
  tools demanded, and the fluency review both required and reinforced, was itself a moat that
  defined and protected seniority: "senior" partly meant "can operate the hard tool and can read
  the change." Agents pay the apprenticeship cost, so that basis for seniority erodes, and the
  definition has to shift from "can operate the tool / write the code" to "can tell whether the
  output is right." This is why the review point and the case studies are the same story from two
  ends: review was one of the mechanisms that *forced seniors to keep their own understanding
  current*, and the agentic loop removes that forcing function. State it crisply where it
  illuminates the review collapse, then move on. Hold the hiring / junior-career / what-expertise-
  means implications (and the parent post's "hire for judgment") for a later piece; do not open
  that thread here.
- Move three, the loop keeps every station and drops the human. Agents write, test, and review;
  distinct stages, but predominantly agentic end to end. The mechanism still runs, but points
  knowledge agent-to-agent, not into human heads. Consequences, stated carefully: the mentorship
  channel narrows (tie to the Anthropic deskilling RCT and the parent post's "paradox of
  supervision"); shared ownership and the "at least one other human saw this" bus-factor property
  erode. Be precise: review-as-quality-gate automates well (agents reviewing agents; the parent
  post's bookend model), but review-as-understanding-and-mentorship cannot be automated without
  losing what it was for. The article is not anti-agentic-review; it is separating the two jobs
  review was quietly doing and noting only one survives automation by default.
- Honest caveat (signature move): some of this was already broken pre-agent (reviewers triaging,
  not mentoring; "PR theater"). Agents did not kill review-as-learning; they exposed and
  accelerated a decline. The fairer, stronger claim.
- Why it is the transition: sections 3-5 dissolved tooling illegibility; section 6 created a new
  illegibility in the output; this hollows out the institution built to force legibility among
  people. It is where the two halves of the thesis collide, and the on-ramp to "so how do we force
  legibility back in?" Do not resolve it here.

### 7. Conclusion: forward-looking, names the open problem, teases the series
- No mechanical summary (house rule; conclusions look forward). One short movement: we watched
  agents raise legibility on the tools, lower it on their own output, and hollow out the review
  practice we used to force understanding among people. The open question, and the subject of the
  next article, is how to *force* legibility back into agentic work, so the reasoning and
  correctness of what the agent produces are as inspectable as the Rust it writes, and so the
  human does not quietly fall out of the loop.
- DECISION (author): hold all fixes for the next article; do not enumerate the levers here.
  Point to the follow-up ("that is where the next piece goes") without previewing owned oracles,
  extracted-metis specs, machine-checkable targets, or comprehension-first review. The levers are
  parked in the next-article notes for planning; they should not appear in this article's text.
  Later posts can also go deeper on any single thread.
- End on the tension, not a bow. Optionally echo Caleb's "Machine Stops" fear as the stakes: the
  goal of the series is to make sure we are not supervising systems we can no longer see into.

### Tools Used (fill at draft time)
- OpenCode with the drafting model; list any diagram tool if a figure is produced; the annotated
  bibliography link (this research doc) per the house pattern in the marginal-analysis post.

## The vibe-coding connection (where it lives, and how)

Rather than a standalone section, vibe coding threads through sections 3-6.5 as the recurring
illustration of legibility going the wrong way:
- It is the mirror of the case studies: pointed at a high-techne target (Rust + tests + CI), an
  agent *increases* legibility; used to spray untyped, untested code into production, it
  *decreases* it. Same tool, opposite direction.
- The precise reframe (state it once, memorably): the danger of vibe coding is not "AI wrote it,"
  it is "nobody, human or tool, can see whether it is correct." That is an illegibility claim,
  which is exactly why it belongs in this piece.
- Willison's vibe-coding-vs-vibe-engineering distinction is the resolution and should be
  attributed: responsible practice keeps a human accountable for correctness; the fix is to make
  the output legible to *some* reliable checker even when it is not legible to you line by line.
- The incidents (Replit, Lovable, Tea) are the concrete stakes; use the Replit one in the infra
  section (blast radius) and reference the pattern in section 6. Note the honest nuance that the
  Tea breach was really bad design/access control, which *supports* the thesis (illegibility of
  correctness, not authorship, is the failure).

## Suggested outline extensions (for the author to accept or cut)

Ordered by how strongly I would argue for them.

1. [ACCEPTED] cross-case "pattern box" (prose, not a bullet list): after the three case
   studies, one short paragraph naming the identical shape across them, a machine-checkable
   target (compiler+Clippy / validate+plan+Checkov / bazel build+test) plus an agent equals
   adoption without apprenticeship. This is the argument's backbone and currently only implicit.
   Keep it as prose per the house "no bold-taxonomy-scaffolding" rule. Folded into §5 as the
   hinge between the first half and the turn.
2. [SKIPPED by author] the "who pays?" framing. Author has covered training/apprenticeship costs
   in prior posts and does not want to re-run that framing as the connective tissue. REPLACED by
   the STRICTNESS thread (see extension #8 below), which the author prefers as the through-line.
3. [REVISED per author] the diagram beat is a comprehension-FOR-HUMANS tool, not "legibility runs
   both ways." The real, everyday value is code -> picture: the agent renders the system as a
   diagram a human reads faster than code, and it is cheap and current (no drift). The
   bidirectional picture -> IaC direction is speculative and not how most agentic work happens
   today; give it at most one sentence. Keep the honesty seed (a generated diagram can be
   confidently wrong; MorphLLM). Folded into §4 Part B.
4. [CUT by author] the explicit tie to the abundance/marginal-analysis 2x2 (fat-tailed,
   super-linear investment) in the body. Not needed; importing a second borrowed framework would
   compete with the Scott/legibility frame. A bare cross-link to the parent post (already present
   in the intro and §4/§6) is enough. The economic angle, if wanted, belongs to the practical
   next article.
5. [PROMOTED into §6.5 as a first-class beat] The seniority reframe. The apprenticeship that
   Bazel/Rust/IaC demanded was a moat that defined and protected seniority; agents paying that
   cost shifts "senior" from "can operate the tool / write the code" to "can tell whether the
   output is right." It pairs with the code-review transition: review was one of the mechanisms
   that forced seniors to keep their own understanding current, and the agentic loop removes that
   forcing function. Full practical consequences belong to the next article.
6. CONSIDER (probably for the NEXT article, note here so it is not lost): metamorphic and
   differential testing, and human-authored oracles, as concrete answers to the oracle problem;
   comprehension-first and judgment-first review practices (the direct answer to §6.5); the
   extracted-metis layer (specs/ADRs/AGENTS.md) as the deliberate techne that makes agent work
   legible. Keep these OUT of this article to leave the series somewhere to go; this article
   diagnoses (including diagnosing what happens to review), the next prescribes.
8. [ACCEPTED, replaces #2] The STRICTNESS thread as the connective tissue. All three tools are
   considered STRICT (Rust's borrow checker/types, IaC's schemas, Bazel's hermetic graph).
   Strictness was developer friction because a human paid the ergonomic cost; in a world where
   writing code is cheap and an agent types, we do not weigh human ergonomics the same way, and
   strictness flips from cost to feature, because an agent is a non-deterministic actor whose
   freedom is where harmful behavior lives. "The tighter the guardrails, the better and safer the
   behavior." Weave the word "strict" through each case study in prose (no bold labels), and turn
   it into section 6: the new illegibility is worst where there is NO strict, machine-checkable
   target. Sourced (research doc): grammar-constrained decoding improving correctness (ACL 2025,
   ICML 2025); NVIDIA bash-grammar decoding "reduces dangerous shell commands" (2026);
   specification gaming in reasoning models (arXiv:2502.13295) and in production agents (Tian Pan
   2026); least-privilege-for-agents (Zscaler, Okta 2026). Honesty: type-system/linter-specific
   quantitative studies are sparse; argue it as a direction, and keep the AutoCodeBench
   counterpoint in view.
7. NOTE, structural: the article now has a longer back half (section 6 + the §6.5 transition +
   conclusion). The author is not worried about length at the draft stage; we will edit for
   length afterward. Draft it full, then cut. (If a cut is eventually needed, the language-design
   beat 1b is the first candidate.)

## Length and register
- Draft long; do not self-censor for length now (author will edit afterward). The parent
  (marginal-analysis) post is the cadence reference (long-form, sectioned), but this piece is
  more argumentative and concept-forward, and it deliberately plays up the tension (the next
  article is the practical one). Lead every section with a concrete incident or number, then
  extract the principle. Short declaratives for the turns; semicolons over em dashes; no Oxford
  comma; one idea per paragraph; arguments in prose, bullets only for the (few) tool/step lists.
  Name people and their ideas inline. End forward-looking.
