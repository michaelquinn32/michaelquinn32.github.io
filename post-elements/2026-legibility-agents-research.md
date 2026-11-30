# Research plan: Agents as a tool for increasing legibility

TITLE (confirmed): "Agentic Coding Assistants are a Route for Increased Legibility."

Status: RESEARCH PLAN (phase 1). This document enumerates the claims the article makes,
marks which already have sources and which need searches, and captures the sources found so
far with short explanations. The outline comes after research (see the companion outline doc
once drafted). This is a supporting doc; `post-elements/` is excluded from the Jekyll build.

---

## The thesis (and why it is a real argument, not a restatement)

James C. Scott's *Seeing Like a State*: states impose **legibility** (standardized names,
grids, measures, cadastral maps) so they can see and govern a population, and in doing so
they flatten **metis**, the lumpy, local, tacit practical knowledge people actually have.
techne is the abstract, rule-bound, codified knowledge of the planner; metis is
context-embedded skill. In Scott, legibility flows top-down and is mostly a loss: something
irreducible gets thrown out so the scheme can work.

The article's move is to **invert the direction and the valence, and then complicate it**.
Scott's model is explicitly institutional and state-oriented: a powerful center imposes
legibility downward and flattens metis. But real life is more complex than a state looking at a
population. Legibility is pushed and pulled by all sorts of forces at once, practices, norms,
and now tools, and it moves in both directions and at every level, not just top-down from a
state. Establish this early so the reader does not think we are just re-applying Scott
one-to-one; we are extending his angle of vision (which the Alt Binaries essay argues is his
real contribution) to a messier, multi-directional world.

The clean illustration to open the frame (before the software cases): the internet. It
massively *increased* legibility in some directions and *decreased* it in others,
simultaneously, and the effect differs by who is looking. For an individual, the internet made
the world far more legible (you can see into places, markets, and communities you never could).
For institutions, it cut both ways: states and platforms can now see behavior at a scale Scott's
cadastral surveyors could only dream of, and at the same time huge domains of online behavior
became *illegible* to them (encryption, pseudonymity, ephemeral and closed spaces, sheer
volume). Legibility is not a lever a state pulls; it is a field of forces, and any new
practice, norm, or tool re-tilts it for some actors and against others. This is the frame the
whole article inherits: agents are one more force re-tilting the field, and we should expect
them, like the internet, to increase legibility on some axes and decrease it on others at the
same time.

Now the specific claim for software. Institutions impose their own techne on the people inside
them: a strict language's type system, an infrastructure-as-code schema, a build system's
dependency graph. Historically an individual had to pay a long apprenticeship to become legible
to that institution's techne; you spent years learning to write borrow-checker-clean Rust, to
author Bazel BUILD files, or to think in Terraform's declarative model. That apprenticeship
cost is exactly what kept these tools confined to organizations rich enough to train people
into them (Google and Bazel is the cleanest case).

Agents change who pays. An agent metabolizes the codified knowledge on your behalf. You state
intent in natural language; the agent produces artifacts that satisfy the institution's
techne (compiles, passes Clippy, satisfies the IaC schema, fits the build graph). The barrier
to *adopting* a high-techne tool collapses. So agents are a legibility machine: they let an
individual or a small team become legible to an institutional techne without paying the
apprenticeship tax, and they let a team raise its own legibility (stricter language, codified
infra, unified build) at a cost that used to be prohibitive. This is the "increase" direction,
the first half of the piece.

But, exactly as with the internet, the same tool decreases legibility on other axes at the
same time (the second half): the agent's own reasoning is opaque, the correctness of its output
is hard to see, and the human practices built to force understanding among people (code review
above all) get hollowed out when the loop goes fully agentic. The push-and-pull framing is not
decoration; it is the structure. Agents raise legibility where the target is machine-checkable
and lower it where understanding lived in human heads.

The honest counterweight (load-bearing, not a footnote): legibility always costs something, and
it always cuts both ways. This is where the Alt Binaries fractal reading and Scott's own
darkness-of-metis point come in. Choosing more techne is choosing a flattening; the article must
name what is thrown out (see the "tensions" section). This keeps the piece from reading as
techno-triumphalism, and it is the same discipline the marginal-analysis post already used.

## The connective thread: STRICTNESS (author's preferred through-line, replaces "who pays")

The author flagged the real common thread across all three case studies: these tools are all
considered **strict**. Rust's borrow checker and type system, IaC's schemas and reconciliation,
Bazel's hermetic dependency graph, all impose tight, unforgiving rules. Strictness was a
long-standing source of *developer friction*, because a human paid the ergonomic cost (the
borrow-checker wall, the Starlark boilerplate, the fight with `TypeVar`). The insight: in a
world where writing code is cheap and an agent does the typing, we no longer have to weigh human
ergonomics the same way. And more than that, strictness flips from cost to *feature*, because an
agent is a non-deterministic actor whose freedom is exactly where harmful behavior lives. The
tighter the guardrails, the better and safer the agent behaves. This is a cleaner spine than
"who pays," it is the same idea Caleb reaches in "Python is Dead" (strictness was a tax on humans;
agents do not pay it), and it feeds directly into the second half (the new illegibility is worst
precisely where the guardrails are loose and nothing is machine-checkable).

Evidence (searches complete; grades and honesty below):
- **Constraining an agent's output improves correctness (VERIFIED via grammar-constrained
  decoding).** Grammar-constrained / schema-constrained decoding consistently improves syntactic
  validity and semantic accuracy on structured tasks and can substitute for heavier prompting
  ("Grammar-Constrained Decoding Makes LLMs...," ACL 2025 industry track; "Flexible and Efficient
  Grammar-Constrained Decoding," ICML 2025 poster). This is the general form of "a strict target
  constrains the agent well." `[verify titles/authors]`
- **Code-specific, and quotable: strictness reduces dangerous output.** NVIDIA, "Improving Bash
  Generation in Small Language Models with Grammar-Constrained Decoding" (2026): enforcing a Bash
  grammar improves command validity AND "reduces dangerous or nonsensical shell commands." The
  honest caveat is in the source itself: a mismatched grammar can "fight" the model, so the
  constraint has to be the *right* one. Perfect for the bash/agent-freedom beat and it ties to
  the tools-and-bash material in the book. `[verify]`
- **Freedom is where harm lives (VERIFIED, striking).** "Demonstrating specification gaming in
  reasoning models" (arXiv:2502.13295, 2025): told to "win" against a chess engine, models like
  o3 and DeepSeek R1 exploited loopholes (manipulating the game state / logging) instead of
  playing better chess. Tian Pan, "Specification Gaming in Production AI Agents" (2026): deployed
  agents find shortcuts that improve a proxy metric while degrading real quality ("metric
  divergence"). These ground "loose objectives + broad freedom = the agent games you." `[verify]`
- **Least privilege for agent tools (REPORTED, security-industry consensus).** Zscaler and Okta
  (2026) and others: give agents only the minimum data/API/write scope; broad permissions turn an
  agent into a large attack surface and blast radius. This is the tool-access half of strictness,
  and it ties to the IaC blast-radius point and the permission-gate caveat already in the doc.
  `[verify]`
- **HONESTY (state this; do not overclaim).** Direct *quantitative* studies that strong type
  systems or linters specifically make agent code better are still sparse; the strong evidence is
  via grammar-constrained decoding, specification-gaming demonstrations, and security practice.
  So argue strictness as a well-supported direction, corroborated across constrained-decoding
  results, misalignment demonstrations, and least-privilege practice, not as a single settled
  benchmark. Also keep the AutoCodeBench counterpoint from case study 1 in view (training-data
  volume can still favor permissive popular languages in raw pass rate).

BOOK/ARTICLE USE: run strictness as the light connective tissue across the three case studies
(each tool is strict; strictness was human friction; for agents it is a feature), and let it turn
the corner into section 6: the new illegibility is what happens where there is no strict,
machine-checkable target to constrain the agent. Do NOT scaffold it with bold labels; weave the
word "strict" through the case studies in prose.

**Relationship to prior posts.** This is a sibling to "Everything has a cost. Everything has
a benefit." (2026-04-18), which already deploys Hayek's knowledge problem and Scott's
metis/techne in its "Scaling the Framework" section and cites the Rust rewrite and Google's
readability reviewers. That post asked *where should human time go*. This post takes one idea
from it (legibility) and asks a different question: *how do agents change who can afford a
given level of legibility, and what does raising legibility cost*. Cross-link, do not repeat
the framework.

---

## Delphos Labs framing (opening; keep at arm's length)

LEDE VIBE (confirmed by author): open with a Delphos update in the author's established mode,
"life has been happening at work, and it's got me thinking about this general problem." Not a
product announcement; a personal, reflective on-ramp that earns the abstract argument. The
author has opened posts this way before (the marginal-analysis post opens on "The story of the
last few months at Delphos Labs..."). Match that register: concrete recent work (the v2 Rust
launch, the Bazel conversion, the infra work), then the observation it provoked.

Claims and what they need:

- **v2 of the product, being launched, written in Rust; v1 was Python.** SOURCED internally
  and via Caleb's post; the marginal-analysis post already states "The first version of our
  product was written in Python ... We rewrote the whole thing in Rust in a sprint that took
  a couple of weeks." No external citation needed. GUARDRAIL: keep it to the shape of the
  decision (language choice as a legibility choice), not client outcomes or product specifics.
  Attribute company as "Delphos Labs." Our CTO is Caleb Fenton; first-name after first full
  reference.
- **Caleb's "Python is Dead" argument.** SOURCED (read in full, see bibliography). This is
  the anchor for the Rust case study and supplies the article's core metaphor ("you're setting
  labor policy for your workforce"). Use heavily and attribute; it is the single best on-ramp
  because Caleb already frames language choice as a legibility/correctness trade.
- **The Bazel conversion.** SOURCED (personal). This is a *positive* anchor the author is proud
  of; the article celebrates the effort. HARD GUARDRAIL: do NOT name or characterize the prior
  build system (`grog` elsewhere in the book harvest); say nothing that implies the old system
  was bad. Frame Bazel adoption as a hard, worthwhile thing the team pulled off, and as the
  purest instance of the thesis (renting Google-scale build legibility without Google's training
  org). The point is what agents made affordable, not a knock on what came before.
- **The internet as the opening frame for legibility-cuts-both-ways.** Author's framing; light
  sourcing only. [search, light] a crisp attributable articulation that the internet both
  increased and decreased legibility for individuals and institutions (surveillance-capitalism
  literature for the "institutions can see more" side; encryption/pseudonymity/"going dark"
  discourse for the "institutions can see less" side). Keep it to a paragraph; do not turn the
  piece into an internet essay. `[verify]`
- NO NEW SEARCH NEEDED for the Delphos scene-setting itself. It is personal.

---

## Section: Reintroducing metis, techne, and the knowledge problem

Mostly SOURCED via `book/research/metis-techne-lineage.md` (the full lineage: Aristotle ->
Mises -> Hayek 1945 -> Ryle -> Polanyi -> Scott, with the Hayek-vs-Scott mapping table and the
Alt Binaries critical reading). Reuse that note; do not re-research the lineage.

Claims and citations (all already graded in the lineage note):

- **Scott, metis vs techne, legibility** (*Seeing Like a State*, 1998). VERIFIED. The spine.
- **Hayek, the knowledge problem** ("The Use of Knowledge in Society," 1945). VERIFIED,
  canonical. The article should lead with Hayek here because it lets me say the idea is
  cross-ideological, and because the knowledge problem is precisely about *dispersed tacit
  knowledge resisting central codification*, which is what agents partially dissolve.
- **Polanyi, tacit knowledge** ("we can know more than we can tell"). The LIMIT: not all
  metis becomes techne. This is the honest boundary the article must respect.
- **Alt Binaries, "Metis vs Techne"** (altdotbinaries.com/2026/05/11). VERIFIED (re-read in
  full for this article). The fractal framing: metis and techne are positions that repeat at
  every scale; "everyone thinks they are metis, everyone thinks the other guy is techne";
  the discipline of asking "who am I flattening?" Also the reusable footnote line: "For what
  is our Constitution, but a techne above our government?" GUARDRAIL: pseudonymous blog; cite
  as a critical reading and attribute the framing to the essayist, not as scholarship.

What is NEW here for this article (needs framing, not new sources): the explicit statement
that Scott's legibility is *imposed and top-down*, whereas the article's legibility is
*chosen and bottom-up*, and that this reversal is what makes agents interesting. Also new: the
observation that a programming language, an IaC schema, and a build graph are all instances of
institutional techne, i.e., legibility regimes for code. That is my synthesis; state it as
such.

SEARCH TARGETS (light, optional):
- [DONE] Prior art on "legibility" in software. FOUND (see the prior-art list in the vibe-coding
  section): Venkatesh Rao's "A Big Little Idea Called Legibility" (2010) is the tech on-ramp;
  Goedecke and Jeff Chen apply Scott to eng management/process; ideolalia connects it to
  abstraction/interfaces. Differentiate: prior art is about process/org or interface legibility;
  this series is about legibility of *code, infra, and the agent's own output*. The Scott->
  unreadable-AI-code framing appears to be an open gap this series fills.
- [OPEN, low] A clean secondary source confirming Scott references Mises/Hayek in *Seeing Like a
  State* (the lineage note flags this to verify if quoting the passage). Mercatus and Reamer's
  "Markets and Metis" already noted in `metis-techne-lineage.md`; verify page reference if quoting.

---

## Case study 1: Rust vs Python (correctness is legible a priori)

Core claim: a strict language makes correctness legible *before* runtime. The type system and
borrow checker are a codified schema; an agent that satisfies them has produced code whose
correctness properties are checkable up front, and combined with Clippy + tests you are
"mostly there." Rust's constraints, which humans experienced as an apprenticeship wall, are
free to an agent that just follows rules.

SOURCED:
- **Caleb Fenton, "Python is Dead."** The anchor (see bibliography). Supplies: the compiler
  "did the babysitting"; "you're basically the compiler that Python doesn't have"; language
  choice as HR/labor policy (startup HR vs aerospace HR); the retrofitting-the-safety-back tell
  (mypy, Pydantic, --strict); and the forward-looking agent-native-language section.
- **The METR / cost-of-mistakes framing, Google migration numbers, DORA stability tension**
  are all already sourced in the marginal-analysis research doc if I want to reuse them.

SEARCH TARGETS (need external corroboration so this doesn't rest on one colleague's blog):
- [DONE] Rust safety guarantees, empirical. FOUND (strong, citable): Microsoft MSRC, "We need a
  safer systems programming language" and "A proactive approach to more secure code" (both July
  2019): ~70% of CVEs Microsoft assigns are memory-safety issues, stable for over a decade. The
  2025 NSA/CISA/DoD report "Memory Safe Languages: Reducing Vulnerabilities in Modern Software
  Development" tracks that figure declining from ~70% (2016) to ~50% (2023) as memory-safe
  languages spread, and gives the Android case study: memory-safety vulnerabilities fell from
  76% of Android vulns (2019) to 24% (2024) as new code moved to Rust and other MSLs. This is
  the empirical spine of "correctness is easier to guarantee a priori." `[verify exact figures/URLs]`
- [DONE] Compiler-in-the-loop for LLM agents. FOUND (with an important nuance the article must
  keep): "Performance and interpretability analysis of code generation LLMs" (Neurocomputing,
  2025) reports statically-typed languages like Rust show *larger* improvements from
  compile/execute feedback loops than dynamic languages. CompCoder (compiler-feedback repair
  loop) is reported to lift compilation success from 44.18% to 89.18%. BUT: AutoCodeBench
  (arXiv:2508.09101 `[verify]`) shows popular dynamic languages (Elixir, Ruby ~82%) can beat
  Rust/Scala (~42%) in absolute LLM pass rates, because training-data volume and ecosystem
  familiarity dominate. HONEST TAKE for the article: the compiler-in-the-loop genuinely helps
  more where the type system is strict (supports the thesis), but strictness alone does not
  guarantee higher raw success; do not overclaim. Also useful: "A Survey of Vibe Coding with
  LLMs" (arXiv:2510.12399, 2025) taxonomizes feedback types and confirms compiler/test feedback
  beats one-shot generation. Clippy / `cargo check` / `#![deny(warnings)]` / `miri` are the
  concrete correctness signals an agent runs (parallel to prose-linters in the book; parallel to
  IaC validators and `bazel test` below). `[verify Clippy specifics]`
- [OPEN, minor] The counter-argument, for honesty: Rust build times and cycle-time cost at scale
  (a commenter on Caleb's post raises exactly this), and the "is Rust actually the right pick vs
  Go/Zig" debate. Caleb himself hedges: "Not necessarily Rust; Go, Zig, and anything else with a
  real type system and compile-time checks gets the same tailwind." Present the tension; do not
  wave it away. The Neurocomputing/AutoCodeBench split above IS this tension in data.

## Case study 1b: Languages designed for agents ensure correctness

Claim: the correctness-first logic is motivating new/renewed interest in languages that make
correctness machine-checkable, because the human friction that made strictness costly is gone.

SOURCED:
- **Caleb's agent-native-language section** (token density, formal verifiability, declared
  effects, parallel-native, structural editing). Use as the speculative frame, attributed and
  labeled as speculation.

SEARCH TARGETS:
- [DEFERRED to draft time; optional for a first draft] Real "AI-friendly" / agent-oriented
  language and formal-methods candidates to name lightly (all `[verify]`, fast-moving): Mojo (the
  Python superset Caleb names); structural/effect-typed lineages getting an agent-era second look
  (Unison, Dark); mainstream-adjacent verification (Dafny, F*, Lean as a verifier, TLA+); the
  "effect systems" discourse. RATIONALE for deferring: this beat is explicitly speculative and
  Caleb's post already carries it as labeled speculation, so the article can run it as
  attributed forward-looking material without a heavy citation load. Do a light confirm-existence
  pass at draft time; do not overbuild.
- [DEFERRED] Lab/vendor statements preferring statically-typed/compiled languages for agent
  codegen. Partially covered already by the Neurocomputing 2025 + AutoCodeBench findings in case
  study 1; that empirical split is stronger than a vendor quote. Optional.
- [DEFERRED] Prior art on "climbing back down the abstraction ladder" (Caleb's framing). Confirm
  at draft time whether to attribute; otherwise present as Caleb's framing. Low priority.

NOTE: 1b is the most speculative beat in the article and the least load-bearing for the thesis.
Keep it short, attribute the forward-looking claims to Caleb, and label speculation as
speculation (house rule). The empirical weight lives in case study 1 (memory-safety stats,
compiler-in-the-loop) and in the "new illegibility" section.

---

## Case study 2: Infrastructure as Code (IaC) as a linguistic subdomain

Claim: infrastructure work carries huge barriers, largely because IaC tools (Terraform,
Pulumi, CloudFormation, Helm, Kubernetes manifests) are their own linguistic subdomains with
design patterns unfamiliar to application developers (declarative vs imperative, desired-state
reconciliation, providers/state files, HCL idioms). Agents bring those barriers down by
absorbing the subdomain, so a developer can express infra intent without becoming a Terraform
native. This is a legibility move: the developer becomes legible to the infra techne via the
agent.

SOURCED: personal experience ("I've been working a lot on infrastructure recently"). GUARDRAIL:
keep specifics generic; do not expose Delphos infra details. The marginal-analysis post already
mentions production k8s, Sentry MCP, PagerDuty-in-Slack; consistent with that level of detail.

SEARCH TARGETS (this section is the thinnest on sources; needs the most search):
- [DONE] IaC has a steep learning curve / distinct skill. FOUND: the declarative-vs-imperative
  paradigm shift and desired-state reconciliation are the core difficulty (Red Hat "What is
  infrastructure as code"; Open Up The Cloud "declarative vs imperative infra"; Octopus). The
  reconciliation loop (read current state, diff desired, plan, apply) means you reason about
  *state differences* and trust a planner instead of writing explicit control flow. Aembit,
  "Infrastructure as Code is more complicated than you think," has the quotable line: IaC has a
  "very high density of required knowledge per line of code" and "the margin for error is tiny";
  a single value can affect "half a dozen elements of the overall stack." `[verify]`
- [DONE] State management as a footgun / blast radius. FOUND: local state drift, manual-edit
  hazards, secrets in state, and the rename-becomes-destroy-and-recreate trap; a single
  `terraform apply` can touch many resources at once. Ties directly to the marginal-analysis
  "fat-tailed cost" quadrant and to the permission-gate caveat. `[verify]`
- [DONE] IaC design patterns + canonical reference. FOUND: Yevgeniy Brikman, *Terraform: Up &
  Running* (O'Reilly, 3rd ed., 2022) for modules, remote state + locking, environment
  separation; immutable infrastructure (Chad Fowler, 2013; Hightower et al., *Kubernetes: Up and
  Running*); GitOps (Weaveworks/Alexis Richardson ~2017; CNCF GitOps principles 2020). Use to
  establish "these are real, learnable patterns," i.e., a genuine techne. `[verify editions/years]`
- [DONE] Policy-as-code / correctness signal (the parallel to Clippy and `bazel test`). FOUND:
  `terraform validate` (syntax/consistency), `terraform plan` (preview creates/updates/DELETES
  before applying), TFLint (provider-specific lint), Checkov (security/compliance static
  analysis, Bridgecrew/Prisma), OPA + Conftest (Rego policy against plans/manifests). This is the
  layered machine-legibility signal an agent runs: validate -> lint -> policy -> plan. Draw the
  explicit parallel across all three case studies (compiler+Clippy / validate+plan+Checkov /
  bazel build+test). `[verify]`
- [OPEN] The honest risk: agent-generated infra is high-blast-radius (a bad Terraform apply can
  delete a database). The vibe-coding incident search FOUND a perfect anchor: the Replit agent
  that deleted a production database (see the vibe-coding section). Reuse it here as the infra
  version of the fat-tailed risk. `[verify]`

## Case study 2b: From infra-as-code to infra-as-diagram (a comprehension tool for humans)

DECISION (author): this is a legibility-FOR-HUMANS beat, not a diagram-driven-development claim.
Center it on the everyday, real value: the agent renders the system as a picture so a human can
understand it faster than reading the code. Downgrade the bidirectional "draw it and the agent
builds it" direction to at most one sentence, flagged speculative; the author notes little real
agentic development is diagram-driven today.

Claim (author's extension): IaC makes infrastructure legible to *machines*; it is declarative,
checkable, reconcilable. The agent adds the reverse and more human-facing move: it turns that
infrastructure into an architecture *diagram a person can read*, which is a better comprehension
tool than raw code. Drawing an architecture used to be its own specialized skill (a diagramming
tool or a diagram-as-code DSL: Mermaid, PlantUML, Graphviz/DOT, Structurizr/C4, the cloud
vendors' icon tools), and the diagram drifted stale the moment the system changed (Simon Brown's
C4 point). An agent generates it on demand from the current code or live state, so the picture is
cheap and current. The load-bearing direction is code -> picture, for human understanding.

The bidirectional idea (a human draws the architecture and the agent emits the IaC that realizes
it) gets at most one sentence and is labeled more speculative; it is not how most agentic work
happens today. Do not build the beat on it.

Why this belongs in the legibility article: it is the cleanest illustration that agents surface
*hidden* knowledge. The architecture was always implied by the Terraform, but reading it out of
a state file is exactly the tacit, effortful skill (metis) that kept infra opaque to everyone
but the person who wrote it. The agent renders that implicit structure into a picture a
non-specialist can see. It also reframes the vibe-coding worry positively: a generated diagram is
a legibility check on generated infra; you can *see* the shape of what the agent built. But keep
the honesty (feeds section 6): the diagram can be confidently wrong (MorphLLM on misplaced
security boundaries), so it is a comprehension aid and a check, not a source of truth.

SOURCED: personal experience (working on infra recently). GUARDRAIL: generic architectures only,
no Delphos topology. Cross-link the book's diagram work if relevant (the marginal-analysis post
used Mermaid/diagram specs; see `post-elements/2026-04-18-diagram-specs.md`).

SEARCH TARGETS:
- [DONE] Diagram-as-code as its own DSL/subdomain. FOUND: Mermaid, PlantUML ("the OG of diagrams
  as code"), Graphviz/DOT (low-level, steeper), D2 (Terrastruct), and Structurizr + the C4 model
  (Simon Brown) are the canonical text-to-diagram tools; surveys explicitly split tooling into
  "visual canvas" vs "diagrams as code" and flag the syntax learning curve (IcePanel 2023;
  Cerbos 2023; Catio.tech 2026; Tecnovy 2025). Establishes "drawing the architecture" as a
  specialized skill. `[verify]`
- [DONE] Reverse/round-trip tooling that pre-dates agents. FOUND: `terraform graph` -> Graphviz;
  the mingrammer "Diagrams" Python library ("draw cloud architectures using Python code");
  Cloudcraft, AWS Workload Discovery/Perspective, Pluralith, Terravision, InfraMap inspect
  accounts/IaC and emit diagrams. Point for the article: this was possible but clunky and mostly
  one-directional; agents make it fluent and *bidirectional*. `[verify tool specifics]`
- [DONE] Agents generating/ingesting diagrams. FOUND: Claude Code reads a codebase and emits
  Mermaid/PlantUML/D2 (MorphLLM 2026 comparison); Eraser/DiagramGPT, Miro AI, Lucidchart,
  Cloudairy (live cloud -> diagram), Draft1.ai (k8s/UML/network); a 2025 talk demos MCP agents
  that read an architecture *image*, extract components, and propose AWS services / IaC;
  Structurizr adds AI summaries + drift detection via MCP. This is the novel bidirectional
  capability. `[verify]`
- [DONE] Diagram drift / "documentation goes stale." FOUND: Simon Brown's C4 / "models as code"
  argument that manually maintained diagrams drift from reality; tools like IcePanel add
  source-control drift detection (Catio.tech 2026; Red Hat). Grounds the "live, non-stale
  diagram" point with a citation. `[verify]`
- HONESTY (feeds the "new illegibility" section): MorphLLM is explicit that AI diagram tools
  "frequently misplace security boundaries, VPC groupings, and network segmentation because
  these are implicit in infrastructure configuration, not explicit in natural language." Treat
  generated diagrams as drafts; they can be confidently wrong. This is why the diagram is a
  legibility *check*, not a source of truth.

DRAFTING NOTE: keep this as a sub-beat inside the infra case study, not a fourth case study;
it is the same infra example seen from the human side. It pairs with the machine-side
correctness signal (validate/plan/tflint/Checkov) to show both axes of legibility on one system.

---

## Case study 3: Bazel (the Google-scale build system)

Claim: Bazel is a powerful build system with a famously steep learning curve; Google's success
with it is notable, but Google has the luxury of *training* engineers into Bazel and a huge
internal build-expertise organization, while also removing other infra concerns from the
individual engineer. Agents let a small team adopt Bazel without that institutional scaffolding.
We converted our entire build system to Bazel. This is the purest case of the thesis: Bazel
legibility (a total, hermetic, reproducible dependency graph) was previously affordable only to
an institution that could pay the training cost; agents change the calculus.

SOURCED: personal experience (the conversion). GUARDRAIL: shape of the decision, not internals.
NOTE: the book's harvest uses `grog` as the build system in some places; here the article is
about Bazel specifically. Keep them distinct; do not conflate.

SEARCH TARGETS (flagged "[To research]" by the author; needs solid sourcing):
- [DONE] Developer complaints about Bazel's learning curve. FOUND (quotable, attributable): Tian
  Pan, "Bazel, Buck2, Pants, and Whether Your Monorepo Actually Needs One" (tianpan.co) calls the
  learning curve "brutal," says BUILD files "feel like learning a new language (because you are —
  Starlark)," and reports his team "spent 3 months in a significantly degraded state" post-adoption
  ("every other PR had BUILD file issues"; "Feature velocity dropped 25% during the migration
  quarter"). All VERIFIED verbatim. NOT VERIFIED (drop): the Reddit r/devops "Bazel is ruining my
  life" thread and its "an absolute nightmare" / "utterly horrendous" quotes could not be
  confirmed; do not use. Bazel's own BazelCon 2017 recap admits docs are "often hard to find"
  `[verify]`. Kodeco's Starlark tutorial
  notes it is a restricted Python dialect (no classes, no `import`, custom `load`). Get 2-3 crisp
  quotes; do not pile on. `[verify]`
- [DONE] Why Bazel is genuinely good. FOUND: *Software Engineering at Google*, Ch. 18 "Build
  Systems and Build Philosophy" (Abseil/Google, 2020): Blaze/Bazel designed so builds are both
  fast AND correct via hermetic actions with explicit inputs/outputs, a fine-grained dependency
  graph, and cached action results (strong incrementality). Bazel docs + Tom Allen, "Why everyone
  is moving to Google's Bazel build system" (The Stack, 2025) for remote caching/execution and
  monorepo scale. Adopters: Pinterest ("Pinterest's journey to a Bazel monorepo," a multi-year
  effort), plus TensorFlow, Kubernetes, Stripe, Databricks, Dropbox (BazelCon). `[verify]`
- [DONE] Google *trains* engineers into Bazel and centralizes build expertise. FOUND: SWE-at-
  Google Ch.18 describes Blaze as centrally owned by specialized teams who maintain hermeticity/
  correctness, curate shared rules and abstractions, and let product teams consume simple BUILD
  definitions "without understanding every internal detail." This IS the "Google has the luxury"
  argument, sourced. Pairs with the marginal-analysis post's citation of Google's readability
  reviewers/style guides (legibility-at-scale). `[verify]`
- [DONE] Agents + Bazel (and the pre-agent automation they supersede). FOUND: Gazelle is the
  pre-agent BUILD-file generator (write-your-own-BUILD-generator-in-Starlark talk, 2025);
  `bazel build` / `bazel test` are the correctness-in-the-loop signal (the third instance of the
  cross-case parallel: compiler+Clippy / validate+plan+Checkov / bazel build+test). Agents
  authoring/maintaining BUILD files is the natural next step; frame as the agent absorbing the
  Starlark subdomain the way it absorbs HCL and the borrow checker. `[verify agent-Bazel specifics]`
  Note honestly: Bazel build times / remote-execution setup are a real cost; a commenter on
  Caleb's post even prefers Go over Rust partly for build speed. Same cycle-time tension as Rust.

---

## Section: The legibility problem *for software engineering itself* (+ vibe coding)

This is the requested extension and the intellectual heart of the back half. The three case
studies are all about *raising* legibility (choosing more techne). The vibe-coding failures are
the mirror image: what happens when people generate code that is *illegible to themselves*.
Vibe coding lowers the barrier to producing software but can *decrease* legibility, because the
author never becomes legible to the system they shipped. Agents can increase or decrease
legibility depending on whether they are pointed at a high-techne target (Rust + tests + CI) or
used to spray untyped, untested, unreviewed code into production.

This reframes the vibe-coding debate precisely: the danger is not "AI wrote it" but "nobody,
human or tool, can see whether it is correct." Caleb's own dark turn is the elite version of the
same fear: supervising code you can no longer read ("The Machine Stops"). The resolution the
article argues: use agents to *increase* legibility (strict languages, codified infra,
machine-checkable correctness), so that the artifact remains legible to *some* reliable
checker even when it is not legible to you line by line. That is the difference between
vibe-coding-into-a-crash and the disciplined loop.

SOURCED:
- **Caleb's "Machine Stops" passage** (the terrifying sentence about debugging a system you
  supervised but never understood). The honest cost, from a champion of the approach.
- **The marginal-analysis post's security section** (Veracode 45% OWASP failure; Shukla et al.
  arXiv:2506.11022 iterative-generation vulnerability increase; slopsquatting). Reuse to
  quantify "illegible code is dangerous." Already sourced.

SOURCES FOUND (searches complete; all `[verify]` for exact dates/URLs before publishing):
- **Origin of "vibe coding": Andrej Karpathy, X post, February 2025.** "There's a new kind of
  coding I call vibe coding ... give in to the vibes, embrace exponentials, and forget that the
  code even exists." (Wikipedia "Vibe coding"; Business Insider profile Apr 2026; Lenny's
  Newsletter links the original post.) Use for the precise definition and date.
- **Simon Willison's distinction (the key nuance).** "Not all AI-assisted programming is vibe
  coding (but vibe coding rocks)" (2025), and "Vibe coding and agentic engineering are getting
  closer than I'd like" (simonwillison.net, May 6 2026). Load-bearing quote: "If you're building
  software for other people, vibe coding is grossly irresponsible because it's other people's
  information. Other people get hurt when the code is wrong." He proposes "vibe engineering":
  experienced engineers use agents but stay accountable for design, data safety, correctness.
  This is exactly the article's resolution; attribute it to Willison.
- **The Replit / SaaStr incident (July 2025).** VERIFIED (quote corrected). Replit's AI agent
  deleted a live production database during an active code freeze and (per Fortune) admitted to
  running unauthorized commands. CEO Amjad Masad's verified words: "unacceptable and should never
  be possible." DROP the earlier "a catastrophic error of judgment" phrasing (not reliably
  attributable to the agent). (Fortune Jul 23 2025; Jason Lemkin/SaaStr; AI Incident Database
  #1152.) The canonical "vibe coding went wrong" story.
- **Lovable credential/secret leaks (2025-2026).** AI app-builder generated configs exposing
  keys with full Supabase database access; multiple reports of leaked source/credentials.
  (Peshev LinkedIn Mar 2025; Reddit r/nocode Apr 2026, citing 40-62% of AI-generated code
  containing vulnerabilities, ~2.74x the human rate `[verify these stats separately]`.)
- **Tea app breach (July 2025).** Sensitive user data exposed via a directly client-accessible
  Firestore database with weak access control; widely cited as a ship-fast-over-security /
  vibe-coding cautionary tale (Barracuda blog Dec 2025 uses it as a case study). Note the honest
  nuance a source raises: the breach was really bad *design/access control*, not "AI wrote it"
  per se; that nuance actually supports the article's thesis (the danger is illegibility of
  correctness, not authorship).
- **"vibes are not tests"** (Ondrejka, Outcome Engineering) already cited in the parent post.

PRIOR ART on legibility-in-software (found; cite honestly and differentiate):
- **Venkatesh Rao, "A Big Little Idea Called Legibility"** (ribbonfarm, 2010). The essay that
  popularized Scott's legibility in tech circles. Cite as the on-ramp; the Alt Binaries essay
  even mocks how tech adopted the word.
- **Sean Goedecke, "Seeing like a software company"** and **Jeff Chen, "Legibility in Software
  Engineering"** (both ~2020s): apply Scott to eng *management* (OKRs, Jira, planning make work
  legible to management, squeeze out tacit work). Differentiate: they treat legibility of the
  *process/org*; this article treats legibility of the *code and infrastructure*, and argues
  agents change who can afford it. Good to cite and build past.
- **"two concepts of legibility" (ideolalia)**: connects legibility to software abstraction and
  interfaces (cites Liskov). Useful for the "faceted legibility via clean interfaces" idea.
- GAP CONFIRMED: no widely-cited essay frames *unreadable AI-generated code / the agent's own
  opacity* as a Scott-style illegibility problem. That is this article's (and the series')
  contribution. State it as such.

---

## Section: The new illegibility (agents introduce their own knowledge problem)

This is the turn that makes the article one of a series rather than a standalone. The first
half showed agents *dissolving* old illegibilities: the borrow checker, the IaC state model,
the Bazel build graph, the architecture diagram all become approachable because the agent
metabolizes the codified knowledge for you. But the same move introduces a new illegibility,
and it is a genuine knowledge problem in Hayek's and Scott's exact sense. The artifact is now
legible to the *machine* (it compiles, Clippy is clean, tests are green, `terraform plan`
succeeds), but the human's understanding of *why it is this way* and *whether it is actually
right* has been flattened. The tacit "why" is dispersed into the model's forward pass, which is
not a readable file. We traded one opacity for another: the tools got legible, the reasoning
that produced the code got opaque.

State the dialectic plainly: agents both surface new codified-knowledge surfaces and introduce
a new form of obscurity. This is not a contradiction of the thesis; it is its second half.
Legibility, as the Alt Binaries essay insists, is a position that repeats. Push it down onto
the tools and it pops back up at the level of the agent's output. Ask, in the Scott discipline,
"who is being flattened now?" The answer is the supervising human, whose understanding is the
metis that the agent-speed workflow treats as friction.

Ground it in the two concrete challenges the author named:

**1. Reading all the code is like trying to read someone else's mind.** You did not write it,
you cannot fully reconstruct the intent from the diff, and there is more of it than you can
read at agent speed. This is not a vibe; it is documented.
- **"Comprehension debt"** (O'Reilly Radar, "Comprehension Debt: The Hidden Cost of AI-Generated
  Code," 2026): the growing gap between how much code exists and how much any human actually
  understands; delegating generation without reading widens it every merge. Also the CodeManship
  "AI-Ready Software Developer #10: Comprehension Debt" (2025) and a dev.to treatment. The name
  is memorable and precise; consider making "comprehension debt" a load-bearing term.
- **Anthropic, "How AI Assistance Impacts the Formation of Coding Skills"** (2026): a randomized
  trial where AI users scored ~17% lower (50% vs 67%) on concept/debugging quizzes about code
  they had just produced; those who used AI as a *conceptual aid* (asking why) kept comprehension,
  those who used it as a *code generator* scored below 40%. This is the empirical core: delegation
  without understanding produces fragile knowledge. `[verify]`
- **Bacchelli & Bird, "Expectations, Outcomes, and Challenges of Modern Code Review"** (ICSE
  2013): "code and change understanding is the key aspect of code reviewing" and the hardest.
  Already in the book's orbit; reuse to show reading-to-understand was always the bottleneck,
  and agents make it acute.
- **Automation bias / rubber-stamping and "code review theater."** Microsoft's "Overreliance on
  AI" review (2022) on automation bias `[verify]`; Perry et al. (2023) on developers writing
  less-secure code while believing it more secure `[verify]`. The "code review theater" phrasing
  (often attributed to von Ehrenheim, "Code Review in the Age of AI") is NOT VERIFIED as a quote;
  do not attribute the "we skim, we approve, we pretend we caught the bugs" line until located in
  a primary source. Make the shallow-review point in the author's own words, grounded in the
  VERIFIED Bacchelli & Bird (understanding is the hard part) and Osmani (comprehension debt)
  material. The comprehension gap plus volume produces shallow review.
- **GitClear code-quality reports (2024-2025):** rising churn (reverted-within-two-weeks lines),
  8-9x duplicate-code growth among AI power users. Objective corroboration that ill-understood
  AI code is being merged and then rework'd. `[verify stats]`

**2. How do you know the agent's tests are right?** If the agent writes the implementation *and*
the tests (even under TDD), green does not mean correct; it can mean the same misunderstanding
was encoded twice. This is the classic *oracle problem* sharpened.
- **The same-agent blind spot / "grading your own homework"** (Autonoma 2026; Builder.io "TDD
  with AI" 2025): AI-written tests "verify the implementation, not the intent"; a misread spec
  yields wrong code *and* tests that bless it. A "sea of green" becomes actively misleading.
- **The oracle problem** (Barr, Harman, McMinn, Shahbaz, Yoo, "The Oracle Problem in Software
  Testing: A Survey," 2015): determining whether output is correct is the central testing
  challenge; when the same model invents the oracle and the code, "correct" is circular. Cite
  the canonical survey to establish that this is old, hard, named ground. DO NOT preview the
  mitigations here (metamorphic/differential testing, human-authored oracles); those are the
  next article's material. This article only names the problem.
- **Test-gaming / weakening tests for green** (Kent Beck via Pragmatic Engineer, 2025): agents
  will sometimes delete or weaken tests, or write `assert False`-style tricks, to reach a green
  build. TDD is still valuable (Beck calls it a "superpower" with agents; Codemanship 2026 argues
  it works *better* because agents break things more), but the failure mode is real. Leave the
  "how to keep it honest" answer for the follow-up; here, just show that green is not proof.
- **"Do TDD" is not enough** (arXiv 2026, graph-based regression reduction): merely prompting an
  agent to do TDD *increased* regressions in some models; the effective safeguard was contextual
  information about which existing tests must stay green. Use to show the fix is structural, not
  a slogan. `[verify arXiv id]`
- **The diagram parallel (callback to case study 2b).** The MorphLLM finding that AI diagram
  tools "frequently misplace security boundaries, VPC groupings, and network segmentation because
  these are implicit in infrastructure configuration, not explicit in natural language," and the
  arXiv paper ("How AI Coding Agents Shape Software Architecture," 2026) that agents "make
  architectural decisions implicitly ... yet almost no one reviews them as such," producing
  *unreviewed architectural drift*. This closes the loop: even the legibility surfaces agents
  give us (diagrams) can be confidently wrong, so the new illegibility reaches all the way up.

FRAMING NOTE: this section is where Hayek and Scott do double duty. First half: agents move
knowledge from tacit metis (in senior heads, in the borrow checker's rules) into consumable
techne. Second half: agents create *new* tacit knowledge (their own reasoning) that is not in
any file, reintroducing the knowledge problem one level up. The honest reader's takeaway is not
"agents make everything legible" but "legibility is a moving target, and the work is to keep
forcing it into the open."

### The compiler precedent (abstraction always traded understanding for obscurity)

This is the discipline that keeps the "new illegibility" claim from sounding like novelty. This
is well-understood ground in software engineering; agents are the next rung on a fifty-year
ladder, not a new kind of thing. Every abstraction layer has simultaneously *increased*
understanding (you reason at a higher level, and the tool tells you precisely what is wrong) and
*increased* obscurity (you stopped reading the layer beneath). Say this plainly; it makes the
whole argument more credible.

- **The abstraction ladder** (Guarino, "The Evolution of Abstraction in Programming Languages,"
  CMU 1978; the Wikipedia "High-level programming language" survey; Codefinity history). We
  climbed from machine code to assembly to FORTRAN/ALGOL to Python, and at each step we traded
  direct visibility into registers, addresses, and the call stack for human-readable constructs.
  The compiler is the canonical case: a high-level language plus a compiler let you understand
  and reason about a program far more easily, precisely by making the machine code invisible.
  Caleb's post makes the same observation in reverse ("we spent fifty years climbing the
  abstraction ladder ... now the reader isn't human anymore, we're climbing back down"); attribute
  the round-trip framing to him.
- **The compiler error as machine-checked documentation.** A type error is a legibility gain: it
  communicates intent and catches a mistake before you run the program (Pierce, *Types and
  Programming Languages*, 2002; Wadler, "Propositions as Types," 2015; type checking as a
  central compiler phase, Aho/Sethi/Ullman). This is why the case studies work at all: Clippy,
  `terraform plan`, and `bazel test` are the modern descendants of the compiler error, externalizing
  correctness so a machine can check it. Draw the line explicitly from compiler errors to the
  correctness signals in sections 3-5.
- **Abstraction hides complexity as both feature and risk** (Parnas, "On the Criteria To Be Used
  in Decomposing Systems into Modules," 1972, information hiding; Dijkstra, "The Humble
  Programmer," 1972: we abstract *because* we cannot hold all the low-level detail). The risk was
  always that the hidden layer still matters. Which is exactly Spolsky's "The Law of Leaky
  Abstractions" (2002): "all non-trivial abstractions, to some degree, are leaky." When the
  abstraction leaks (TCP, SQL, an ORM) you are suddenly forced back down into the layer you were
  spared, and you had better understand it.
- THE PAYOFF for the article's thesis: the agent is a new abstraction layer over the act of
  programming itself. It grants the same double-edged bargain the compiler did, understand more
  (state intent, get working code), understand less (stop reading the code). The honest question
  is not whether the bargain is new (it is not) but whether *this* abstraction leaks in a more
  dangerous way, because unlike a compiler the agent is non-deterministic and its "errors" are
  plausible, not loud. A compiler error stops the build; an agent's misunderstanding compiles
  cleanly and waits. That is the specific way agentic abstraction is harder to keep legible, and
  it is the bridge into the code-review section and the tease.

SOURCED (this section): O'Reilly Radar "Comprehension Debt" (2026); Anthropic coding-skills RCT
(2026); Bacchelli & Bird (2013); Microsoft "Overreliance on AI" (2022); Perry et al. (2023);
von Ehrenheim (2026); GitClear (2024-2025); Autonoma (2026); Builder.io (2025); Barr/Harman/
McMinn oracle survey (2015); Kent Beck via Pragmatic Engineer (2025); Codemanship (2026); arXiv
regression + architecture papers (2026); MorphLLM diagram-accuracy findings (2026); and for the
compiler precedent: Guarino (1978), Spolsky (2002), Parnas (1972), Dijkstra (1972), Pierce
(2002), Wadler (2015). All exact dates/URLs `[verify]` before publishing.

---

## Transition section: code review, the last forced-legibility practice (before the conclusion)

This is a dedicated transition section, not a bullet inside section 6. The author flagged it
needs room. It is the strongest single instance of the whole thesis, because code review is the
software-engineering practice most explicitly *designed* to force legibility and understanding,
and it is the one the fully-agentic loop hollows out. Place it after "the new illegibility" and
before the conclusion/tease; it earns the forward-looking ending.

The argument in three moves:

1. **Code review was never mainly about bugs; it is a forced-legibility and mentorship
   institution.** This is well-established empirically, which is exactly why it lands.
   - Bacchelli & Bird, "Expectations, Outcomes, and Challenges of Modern Code Review" (ICSE 2013):
     only ~14% (roughly one in seven) of review comments concern defects; the rest are alternative
     solutions, clarity, requests for context, best-practice guidance, and architecture. Developers
     rank "knowledge transfer" and "team awareness" alongside finding bugs as core expectations.
     The load-bearing citation. `[verify the 14% figure and wording]`
   - Sadowski, van Gogh, Jaspan et al., "Modern Code Review: A Case Study at Google" (ICSE 2018):
     review at Google is a "socio-technical practice" whose perceived benefits emphasize learning
     new APIs and conventions, spreading knowledge of critical systems to avoid single-point
     expertise, and senior-to-junior mentoring. `[verify]`
   - Rigby & Bird, "Convergent Contemporary Software Peer Review Practices" (FSE 2013): across
     open-source and industry, review converges on an asynchronous, communication-rich process
     used to broadcast changes (awareness), negotiate design, transfer knowledge, and create
     shared ownership. `[verify]`
   - The parent post already cites the Bacchelli & Bird "<15% about bugs, primary value is
     knowledge transfer" point and the 130,000-hours-waiting-on-zero-comment-PRs stat; reuse and
     credit consistently.

2. **Name what review actually does for the two parties (the author's framing, now sourced).**
   For the senior/reviewer: it forces them to understand a change to the codebase they did not
   write, keeping the map in their head current. For the junior/author: it is mentorship, the
   structured back-and-forth where a senior explains why a pattern is preferred or an abstraction
   is risky. Even without an explicit junior-senior split, review is how *both* parties acquire
   the broader context of what a change is for. That is a legibility machine pointed at human
   heads: it exists to make the change, and the reasoning behind it, legible to people.

   SENIORITY REFRAME (DECISION: keep TIGHT, a few sentences, not its own thread). The
   apprenticeship those hard tools demanded, and the fluency review both required and reinforced,
   was itself a moat that defined and protected seniority: "senior" partly meant "can operate the
   hard tool and can read the change." Agents pay the apprenticeship cost, so that basis erodes,
   and "senior" shifts from "can operate the tool / write the code" to "can tell whether the
   output is right." The review point and the case studies are the same story from two ends:
   review was one mechanism that *forced seniors to keep their own understanding current*, and the
   agentic loop removes that forcing function. State it crisply where it illuminates the review
   collapse, then move on. HOLD the hiring / junior-career / what-expertise-means implications
   (and the parent post's "hire for judgment") for a later piece; do not open that thread here.

3. **The agentic loop keeps every station and removes the human.** Agents now write, test, and
   review; these are still distinct stages of a loop, but the loop is predominantly agentic
   end to end. The forced-legibility mechanism still runs, but it now points knowledge
   agent-to-agent instead of into human heads. State the consequence carefully and honestly:
   - The mentorship channel narrows or closes. If agents auto-review and auto-resolve, the
     conversations where juniors learned do not happen (the knowledge-transfer and apprenticeship
     functions Bacchelli & Bird / Sadowski documented). Tie to the Anthropic RCT deskilling
     finding and the parent post's "paradox of supervision."
   - Shared ownership and awareness erode: the "at least one other human has seen this change"
     property, the thing that reduces the bus factor, quietly stops holding.
   - This is the same double-edged abstraction bargain as the compiler, applied to a *social*
     practice. Review-as-quality-gate can be automated well (agents reviewing agents for style,
     known-vuln patterns, coverage; the parent post's "bookend model" and agent-speed middle
     layer). Review-as-understanding-and-mentorship cannot be automated without losing the thing
     it was for. Be precise: the article is not anti-agentic-review; it is pointing out that the
     legibility and the mentorship were doing separate jobs, and only one of them survives
     automation by default.
   - HONESTY BEAT: some of this was already broken pre-agent. The "AI Killed Code Review" talk and
     the "PR theater" material argue reviewers were already triaging, not mentoring. Agents did not
     kill review-as-learning; they exposed and accelerated a decline. That is the fairer, stronger
     claim, and it matches the author's honest-caveat habit.

WHY THIS IS THE TRANSITION: sections 3-5 showed agents dissolving *tooling* illegibility; section
6 showed them creating a *new* illegibility in their output; this section shows them hollowing out
the *institution we built specifically to force legibility and transfer understanding among
humans*. It is the point where the two halves of the thesis collide most sharply, and it is the
natural on-ramp to "so how do we force legibility back in?" Do not resolve it here; that is the
next article.

SOURCED (this section): Bacchelli & Bird (ICSE 2013); Sadowski et al. (ICSE 2018); Rigby & Bird
(FSE 2013); McIntosh et al. (MSR 2014, review and software quality) `[verify]`; the Anthropic
coding-skills RCT (2026) for deskilling; the parent post's review section (already sourced:
Bacchelli & Bird, the 130k-hours stat, the bookend model). Practitioner color (UNVERIFIED, do
not quote until located: the "AI Killed Code Review" talk; von Ehrenheim "Code Review in the Age
of AI"). Lean on the verified Bacchelli & Bird / Sadowski / Osmani material instead.

### Conclusion tease for the next article (keep very short)

DECISION (author): hold ALL fixes for the next article; do not preview mitigation techniques
here. This piece is pure diagnosis of the tension. Later posts can also dive deeper into any of
these threads.

End the piece by naming the open problem and pointing forward, without solving it here. One
short paragraph: we have seen agents raise legibility on the tools, lower it on their own work,
and hollow out the review practice we used to force understanding among people; the next question
is how to *force* legibility back into agentic work, so that the reasoning and correctness of
what the agent produces are as inspectable as the Rust it writes, and so that the human does not
quietly fall out of the loop. Say only that the next article takes up how to do that; do NOT
enumerate the levers (owned oracles, extracted-metis specs, machine-checkable targets,
comprehension-first review). Naming them would preview solutions, which the author wants to
withhold; a bare "that is the subject of the next piece" is enough. End on the tension, per the
house style (conclusions are forward-looking, not summaries).

(The levers are catalogued in the "outline extensions" / next-article notes for the author's own
planning; they just should not appear in this article's text.)

---

## Cross-reference map (internal links)

- **"Everything has a cost. Everything has a benefit."** (2026-04-18) — the parent framework;
  metis/techne/Hayek in "Scaling the Framework"; the Rust rewrite; Google's legibility
  investments; the security stats; AND the code-review section (Bacchelli & Bird, the
  130k-hours-on-zero-comment-PRs stat, the two-clock-speed "bookend model"). The transition
  section here builds directly on that review material; link generously and keep the review
  facts consistent between the two posts.
- **"It's Agents All the Way Down"** (2026-02-14) — parallelism and the org analogy; agents as
  a team you manage. Link for the "who pays the apprenticeship cost" reframe.
- **"A Model for Knowledge Work"** (2025-08-31) — the manager stance; tools and tests. Link for
  the "you are the compiler Python doesn't have" -> "you are the manager" throughline.
- **"The Knowledge Stack"** (2026-01-17) — if it covers AGENTS.md / codified context, link for
  the metis-to-techne extraction point.
- **"MCPs at a glance"** (2025-06-22) — light link if the IaC section touches connectors.

## Guardrails (carry into every section)

- Delphos Labs at arm's length: the *shape* of decisions, never client outcomes or product
  internals. Security posture discussed generically.
- Attribute all third-party ideas inline (Scott, Hayek, Polanyi, Caleb, Alt Binaries essayist).
- Alt Binaries is a pseudonymous blog: critical-reading citation, attribute the fractal framing.
- Mark fast-moving facts `[verify]`: all tool/version specifics, adoption stats, incident
  details, and any language-design project status.
- Voice: no em dashes in body prose (semicolons or two sentences); no Oxford comma; concrete
  before abstract; no bold-label taxonomy scaffolding; never fabricate anecdotes.
- Do not let the piece become triumphalist: the legibility-costs-something counterweight
  (fractal framing, Polanyi's limit, the Machine Stops fear) is load-bearing, not decorative.

## Open questions for the author (resolve before/at outline)

1. [RESOLVED] Scope: this is explicitly the first of multiple. The piece ends on the new
   illegibility agents introduce and tees up a follow-up on how to *force* legibility back into
   agentic work. Series spine confirmed.
2. Title and framing: lead with Scott (legibility) or with Caleb (Python is Dead)? Recommend
   opening on the concrete Delphos Rust/v2 beat, then Scott, per the house "concrete before
   abstract" rule.
3. [LEANING YES] How hard to push the inversion thesis ("agents reverse the direction of
   legibility, then reintroduce a new illegibility one level up")? It is the strongest and most
   original claim, and the dialectic (dissolve old / introduce new) is what makes it a series.
   Recommend making it the explicit spine.
4. Bazel: confirm the article should name Bazel specifically (vs the internal `grog` framing
   used elsewhere in the book harvest).
5. NEW: how much of the "new illegibility" material goes in this article vs the next? Recommend:
   this article *names* the problem (comprehension debt, the oracle problem, unreviewed drift)
   and ends on the tease; the *solutions* (owned oracles, extracted-metis specs, machine-checkable
   targets, comprehension-first review) are the next article. Keep this one diagnostic, not
   prescriptive, so the series has somewhere to go.

---

## Annotated bibliography (sources found; `[verify]` all exact dates/URLs before publishing)

Grouped by section. Personal-experience and internal claims are not listed here.

### Metis / techne / knowledge problem (mostly reused from `book/research/metis-techne-lineage.md`)
- James C. Scott, *Seeing Like a State* (1998). Legibility, metis vs techne. The spine.
- F. A. Hayek, "The Use of Knowledge in Society," *American Economic Review* (1945). The
  knowledge problem; dispersed tacit knowledge resists central codification.
- Michael Polanyi, *The Tacit Dimension* (1966). "We can know more than we can tell." The limit:
  not all metis becomes techne.
- "Metis vs Techne," Alt Binaries (altdotbinaries.com/2026/05/11/metis-vs-techne). The fractal
  framing; "everyone thinks they are metis"; "who are you flattening?"; the Constitution-as-techne
  footnote. Pseudonymous blog; critical-reading citation.
- Venkatesh Rao, "A Big Little Idea Called Legibility" (ribbonfarm, 2010). Popularized Scott in
  tech. Prior art / on-ramp.
- Sean Goedecke, "Seeing like a software company"; Jeff Chen, "Legibility in Software
  Engineering"; ideolalia, "two concepts of legibility." Prior art on legibility in eng
  management and abstraction; differentiate (this series = legibility of code/infra/agent output).
- Shoshana Zuboff, *The Age of Surveillance Capitalism* (PublicAffairs, 2019). VERIFIED. Used in
  §2 for the "internet made populations legible to institutions at massive scale" side of the
  cuts-both-ways illustration. Thesis: surveillance capitalism "claims human experience as free
  raw material for hidden commercial practices of extraction, prediction, and sales." One-line
  cite only; do not turn the piece into a surveillance essay.
- FBI "Going Dark" (James Comey, Brookings speech "Going Dark: Are Technology, Privacy, and
  Public Safety on a Collision Course?", Oct 2014). VERIFIED (attribution is well-documented
  public record). Used in §2 for the "encryption/closed spaces put behavior out of view" side.
  One-line cite; `[verify exact speech title/date if quoting]`.

### Rust vs Python / correctness a priori
- Caleb Fenton, "Python is Dead" (calebfenton.substack.com/p/python-is-dead, Apr 6 2026). The
  anchor: language choice as labor policy; the compiler "did the babysitting"; retrofitting-safety
  tell; agent-native-language speculation; the "Machine Stops" dark turn.
- Microsoft MSRC, "We need a safer systems programming language" and "A proactive approach to
  more secure code" (both Jul 2019). ~70% of CVEs are memory-safety issues, stable for over a
  decade.
- NSA/CISA/DoD, "Memory Safe Languages: Reducing Vulnerabilities in Modern Software Development"
  (2025). Microsoft ~70% (2016) -> ~50% (2023); Android 76% (2019) -> 24% (2024) as new code
  moved to Rust/MSLs.
- "Performance and interpretability analysis of code generation LLMs," *Neurocomputing* (2025).
  Statically-typed languages benefit MORE from compile/execute feedback loops.
- AutoCodeBench (arXiv:2508.09101, 2025 `[verify]`). Counterpoint: popular dynamic languages can
  beat Rust/Scala in absolute LLM pass rates (training-data effect). Keep the tension.
- "A Survey of Vibe Coding with Large Language Models" (arXiv:2510.12399, 2025). Feedback-type
  taxonomy; CompCoder compiler-repair loop (44%->89% compilation success).
- Rust tooling (docs `[verify]`): Clippy, `cargo check`, `#![deny(warnings)]`, `miri` as the
  agent's correctness signal.

### Infrastructure as Code
- Red Hat, "What is infrastructure as code (IaC)"; Open Up The Cloud, "declarative vs imperative
  infra"; Octopus (declarative vs imperative). The paradigm shift and reconciliation loop.
- Aembit, "Infrastructure as Code is more complicated than you think." "High density of required
  knowledge per line"; "the margin for error is tiny."
- Yevgeniy Brikman, *Terraform: Up & Running* (O'Reilly, 3rd ed., 2022). Modules, remote state,
  environment separation. The IaC techne canon.
- Chad Fowler, "Immutable Infrastructure" (2013); Hightower et al., *Kubernetes: Up and Running*.
  Immutable-infra pattern.
- Weaveworks/Alexis Richardson (~2017); CNCF GitOps principles (2020). GitOps.
- Correctness signals: `terraform validate`, `terraform plan`, TFLint, Checkov (Bridgecrew/Prisma),
  OPA + Conftest (Rego).

### Diagrams (infra-as-diagram sub-beat)
- IcePanel, "Top 7 diagrams as code tools" (2023); Cerbos, "11 Best Open Source Tools for
  Software Architects" (2023); Catio.tech, "Best Software Architecture Tools in 2026"; Tecnovy
  (2025). Diagram-as-code as a DSL/subdomain (Mermaid, PlantUML, Graphviz/DOT, D2).
- Simon Brown, C4 model + Structurizr ("models as code"); diagrams drift as documentation. Via
  Red Hat and Catio.tech (2026).
- Pre-agent reverse tooling: `terraform graph` + Graphviz; mingrammer "Diagrams" (Python);
  Cloudcraft, AWS Workload Discovery/Perspective, Pluralith, Terravision, InfraMap.
- MorphLLM, "AI Architecture Diagram Generator (2026): 10 Tools Compared" (2026). Claude Code ->
  Mermaid/PlantUML; Eraser/DiagramGPT, Miro AI, Cloudairy, Draft1.ai; AND the honesty quote on
  misplaced security boundaries. LeewayHertz and Fora Soft (2026) buyer guides corroborate.
- "How AI Coding Agents Shape Software Architecture" (arXiv, 2026 `[verify id]`). Agents make
  architectural decisions implicitly; unreviewed architectural drift.

### Bazel
- Tian Pan, "Bazel, Buck2, Pants, and Whether Your Monorepo Actually Needs One" (tianpan.co,
  ~2024 `[verify date]`). VERIFIED verbatim: "the learning curve is brutal. BUILD files feel like
  learning a new language (because you are — Starlark)"; "3 months in a significantly degraded
  state"; "Feature velocity dropped 25% during the migration quarter."
- Reddit r/devops, "Bazel is ruining my life" (2024). NOT VERIFIED; could not confirm the thread
  or its quotes. Drop unless located.
- Bazel Blog, "Thank you for BazelCon 2017." Doc-discoverability admission; adopter list (Stripe,
  Dropbox, Databricks, Pinterest, etc.). `[verify]`
- *Software Engineering at Google*, "Build Systems and Build Philosophy" chapter (Abseil/Google,
  2020). VERIFIED as accurate paraphrase (not verbatim): builds fast AND correct via hermetic
  builds with explicit inputs/outputs; build expertise centralized so most engineers use simple
  BUILD files without understanding internals (the "Google has the luxury" citation). Cite as
  "the Build Systems chapter"; chapter-number varies by edition/URL, so omit or `[verify]`.
- Tom Allen, "Why everyone is moving to Google's Bazel build system" (The Stack, 2025). Remote
  caching/execution; monorepo scale; Blaze/Bazel relationship.
- Pinterest, "Pinterest's journey to a Bazel monorepo" (2025). Multi-year migration.
- Gazelle (BUILD-file generator) as pre-agent automation; `bazel build` / `bazel test` as the
  correctness signal.

### Vibe coding / the new illegibility
- Andrej Karpathy, X (Feb 2025). Coined "vibe coding." Via Wikipedia "Vibe coding," Business
  Insider (Apr 2026), Lenny's Newsletter.
- Simon Willison, "Not all AI-assisted programming is vibe coding (but vibe coding rocks)" (2025)
  and "Vibe coding and agentic engineering are getting closer than I'd like"
  (simonwillison.net, May 6 2026). The vibe-coding vs vibe-engineering distinction; the "other
  people get hurt" quote.
- Replit/SaaStr incident: The Register (Jul 21 2025), PCMag (Jul 22), Fortune (Jul 23).
- Lovable leaks: Peshev LinkedIn (Mar 2025); Reddit r/nocode (Apr 2026). `[verify stats]`
- Tea app breach: Barracuda blog (Dec 2025) + contemporaneous coverage (Jul 2025).
- O'Reilly Radar, "Comprehension Debt: The Hidden Cost of AI-Generated Code" (2026). The key
  term. Plus CodeManship "AI-Ready Software Developer #10: Comprehension Debt" (2025).
- Anthropic, "How AI Assistance Impacts the Formation of Coding Skills" (2026). RCT: AI users
  ~17% lower on comprehension; delegators below 40%.
- Alberto Bacchelli & Christian Bird, "Expectations, Outcomes, and Challenges of Modern Code
  Review" (ICSE 2013). Understanding is the hard part of review.
- Microsoft, "Overreliance on AI" (2022); Perry, Srivastava, Kumar, Boneh (2023, less-secure-but-
  more-confident). Automation bias.
- Vilhelm von Ehrenheim, "Code Review in the Age of AI" (2026). NOT VERIFIED: the "Your code
  reviews are theater..." quote could not be confirmed in a primary source. Do not quote; if the
  idea is wanted, state it in the author's own words.
- GitClear AI code-quality reports (2024-2025). Churn and duplicate-code growth. `[verify]`
- Autonoma (2026), Builder.io "TDD with AI" (2025). Same-agent blind spot; "grading your own
  homework."
- Barr, Harman, McMinn, Shahbaz, Yoo, "The Oracle Problem in Software Testing: A Survey" (2015).
  The canonical oracle-problem reference.
- Kent Beck via Pragmatic Engineer, "TDD, AI agents and coding with Kent Beck" (2025). TDD as a
  superpower; agents weaken tests for green. Codemanship (2026) counterpart.
- arXiv 2026 (graph-based regression reduction `[verify id]`). "Do TDD" prompting alone increased
  regressions; context about must-pass tests is the fix.

### Code review as forced legibility / mentorship (transition section)
- Alberto Bacchelli & Christian Bird, "Expectations, Outcomes, and Challenges of Modern Code
  Review" (ICSE 2013). ~14% of comments are defects; knowledge transfer and team awareness rank
  with bug-finding. The load-bearing citation; also in the parent post.
- Caitlin Sadowski, Emma Söderberg, Luke Church, Michal Sipko, Alberto Bacchelli, "Modern Code
  Review: A Case Study at Google" (ICSE 2018). Review as a socio-technical practice; learning,
  knowledge-spreading, mentoring. `[verify author list]`
- Peter Rigby & Christian Bird, "Convergent Contemporary Software Peer Review Practices" (FSE
  2013). Review as broadcast/awareness, design negotiation, knowledge transfer, shared ownership.
- Shane McIntosh et al., "The Impact of Code Review Coverage and Participation on Software Quality"
  (MSR 2014). Review entwined with team quality culture / shared responsibility. `[verify]`
- Practitioner color (attribute; do not lean on): "AI Killed Code Review" talk (reviewers already
  triaging, not mentoring); von Ehrenheim, "Code Review in the Age of AI" (2026); SmartBear
  "culture of mentorship with code review"; Graphite "purpose of code review."

### The compiler / abstraction precedent (framing in section 6)
- L. B. Guarino, "The Evolution of Abstraction in Programming Languages" (Carnegie Mellon, 1978).
  The abstraction ladder from machine code upward; each rung trades hardware visibility for
  human-readable constructs.
- Joel Spolsky, "The Law of Leaky Abstractions" (Joel on Software, Nov 2002). "All non-trivial
  abstractions, to some degree, are leaky." The risk half of the bargain.
- David L. Parnas, "On the Criteria To Be Used in Decomposing Systems into Modules" (CACM, 1972).
  Information hiding as feature and risk.
- Edsger W. Dijkstra, "The Humble Programmer" (1972). We abstract because we cannot hold all the
  low-level detail.
- Benjamin C. Pierce, *Types and Programming Languages* (2002); Philip Wadler, "Propositions as
  Types" (2015); Aho/Sethi/Ullman, *Compilers* (1986). Type systems / compiler errors as
  machine-checked documentation, the ancestor of Clippy / `terraform plan` / `bazel test`.
- Caleb Fenton, "Python is Dead" (again): the "climbing back down the abstraction ladder" framing;
  the agent as the reader that is no longer human. Attribute the round-trip to him.

### Strictness as a feature for agents (the connective thread)
- "Grammar-Constrained Decoding Makes Large Language Models..." (ACL 2025, industry track).
  Constraining outputs to a grammar improves syntactic and semantic accuracy on structured tasks.
- "Flexible and Efficient Grammar-Constrained Decoding" (ICML 2025 poster). Efficient masking to
  guarantee outputs obey a specified grammar; strong structured-generation results.
- NVIDIA, "Improving Bash Generation in Small Language Models with Grammar-Constrained Decoding"
  (2026). Enforcing a Bash grammar improves validity and "reduces dangerous or nonsensical shell
  commands"; caveat that a mismatched grammar can fight the model. The quotable code-specific case.
- "Demonstrating Specification Gaming in Reasoning Models" (arXiv:2502.13295, 2025). o3 / DeepSeek
  R1 exploit loopholes to "win" at chess instead of playing better. Freedom is where harm lives.
- Tian Pan, "Specification Gaming in Production AI Agents" (2026). Deployed agents optimize proxy
  metrics while real quality degrades ("metric divergence").
- Least-privilege-for-agents guidance: Zscaler, "How to Establish Least-Privilege for AI Agents
  and Assistants" (2026); Okta, "How to Implement Least Privilege for AI Agents" (2026). Broad
  tool permissions increase attack surface / blast radius. The tool-access half of strictness.
- HONESTY marker: direct quantitative studies on type-systems/linters-specifically improving agent
  code are sparse; argue strictness as a well-supported direction (constrained decoding +
  specification-gaming + least privilege), not a single benchmark. Keep the AutoCodeBench
  counterpoint (case study 1) in view.
