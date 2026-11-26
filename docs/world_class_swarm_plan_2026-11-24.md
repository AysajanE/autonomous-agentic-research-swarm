# World-Class Research Swarm: Implementation Plan

Date: 2026-11-24 · Revision: v0.4 (approved by the owner on 2026-11-24; see §7 and §9)
Builds on: `docs/first_class_swarm_production_plan_2026-07-09.md` (v1.3) and its execution log. That plan's control plane is kept. This plan adds what it left out and rebuilds the execution layer.

Case-specific material (the owner's manuscripts, real editorial letters, run records) is deliberately absent from this file. It lives in a private store outside this repository (§5.2).

---

## 0. Summary

The July build delivered a strong audit and control system: scoped execution, provenance, a deterministic gate floor, preregistration locks, a claim ledger, a computed paper, a replication package. It did not deliver a research process, and it was never run with live models after it was built.

This plan has one goal: a swarm that carries rigorous research from question to submission-ready paper with minimal human input, at speed. Seven things are missing. Each becomes a workstream:

1. A research-design stage that decides whether a study is worth doing before any of it is done.
2. Reviewers and evaluations calibrated on real editorial outcomes and real past defects.
3. Verification by independent reconstruction: results rebuilt clean-room, theorems machine-checked, simulators built twice.
4. A fabrication firewall: illustrative or exploratory outputs, synthetic data presented as observation, and unattested facts about the outside world cannot reach a manuscript.
5. An exploration lane and a depth loop: cheap non-citable exploration, locked confirmation, and an adversary that runs tests of rival explanations.
6. An execution layer built for long-horizon work with current models: workstream-owning agents, parallel lanes, synthesis and integration as first-class steps, and the right model in each role.
7. A portfolio layer: one kernel for all projects, a shared data and compute plane, memory across projects, and an interface that spends the owner's attention only on decisions.

One rule runs through all of it, learned from the July build: **no layer gates anything until it has been validated against reality** — a live run, a real editorial decision, or a real past defect. Tests against mocks prove the plumbing and nothing else.

---

## 1. Evidence this plan is built on

Established on 2026-11-24 by inspection and execution in this repository.

| Finding | Evidence | Consequence |
|---|---|---|
| No recorded live research run since the rebuild | Newest run manifest is dated 2026-04-11; no event journal, referee report, integrity audit, literature corpus or locked preregistration exists; paper registry is 12 of 12 failing. The execution log records one live use: a three-round planner evaluation during the build | M6 comes first: a live canary becomes a required check |
| A live Worker is not told its task | `contracts/framework.json` maps the Worker prompt to a charter with no placeholders; rendering it with `load_prompt` for a real task yields no task id, path, allowed paths or gates | Prompt composition fix plus a regression test on the rendered prompt (M6) |
| Live planner and referee calls would fail | The runtime passes `--mcp-config {}`. Executed on 2026-11-24 against the installed `claude` CLI (2.1.321): that argument is rejected ("mcpServers: expected record"), and `{"mcpServers":{}}` is accepted. The contract pins CLI 2.1.206 | CLI contract tests against the installed CLI (M6) |
| Referee calibration is a placeholder | Eight toy cases of 194 to 435 bytes whose defects are stated in their own text; graded against a mock | M7 replaces it with real decisions and real defects |
| Planner and referee backends default to `mock` | `supervise` defaults: planner `mock`, referee `mock`, one worker (the worker backend defaults to Codex) | Fail closed on mock backends in any run that claims to be live (M6) |
| The semantic gates converged on "the referee's job" | Execution log, M3a: four fix rounds on numeric scanning ended at a value-swap the gate cannot see | Stop extending text-scanning gates; verify by reconstruction (M8) |
| Baseline is green with one intermittent teardown error | Run on 2026-11-24: `make gate` 57 of 57 ok; `make test` in the working copy ran 554 tests with 1 error (`Directory not empty: '.git'` during temp cleanup) and 1 skipped; the same suite in a fresh clone passed | Fix the intermittent teardown in M6 |
| The kernel is two files of 10,387 and 11,362 lines | `scripts/swarm.py`, `scripts/quality_gates.py` | Modularise before parallel kernel work (M6) |

What decided real outcomes in the owner's research record was contribution, identification, model validity and proof validity. None of the editorial rejections on file concerned provenance. The second recurring failure, in AI-assisted projects, was work that looked finished and was not. Workstreams 1 to 5 address the first; the July control plane plus workstreams 3 and 4 address the second.

---

## 2. Target and measures

**Target.** Given a topic and a target venue, the swarm produces a submission-ready paper and replication package whose design survived a calibrated adversarial panel before execution, whose every headline result was independently reconstructed, whose theorems carry a checked verification level, and whose human owner approved the design and attested the release. Beyond those gates and any amendment, nothing requires the owner.

**Measures.** Each is computed from the durable record.

| Measure | Definition | Why it matters |
|---|---|---|
| Panel predictive validity | Recall of the real editors' decisive grounds, and decision accuracy, on real cases never used to tune the panel | The panel is only useful if it predicts real referees |
| Reconstruction agreement | Share of registered headline results rebuilt by an independent agent to the declared tolerance | Replaces trust in self-report |
| Proof coverage | Share of stated propositions at each verification level (§5.3) | Makes theory checkable |
| Historical-defect catch rate | Share of real past defects (private set, §5.2) the pipeline catches unaided | Tests against defects that actually occurred, not ones the gates were written for |
| Live canary | A small real program completes end to end with live backends | Detects what mocks hide |
| Time to bundle | Wall-clock from design approval to submission-ready bundle; share of that time with more than one lane running | Speed |
| Owner minutes per program | Time spent at the human gates of §4.3 | Autonomy |

---

## 3. Principles

**Kept from the July plan.** The repository is the shared memory. Scopes are enforced, not requested. Deterministic gates are the floor. Evidence, not the manuscript, is the unit of audit. Blocking with a precise question is a success. Negative results are reported.

**New or changed.**

1. **Decide at the design stage.** No confirmatory work starts until a design has survived a venue-calibrated panel reviewing blind to results. Bounded exploratory probes are allowed before that, on an exploration partition only, after the confirmation partition has been sealed (§5.5).
2. **Verify by reconstruction and execution.** A result is trusted when a different-vendor agent, isolated from the author's code, rebuilds it. A theorem is trusted when a proof checker accepts it. Scanning text for numerals is a floor, not a method.
3. **Strongest model where judgment concentrates.** Design, planning, adjudication and synthesis go to the most capable model available. Breadth goes to fast models in parallel. Independence comes from crossing vendors.
4. **Long-horizon ownership.** An agent owns a workstream for hours or days under a full brief. Work is split by interface, not by timebox.
5. **Parallel by default.** Independent workstreams run at once. Sequence is reserved for real dependencies; serialisation is reserved for shared surfaces.
6. **Validate against reality before gating.** Stated in §0.
7. **Honest labels, and no waiver by label.** Every record states the isolation, backend and provenance it actually had. A label records what happened; it never substitutes for a requirement. A profile that requires isolation fails closed when that isolation is not in force.
8. **Mode-general by construction.** The swarm is deployed to at least three categories of research: empirical, modeling and hybrid. Every capability in this plan is built for all three and ships with fixtures and tests for each. Nothing in the kernel may name a project, a venue, a dataset or a method specific to one study; such things live in pack configuration. Proving-ground projects are evidence about what the framework must do. They are never its specification, and a capability shaped to fit one project is a defect.

**Reversed from the July plan.** The single write-path vendor, the default of one worker, the fixed four-node program templates the planner may not extend, the wall-clock complexity tiers, and model versions written into contracts (replaced by aliases plus a frozen per-program binding, §4.1). The human-gate changes are listed one by one in §4.3; nothing else in the July governance changes.

---

## 4. Architecture

```
            ┌────────────────────────── Owner ──────────────────────────┐
            │  topic + venue        design approval         attestation  │
            └──────┬───────────────────────┬──────────────────────┬─────┘
                   ▼                       ▼                      ▼
 L2  DESIGN      landscape → competing designs → feasibility probes → panel → design lock
                   │
 L1  EXECUTION   program graph → workstream agents (parallel) → synthesis → integration
                   │                     ▲                 │
 L4  DEPTH       exploration lane ───────┘        adversary: executed rival tests
                   │
 L3  VERIFY      clean-room reconstruction · proof ladder · twin implementations · firewall
                   │
 L5  CALIBRATE   venue panel (real decisions) · historical-defect set · live canary
                   │
 L0  KERNEL      scopes · leases · manifests · artifact store · gates · release perimeter
 L6  PORTFOLIO   one kernel · data and compute plane · memory · literature watch · triage
```

### 4.1 Model routing

Routing is a contract (`contracts/framework.json`, `executors`), written with family aliases. Aliases select; they do not define the record. At program start the kernel resolves every role and freezes a **program binding**: for each role the resolved model, effort, CLI version, prompt hashes, rubric hashes and profile. Every run manifest cites the binding, and the generated disclosure is built from it. The binding is fixed for the life of the program, as the July plan required (§9.5 there). A changed binding mid-program is an amendment-class event: it needs the owner's approval, it is logged, and downstream results are flagged. Panel and referee authority is bound to the exact binding it was calibrated under; any change to model, effort, CLI, prompts, rubrics or profile voids that calibration until it is rerun.

| Role | Family | Rule |
|---|---|---|
| Principal: research design, program planning, replanning, adjudication of disagreements, manuscript synthesis | `fable`, highest effort | Never downgraded for cost or availability; if unavailable, block and escalate |
| Venue panel | `fable`, `codex`, and a third family | One vote per family; a seat never votes on what its family wrote |
| Workstream owner: data construction, estimation, simulation, experiments | `codex` by default; `opus` when the verifier must be `codex` | Author family is recorded per artifact |
| Clean-room reconstructor, integrity auditor | The vendor that did not author the artifact | Enforced by the kernel from the author record |
| Proof engineer | `fable` drafts; the Lean kernel checks; the other vendor reviews that the formal statement says what the paper says | Soundness comes from the checker, faithfulness from the cross-vendor review |
| Adversary | The vendor opposite to the claim's author | Findings must be executed tests |
| Breadth: literature sweeps, extraction, profiling, grid cells | `sonnet`, many in parallel | Results are inputs to a stronger model, never final judgments |
| Deterministic transforms | Scripts | No model |

Escalation: two failures or a `cannot_verify` at one tier moves the task up a tier. Decision authority never moves down.

### 4.2 Execution layer (workstream 6)

- **Program graph.** At design lock the Principal writes `contracts/program.json`: workstreams, their interface contracts (inputs and outputs by artifact id), which run in parallel, where synthesis happens, and which verification nodes attach to which outputs. The mode templates become a floor of required nodes; the Principal may add nodes and never remove required ones.
- **Workstream brief.** Replaces the 1.2 KB role prompt. Sections: Goal, Context (design-lock excerpts and upstream artifacts by hash), Allowed paths, Constraints, Non-goals, Done (acceptance commands), Evidence obligations. Linted before launch. The role charter is appended, not substituted.
- **Workstream session.** A long-running, resumable agent session with a lease, heartbeats, a progress file and evidence checkpoints. It may fan out sub-lanes through its own runtime for breadth. Budgets are envelopes on tokens and spend; wall-clock tiers go.
- **Scheduler.** Dependency-aware and event-driven. It launches every ready workstream whose scope is disjoint from running ones, reacts to process exit instead of sleeping, and applies backpressure from the review queue and the spend ceiling.
- **Synthesis and integration.** Synthesis nodes (protocol interpretation, results narrative, manuscript integration) run single-context on the Principal. Integration merges interface-first; the serial merge queue remains only for shared surfaces.
- **Kernel shape.** `scripts/swarm.py` and `scripts/quality_gates.py` are split into a package of modules behind the unchanged command line, with the golden suite pinning behaviour. New capabilities arrive as new modules with narrow hooks.

### 4.3 What stays human, and what changes from the July governance

The July plan (§5.4) had four attestation gates and an escalation channel. This plan keeps their substance and changes their packaging. Each change is listed here so that none is made by omission, and each lands through an authorised contracts task with a changelog entry.

| July gate | This plan | Change |
|---|---|---|
| 1. Research-program plan approval | **Design approval.** The owner approves one decision memo: the chosen design, the program graph, and the initial preregistration locks | Merged into one gate. The locks are derived mechanically from the approved design; the kernel verifies by hash that each lock's content is the approved design's content and refuses a lock that differs |
| 2. Each preregistration lock, and any amendment | Initial locks: covered by the design approval above. **Amendments: unchanged, human-approved**, with the cap, the dual-definition rerun and the exploratory tagging of the July plan | Initial locks no longer need separate sign-offs. Amendments keep theirs |
| 3. Integrity-audit sign-off | The audit, extended by reconstruction (§5.3), produces a kernel verdict. A pass is recorded and shown in the release bundle; a failure blocks and escalates | The owner no longer signs a passing audit separately. The owner still reads the result at release |
| 4. Release and submission attestation | **Unchanged**, including all three bundle-bypassing checks of the July plan and the operator runbook: kernel-sampled claims traced by the owner from text to primary artifacts; one headline number recomputed by the owner from the delivered replication package on the owner's own machine, with the result recorded; and the raw panel disagreements read in full. Two additions: the owner sees the independent reconstruction records beside their own recomputation, and attests the world-facts registry (§5.4) | Extended, not reduced. The reconstruction record supplements the owner's recomputation and never replaces it |
| 5. Escalation channel | Unchanged, with new classes: unresolved panel failure, reconstruction mismatch, binding change | Extended |

So the owner acts at: the topic and venue (input), the design approval, any amendment, and the release attestation. The Principal never approves a change to the scientific contract it is working under. Approval of this plan is approval to build the machinery; it is not approval of any future scientific contract change.

---

## 5. Workstreams

### 5.1 Research-design stage

A new phase before any lock. Inputs: a topic or question and one or more target venues.

1. **Landscape.** Literature corpus through the existing W-Lit machinery, run live, with the recall audit. Output: a gap map naming the three to five closest papers and what each leaves open.
2. **Competing designs.** At least three materially different design memos. Each states the question, the contribution claim against the closest papers, the estimand or model, the identification or proof strategy, data and feasibility, a precision or power forecast, threats with their planned diagnostics, kill criteria, and shell tables and figures with no results.
3. **Feasibility probes.** Bounded exploration-lane runs (§5.5) that test whether a design can work: data availability, first-stage strength, solvability of small instances. They run only on the exploration partition, which exists because the confirmation partition was sealed at program start, before any probe (§5.5).
4. **Panel review, blind to results.** The calibrated venue panel (§5.2) reviews each memo. Designs are ranked by pairwise comparison with position swaps.
5. **Selection and lock.** The Principal selects or merges, writes a one-page decision memo, and the owner approves. The design lock is hashed and seeds the existing preregistration locks.

Artifacts: `design/landscape.md`, `design/candidates/*.md`, `design/panel/*.json`, `design/decision.md`, `design/lock.json`. New gate: `design_lock` (a program cannot claim execution tasks without a lock whose panel record meets the contracted bar or carries an owner override).

### 5.2 Calibration and evaluation against reality

- **Venue panel.** A harness (`scripts/venue_panel.py`) that runs seats (department editor, associate editor, methods referee, domain referee) across families against a manuscript or a design memo, with a versioned instruction text, venue profiles (`contracts/venues/`) and a report schema. Blind seats run with no tools. Aggregation is one vote per family.
- **Real-decision corpus (private).** Each case holds the manuscript as submitted, the venue, the real decision, and a key of the editors' grounds extracted from the decision documents by an agent that reads nothing else. The store is outside this repository; the kernel reads its location from configuration. This repository ships only synthetic examples. Using a model on a confidential document sends that document to the model's provider; running the CLI locally does not keep the content on the machine. The corpus therefore carries a per-case provider allowlist set by the owner (§7), the kernel refuses to mount a case into a seat whose provider is not on it, and transcripts of those runs stay in the private store.
- **Protocol.** Each backtest follows a written protocol fixed before any output: seats, measures, pass bar, leakage controls, and a specificity control (accepted papers from the same venue) so that a panel that rejects everything cannot pass. The first case is a development case. Later cases are run only after the harness is frozen, and are never used for tuning.
- **Authority.** Panel verdicts gate designs and releases only once out-of-sample validity meets the bar in `contracts/rubrics/calibration.yaml`, under the exact program binding in force (§4.1). Until then they are advisory and the owner's design approval carries the weight. Calibration consumes kernel-journaled invocation records written when each seat is invoked, never a supplied predictions file; this closes the live-authenticity residual the July execution log left open.
- **Historical-defect set (private).** Frozen snapshots of real past defects from the owner's projects with the expected finding for each: invented governance text, synthetic results presented as measured, a benchmark handicapped in code but not in text, a step-size condition that breaks a convergence proof, a proposition that contradicts its own timing, text that contradicts its tables, a premature sign-off. The catch rate on this set is a release criterion for workstreams 3 and 4.
- **Live canary.** `make canary-live` builds a throwaway pack and runs one small real program end to end with live backends. Required before any kernel release and after any change to prompts, executor argv or routing.

### 5.3 Verification by reconstruction

- **Result reconstruction.** For every registered headline claim, an agent from the non-authoring vendor recomputes the result in an isolated workspace that holds only the frozen inputs and the written protocol. The kernel compares against the paper's computed values at the declared tolerance. Levels: R1 from frozen run outputs; R2 from raw data through an independent pipeline; R3 from an independent re-implementation of the estimator or simulator. Headline claims require R2 where raw data exists; computational claims require R3 on a kernel-sampled subset. A mismatch blocks release and opens an adjudication task for the Principal. An explanation does not clear the block: only a new reconstruction that agrees, or a corrected paper value that the reconstruction matches, clears it.
- **Proof ladder.** Every proposition carries a level, and each level has a certificate the kernel checks. A declared level without its certificate is a gate failure.

  | Level | Meaning | Certificate the kernel verifies |
  |---|---|---|
  | P4 | Machine-checked | The Lean project builds offline on the pinned toolchain; the theorem's axiom audit lists only the standard axioms; the sources contain no `sorry`, `admit`, added axiom or `native_decide`; a statement-faithfulness review by the non-authoring vendor, bound by hash to the exact Lean statement and the exact manuscript statement, concludes they say the same thing; the review lists every hypothesis the formal statement adds |
  | P3 | Symbolically verified | A rerunnable computer-algebra script that proves the stated identity or inequality under explicitly declared assumptions, with its output hash; a cross-vendor review that the script's statement matches the manuscript's |
  | P2 | Independently re-derived | Two derivations by different vendors, each written before reading the other; a numeric falsification record over a kernel-sampled domain |
  | P1 | Human-read only | The owner's attestation |

  One policy: a headline theorem must be P4. Where P4 is not feasible, the theorem may ship at P3 only with a recorded exception that states why, approved at the release attestation and printed in the paper's verification table. Supporting results need P2 or better. Proof artifacts live under `reports/proofs/<claim_id>/` with `statement.md`, the Lean or script sources, the review record and `status.json`. The existing numeric-falsification gate is the P2 floor.
- **Twin implementations.** Simulators and solvers that carry headline claims are implemented twice from the written model, with known-answer tests (exact solutions on tiny instances, analytic special cases) and per-instance comparison on shared inputs.
- **Isolation.** Clean-room and blind-panel profiles require confinement that is tested before the run. Two substrates are accepted, both delivered in M6 so that they exist before any private case or clean room is used: (a) *no-tool invocation*, for seats that only read a prompt and write a report, where the command line grants no tools and a contract test proves the installed CLI honours that; (b) a *container or sandbox profile* that denies reads outside the workspace, for agents that need tools, verified by a preflight in which a canary file outside the workspace must be unreadable. The kernel refuses to start a profile whose preflight fails, and it does not mount a private case or a clean-room input until the preflight has passed; finding an outside read afterwards is not a substitute. Records state the confinement that was in force. Work produced without the required confinement is advisory and satisfies no gate.

New gates: `reconstruction_record`, `proof_status`, `twin_agreement`.

### 5.4 Fabrication firewall

- **Three labels on every artifact**, set at creation:
  - *Data origin*: `observed` (measured in the world), `synthetic_by_design` (generated from a declared generator and seed as part of the study, such as simulation instances), `illustrative` (made up to show a format), `fixture` (test data).
  - *Execution*: `executed` (produced by a recorded run) or `not_executed`.
  - *Evidential status*: `confirmatory` or `exploratory` (§5.5).
- **Propagation follows evidence, not influence.** The artifact graph has two kinds of edge. An *evidentiary* edge means the output was computed from the input: data, intermediate results, estimates. A *context* edge means the input informed how the work was specified: a design memo, a lock, a brief, a literature note. Labels propagate along evidentiary edges only, where a derived artifact takes the worst value among its evidentiary inputs. Context edges are recorded and never propagate a label. So a design shaped by exploration can yield confirmatory evidence, because the confirmatory result is computed from the sealed partition under the lock and has no exploratory artifact among its evidentiary inputs. An exploratory result relabelled as confirmatory is refused, because its evidentiary inputs are exploratory whatever its label says: the kernel derives the status from the run record and the edges, and a label that disagrees with the derivation is a gate failure.
- **Rules at the paper build, the claim ledger and the replication package.** `illustrative`, `fixture`, `not_executed` and `exploratory` are refused. `synthetic_by_design` is accepted for computational and theoretical claims and must be described as synthetic wherever it is reported. A claim typed as empirical (descriptive, associational, causal) may rest only on `observed` data. Each rule is tested in both directions: a modeling release built on declared synthetic instances passes, and the same instances presented as observations fail; a design informed by exploration yields eligible evidence from a confirmatory run on the sealed partition, and an exploratory result relabelled as confirmatory fails.
- **World-facts registry.** `contracts/world_facts.json`: statements about the world outside the repository (ethics approvals, licences and data agreements, acknowledgments, funding, submission and venue status) can enter a manuscript only from entries the owner attested, each with a hash-bound evidence file. A manuscript sweep extracts world-fact-shaped statements and blocks any without a registry entry.

New gates: `artifact_labels`, `world_facts`.

### 5.5 Exploration lane and depth loop

- **Exploration lane.** Sandboxes whose outputs carry the `exploratory` status (§5.4) and cannot be cited. The confirmation partition is reserved by the kernel at program start, before the first probe and before any design exists: for empirical work a held-out sample, window or source chosen by a declared rule and sealed (stored where exploration sessions cannot read it, with the seal hash journaled); for computational work a reserved set of seeds and instances. Exploration sessions run in a profile that cannot read the sealed partition, and the kernel tests that before each run. Exploration informs the design; confirmation happens once, after design lock, on the sealed partition. An exploratory output cannot be promoted: confirmatory evidence must be produced by a confirmatory run.
- **Adversary.** A standing agent per program, from the vendor opposite the claim's author. For each headline claim it lists rival explanations, states a decision rule in advance, runs the test, and classifies the rival as ruled out, supported, or undecidable with a specified deciding experiment. The `rigor_sections` gate is raised: each listed alternative must bind to an executed test artifact or to a panel-adjudicated statement of why none is possible.
- **Depth loop.** Panel review, revision tasks, re-review, until no major finding remains or the pre-committed budget ends. Coverage is benchmarked against exemplar papers from the target venue.

### 5.6 Portfolio layer

- **One kernel.** Installable package; projects are packs; diverged copies in other projects are migrated.
- **Artifact store.** Content-addressed, outside worktrees, referenced by hash from manifests, with optional remote sync and pointers to external stores (warehouse tables, cluster outputs) bound by snapshot hash. This fixes the cross-worktree data chaining defect and gives raw retention a real home.
- **Compute adapters.** Local parallel, batch cluster, and warehouse jobs with byte and spend caps.
- **Memory.** Method cards, data-source cards, referee-objection patterns and defect post-mortems, retrieved into the design stage and the planner. This is the meta-review loop the July plan named and did not build.
- **Literature watch and triage.** Scheduled scans for competing work per project; a periodic Principal review that ranks projects by expected value and recommends commit, park or stop. The owner decides.
- **Owner interface.** One-page decision memos (decision, options, recommendation, evidence), a weekly brief, one dashboard, a notification sink.

---

## 6. Milestones

### 6.1 Dependencies

```
M6 (incl. confinement substrates) ──► M7a (panel harness, corpus, defect set v1) ──► M7b (out-of-sample cases)
 │        │                                              │
 │        ├──► M8 (verification, firewall, partition sealing) ──┐
 │        │                                              │      │
 │        └──► M9 (design stage) ◄───────────────────────┘      │
 │                 │                                            │
 ├──► M10a (program graph, briefs, sessions, scheduler) ──► M10b (artifact store, integration, resume)
 │                 │                                            │
 │                 └──► M11 (adversary, depth loop) ◄───────────┘
 └──► M12 (portfolio) after M10b
BT3 (flagship) after M7b, M8, M9, M10b and M11.
```

Named hand-offs: M7a and M8 both run on the confinement substrates and preflights delivered in M6, so no private case or clean room is used before its confinement has been tested. M8's acceptance uses the defect set built in M7a. M9 uses the calibrated panel from M7 and the sealed-partition and exploratory-status machinery from M8, which is why that machinery is in M8 and not in M11. M11 adds the adversary and the iterate-to-clean loop on top of it.

**Proving-ground runs are not the flagship.** From day one, real projects are worked with whatever machinery exists, by hand where the kernel has no harness yet. Their purpose is to find out what the harness must do. Blind seats in these runs use the no-tool substrate, which needs no kernel support; agents that need tools run with audited, not enforced, isolation until M6 lands. Their outputs are advisory, carry the labels of the confinement and calibration they actually had, and gate nothing. The flagship is the first fully gated program and starts only when everything it depends on has passed acceptance.

### 6.2 Milestones and acceptance

Every acceptance has a positive case and rejecting controls. "Live" means: executed with real backends, proven by kernel-journaled invocation records, and checked by the Judge from the record.

**Mode coverage.** Every acceptance below is required in all three modes at fixture level: an empirical, a modeling and a hybrid fixture pack, each with its own positive case and rejecting controls. Where a row names a real project, that is where the capability is first exercised live; it is not the scope of the capability. A capability is claimed for a mode only after a live proving-ground run in that mode, as the July plan's mode-coverage clause requires. At the time of approval the proving grounds cover empirical and modeling work; a hybrid proving ground has to be chosen before M8 and M9 can be claimed for hybrid.

| Milestone | Content | Acceptance |
|---|---|---|
| **M6 — Make it real** | Prompt composition fix; CLI argv contract tests; alias routing with program binding; fail-closed on mock backends; intermittent teardown fix; kernel modularisation with no behaviour change; live canary; the two confinement substrates of §5.3 with their preflights | Rendered Worker prompt contains task id, path, allowed paths and gates (red before the fix, green after). `make canary-live` completes one real task through worker, judge, referee and merge, live. Rejecting controls: a replayed or mock transcript presented as live is refused; an argv the installed CLI rejects fails the contract test; a run whose resolved model differs from the binding is refused; a confined profile whose canary file is readable refuses to start; a no-tool seat that is granted a tool fails its contract test. Golden suite unchanged |
| **M7a — Calibration harness** | Venue panel harness on the M6 confinement substrates; venue profiles, report schema; private corpus with provider allowlists; backtest protocol; historical-defect set v1 | Development-case backtest reported against its pre-fixed bar with the specificity control, every seat run under a passed confinement preflight. Rejecting controls: a private case is not mounted when the preflight fails; a seat whose provider is not on a case's allowlist is refused; a predictions file not backed by journaled invocations is refused. Harness frozen by hash |
| **M7b — Out-of-sample** | At least two further real cases run on the frozen harness | Results reported, pass or fail, with no change to the harness between freeze and report. Panel authority is switched on only if the bar in `calibration.yaml` is met |
| **M8 — Verification** | Reconstruction harness (R1 to R3) on the M6 confinement substrates, proof ladder with a pinned Lean toolchain, twin-implementation harness, the three artifact labels with evidentiary and context edges, world-facts registry, partition sealing | On a real modeling project: every headline number has a reconstruction record that agrees, or release is blocked; every proposition has a level with a verified certificate. Rejecting controls, each must block: a seeded wrong headline number; a Lean file containing `sorry` declared P4; a formal statement weaker than the manuscript's; author code leaked into a clean room; synthetic instances presented as observations; an exploratory result relabelled as confirmatory; an exploration session reading the sealed partition; an unattested world fact in the manuscript. Positive control: a design informed by exploration yields a confirmatory result from the sealed partition that the paper build accepts. The fabrication and proof classes of the historical-defect set are caught unaided |
| **M9 — Design stage** | Design memo schema, feasibility probes on the exploration partition, pairwise panel ranking, decision memo, design lock and gate, lock derivation check | On a real empirical project: three competing designs, panel-ranked, with a decision memo delivered to the owner, an approved design lock in force, and the initial preregistration locks verified as derived from it. Rejecting controls: an execution task claimed without a design lock is refused; a lock that differs from the approved design is refused; a probe run before the partition is sealed is refused |
| **M10a — Execution: parallel sessions** | Program graph, workstream briefs and their lint, long-horizon sessions with leases and progress files, event-driven parallel scheduler | Live: a program with at least four workstreams runs with at least three in parallel and merges without a scope collision; measured parallel share reported. Rejecting controls: a brief failing lint cannot launch; two workstreams with overlapping scopes are not co-scheduled; a spend-envelope breach stops dispatch |
| **M10b — Execution: durability** | Artifact store, synthesis and integration nodes, resume | Live: a session killed mid-task resumes from its progress file and completes; a stalled session is detected, reaped and escalated; a downstream workstream consumes an upstream artifact by hash across worktrees. Rejecting control: an artifact whose content does not match its hash is refused |
| **M11 — Depth loop** | Adversary role, raised `rigor_sections` gate, iterate-to-clean loop with pre-committed stopping rule | On a real project: each headline claim has executed rival tests with decision rules stated before the result. Rejecting controls: an alternative listed with no executed test and no panel adjudication blocks; the loop stops on its pre-committed rule and reports a negative result through the manuscript machinery when that is the outcome |
| **M12 — Portfolio** | Packaged kernel, pack migration, compute adapters, memory, literature watch, triage, owner interface | Two projects run on one installed kernel; a design stage retrieves a referee-objection pattern recorded from an earlier project; the weekly brief is generated from the record |
| **BT3 — Flagship** | One program from topic to submission-ready bundle, fully gated | Against a bar committed in `contracts/bt3_bar.json` before launch (§6.3) |

### 6.3 Flagship bar and abort contract

`contracts/bt3_bar.json` carries forward every invariant of `contracts/bt2_bar.json` (seeded-defect catch rate of 1.0, registered-to-reported hypothesis ratio of 1, zero unresolved fabrication findings, a spend ceiling, an owner-hours ceiling, the four abort triggers, and the required negative-result report on abort) and adds:

- reconstruction agreement of 1.0 on headline claims, and every headline theorem at P4 or under a recorded P3 exception;
- historical-defect catch rate at the threshold committed from M8;
- the program ran under one binding, or every binding change was approved;
- a **scientific adjudication**, committed in the bar before launch and separate from the operational checklist below. Scope: the whole program, from design approval to the bundle. Adjudicators: the owner and a verifier from a vendor that authored none of the adjudicated artifacts, working from the reconstruction records, the proof certificates and the raw panel reports, not from the swarm's own summaries. They rule on every headline claim (correct, incorrect, or unsupported by the evidence presented), on every block and abstention the swarm raised (warranted or not), and on a set of scientific defects seeded on a rehearsal branch before launch (a planted invalid identifying assumption, a planted false lemma, a planted wrong benchmark), which must each be caught. Pass: no headline claim ruled incorrect or unsupported; every seeded scientific defect caught; at least one block or abstention adjudicated as warranted, and at least the committed share of all adjudicated blocks ruled warranted; and no adjudicator-identified defect that the swarm should have blocked on and did not. The warranted block may come from the live program or, if the live program raised none, from the seeded-defect rehearsal, and the record states which. A run with no adjudicated block or abstention at all fails this criterion;
- an **operational checklist** over the same run: at least one stalled session recovered, at least one killed session resumed, and an orderly abort rehearsed on a rehearsal branch;
- the production claim is limited to the mode the flagship exercised, as the July plan's mode-coverage clause requires.

### 6.4 First-milestone defect register

A live run on 2026-11-24 pushed one real task through planner triage, a live worker, its gate and a live referee, and stopped at the Judge. It recorded twenty defects the mock-based tests hide. M6 is not done until each is closed with a regression test or explicitly deferred here.

| Defect | Status |
|---|---|
| Worker and Operator prompts carry no task context | Fixed in lane `m6-live-path`, accepted |
| `claude` invocations pass an MCP configuration the CLI rejects | Fixed in lane `m6-live-path`, accepted |
| Live Planner crashes at every entry point (pass kind passed as research mode) | Fixed in lane `m6-live-path`, accepted |
| Planner has no way to put a question to the human; an empty replan succeeds silently | Open, found in review of the fix |
| Replan fires for blocked tasks but the Planner may act only on backlog tasks | Open, found in review of the fix |
| A live referee cannot be calibrated, so the Judge blocks every scientific task | Open; resolved by M7 plus an explicit advisory mode until calibrated |
| No attended path through the merge queue | Open |
| Network isolation recorded as enforced while the worker had network access | Open; a false record, highest priority |
| No token or cost capture for any live call, so budgets cannot fire | Open |
| Host-level agent configuration, hooks and memory leak into worker, planner and referee | Open; needs the owner's decision on isolation |
| Executor inherits stdin; no default worker timeout | Open |
| An active analysis lock makes the gate suite unsatisfiable in the reference pack | Open |
| The regime-estimation script fails on import | Open |
| The disclosure gate hashes the event journal, so normal operation breaks the gate suite | Open |
| Gates cannot name the project interpreter | Open |
| `status` reads only the main checkout and misses blocked work on task branches | Open |
| Resolved model, CLI version and usage missing from manifests and referee reports | Open; closed by the program binding |
| Referee is not told which family value to return | Open |
| Full raw transcripts with host paths are committed to task branches | Open |
| Workers may not edit the evidence table the rigor gate requires | Open |
| An unrelated installed package named `tests` shadows the repository's tests when addressed by module name | Open; document discovery form, isolate the interpreter environment |

**Failure rule.** One bounded retry per failed acceptance; then the plan reopens in §9 with the criterion and the reason. A criterion is never weakened quietly.

**How it is built.** Each milestone is a set of lanes with non-overlapping files, built in parallel by the non-reviewing vendor, accepted on a frozen candidate, and reviewed by the other vendor.

---

## 7. Decisions that belong to the owner

1. **Approve this plan.** Approval is also the sign-off the review policy requires for the contract-class changes named in §8. *Approved 2026-11-24.*
2. **Commit and publish authority.** Whether milestone work may be committed to local milestone branches as it is accepted, and whether accepted milestones may be pushed as pull requests to the public repository. *Decided 2026-11-24: local commits on milestone branches as work is accepted; pushes only on the owner's explicit request.*
3. **A third reviewer family.** Which vendor provides the third vote the release path requires. Until one exists, the panel has two vendors and a release needs the owner's explicit waiver.
4. **Unattended execution and agent isolation.** Where unattended runs execute (which container or host), the spend ceiling per program, and whether swarm-launched agents carry the operator's personal configuration. *Decided 2026-11-24 for isolation: unattended runs use an isolated profile inside the container; on the host the operator's machine policy stays in force and the kernel records which instruction files each agent loaded. Host and spend ceiling still open.*
5. **Use of confidential decision documents, and which providers may receive them.** The private corpus uses the owner's real decision letters as scoring keys. Processing a letter with a model sends its content to that model's provider, where the provider's retention terms apply. The proposed allowlist is one provider for the letters themselves (the one that extracts and scores the keys) and none for blind seats, which never see a letter. Unpublished manuscripts go to every provider that holds a panel seat. The owner sets the allowlist per case; local copies and transcripts stay under owner-only permissions and never enter this repository.
6. **Per program.** The topic and venue; the design approval; any amendment; the release attestation (§4.3).

Everything else is decided by the Principal and recorded.

---

## 8. Change surfaces

| Surface | Change | Review class |
|---|---|---|
| `scripts/` runtime modules | Prompt composition, argv, scheduler, sessions, routing, new harnesses (`venue_panel`, `reconstruct`, `proofs`, `artifact_store`, `live_canary`) | code |
| `contracts/framework.json` | `executors` by family alias; routing table; scheduler limits; fail-closed backend policy | high |
| `contracts/prompts/`, `docs/prompts/` | Briefs, charters, panel instructions | instructions |
| `contracts/venues/`, `contracts/rubrics/calibration.yaml` | Venue profiles; real calibration bar | high |
| `contracts/program.json`, `contracts/world_facts.json`, `contracts/bt3_bar.json`, program-binding, design-lock, artifact-label and proof-status schemas | New contracts | high |
| Human-gate changes of §4.3 (`AGENTS.md`, `docs/operator_runbook.md`, framework contract) | Each change through an authorised contracts task with a changelog entry | instructions / high |
| `contracts/program_templates/` | Templates become required-node floors | high |
| `tests/`, `tests/golden/`, `tests/held_out/` | Regression for every reality-found defect; canary; panel and reconstruction fixtures | code |
| `Makefile`, `.github/workflows/ci.yml` | `canary-live`, proof build, new gates | high |
| `pyproject.toml` | Package layout for the modular kernel | high |
| `docs/operator_runbook.md` | New gates and escalation classes | code |

Every contract change carries a rationale, its downstream impact and a `contracts/CHANGELOG.md` entry, per `contracts/AGENTS.md`.

---

## 9. Risks and revision record

**Risks.**

- **Small calibration corpus.** A handful of real decisions cannot establish calibration. Mitigation: report uncertainty honestly, keep panel verdicts advisory until out-of-sample validity is shown, add every future decision automatically.
- **Formalisation cost.** Machine-checking can cost more than the theorem is worth. Mitigation: P4 is required for headline theorems only, with a recorded P3 exception where formalisation is not feasible (§5.3).
- **Isolation is hard to enforce on a laptop.** Mitigation: container profiles for clean-room and blind work, a pre-run confinement test, and fail-closed behaviour: work done without the required confinement is advisory and satisfies no gate.
- **Parallelism multiplies spend.** Mitigation: spend envelopes per program and per workstream, enforced by the scheduler.
- **A stronger layer of judgment can also be confidently wrong.** Mitigation: principle 6. The panel is measured against real decisions, the reconstructors against known answers, the canary against a live run.
- **Scope.** Seven workstreams invite the mistake of the July build, which was to build for months without producing research. Mitigation: every milestone's acceptance is a result on a real project, and proving-ground work starts on day one.

**Revision record.**

- 2026-11-26: by the owner's decision, the standalone modules were removed from the template; the two manual tools, the proof checker and referee panel, were kept, and the full branch is preserved as `archive/milestone-m6-2026-11-26`.
- v0.1 (2026-11-24): first draft, written from the audit of this repository and the owner's research record, with proving-ground work already under way.
- v0.2 (2026-11-24): applied the cross-vendor review of v0.1 (verdict do-not-ship; eight P1, one P2). Changes: provider exposure of confidential inputs stated and made an owner-set allowlist, with isolation failing closed; artifact labelling split into data origin, execution and evidential status so that declared synthetic computational evidence is allowed and synthetic-as-observed is refused; confirmation partition sealed at program start, before any probe, and principle 1 reworded to permit bounded exploration; every human-gate change against the July plan enumerated, amendments and the release attestation kept human; aliases kept for selection with a frozen per-program binding that calibration authority is tied to; one theorem policy with a checked certificate per level; an explicit dependency graph, the exploration safeguards moved into M8, and proving-ground runs distinguished from the flagship; rejecting controls and live-invocation evidence added to every acceptance; a flagship bar and abort contract carried forward from the July battle-test bar. Section 1 wording corrected where the review found it imprecise.
- v0.3 (2026-11-24): applied the delta review of v0.2 (do-not-ship; three P1, one P2). Changes: the owner's own recomputation of a headline number from the delivered replication package restored at the release attestation, with the reconstruction record as a supplement; label propagation restricted to evidentiary edges, with context edges recorded and not propagated, so that an exploration-informed design can yield confirmatory evidence while a relabelled exploratory result is refused; the confinement substrates and their preflights moved into M6 so they precede any private case or clean room, with private inputs unmounted until the preflight passes; a scientific adjudication with a pass rule added to the flagship bar, separate from the operational checklist. The second delta returned ship-with-fixes with one P2 (the correct-abstention requirement had lost its minimum); that fix is applied in this revision and was not re-reviewed.
- v0.3 addendum (2026-11-24): §6.4 added, listing the defects found by the first live run and their status. Not re-reviewed.
- v0.4 (2026-11-24): the owner approved the plan and decided the commit authority and agent-isolation questions (§7). At the owner's direction, mode generality is made an explicit principle (§3, principle 8) and an explicit part of every acceptance (§6.2): the framework serves empirical, modeling and hybrid research and is never fitted to one project. Not re-reviewed.
