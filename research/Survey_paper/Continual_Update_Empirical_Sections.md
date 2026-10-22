# Continual updates as an empirical case study

Working manuscript sections, 19 September 2026. Formal outcomes are deliberately absent until the frozen matrix is executed. Protocol authority: `Experiment/config/charter_v1/analysis_spec.json`; live completion and access status: `Experiment/.research/STATE.json`.

## Motivation and contribution boundary

The useful lifetime of a driving world model extends beyond its initial evaluation. An update can improve prediction under a newly encountered interaction mechanism while altering responses that remain relevant when previous conditions recur. A continual-learning claim therefore needs to identify the component that changes, the knowledge carried between updates, and the conditions under which historical performance is reassessed. These questions connect adaptation and retention to the model's actual use in driving.

Our earlier survey, *From Foresight to Reactive Traffic Worlds*, organizes driving simulation evidence by demonstrated intervention dependencies, policy recurrence, and transportation scale [Xu2026ReactiveTrafficWorlds, Sec. II and Table IV; SSRN preprint]. The present study adds the update history of an evaluated configuration. The earlier classification is an acknowledged foundation, not a new contribution of this article. In particular, action-conditioned input does not by itself establish reactive surrounding traffic, and an encounter-level test does not establish network behavior or real-world safety.

Driving motion-prediction studies provide relevant component-level precedents. The CMP study [A10, Sec. 5 and Tables 1–2] evaluates adaptation and retained prediction accuracy with bounded memory. The task-free trajectory-prediction study [S02, Secs. III–IV and Figs. 2–3] distinguishes generalization before adaptation, adaptation after updates, and reassessment of earlier tasks. These are useful evaluation patterns; their open-loop trajectory errors do not themselves establish action-conditioned control or closed-loop safety retention. The present case study connects these questions through a fixed controller and an external traffic simulator. It is not a reproduction of either method or a new continual-learning algorithm.

## Controlled setting and model interface

The empirical setting is a SUMO ramp-merging encounter with two externally defined surrounding-vehicle response regimes, A and B. The environment advances at 0.2 s and an episode lasts at most 150 steps (30 s). The regime label is available to the evaluator and stream generator but is not supplied to the learned model, replay selection rule, or deployed planner. Matched development experiments established successful trajectories in both regimes for the current simulator configuration. This establishes local feasibility, not population-wide solvability or simulator realism.

The model observes eight object-state quantities, including ego state, longitudinal gaps, surrounding speeds, and an observable intent indicator. It consumes at most ten historical transitions and predicts a 15-step future under supplied ego commands. A 64-unit GRU learns surrounding-vehicle speed evolution; shared kinematic equations propagate ego motion and gaps. The model is consequently a hybrid action-conditioned object-state predictor. It does not learn a complete visual world, lateral traffic generation, or all hidden interaction variables. Hidden state is initialized consistently at the start of each available history; short histories and terminal tails are retained with explicit validity masks.

The fixed planner evaluates 20 predefined acceleration profiles over 3 s, uses the same gap-proxy objective for every method, and executes the first command before replanning. Requested and realized actions are logged separately. The objective is a declared planning surrogate, not a calibrated safety utility. Simulator collision, tailgating, abnormal removal, merge completion and timeout are recorded separately. Successful merging requires a completed merge without collision, tailgating, or abnormal removal.

## Update sequences and equal resource comparisons

E1 compares Frozen, Sequential, FIFO, and Reservoir in ABA, BAB, AAA, and BBB streams. A common M0 model and optimizer are copied to the methods before subsequent updates. The main retention comparison evaluates M1 on the initial regime before any return-stage training. The two stationary sequences provide controls for repeated updates without a regime change. Every updating method receives 1,000 updates per phase with a total batch size of 64. Each phase contains complete episodes up to a nominal target of 20,000 transitions, collected independently of the learned planner.

Data arrive in phase blocks and are admitted to the replay buffer before training on that phase. A replay batch combines 32 current-phase segments with 32 buffered segments; the buffer can include current-phase data. Thus the ratio is current-to-buffer, not old-to-new. Different historical exposure under FIFO and Reservoir is part of the intervention and is reported through draw-source counts. It cannot alone isolate the causal contribution of selection quality.

E1 uses a decimal 1 MB replay array budget. E2 repeats the two replay methods at 0.25 and 4 MB under ABA and BAB; its 1 MB reference is reused directly from E1. A 25-transition segment stores 26 eight-dimensional float64 observations, 25 float32 actions, and a Boolean validity mask, for 1,789 array bytes. The budget applies to these replay arrays. Current phase arrays, the archived stream, optimizer, audit metadata, evaluation cache and process memory are recorded separately. This experiment therefore evaluates a bounded replay payload, not a globally memory-bounded deployed system. When the admitted history fits in a large buffer, that condition is reported as an inactive capacity constraint.

## Prediction, control and inference

Each seed has 60 held-out prediction episodes and 60 closed-loop initial conditions per regime. Initial gap, relative speed and main speed retain their predefined uniform supports. Prediction origins are fixed every 15 steps. Gap error averages absolute front and rear gap errors over valid future steps, then averages origins within each episode and episodes within each regime. Origins from long episodes do not receive additional episode weight. Closed-loop success is the proportion of all predefined initializations completing a safe merge under the stated simulator indicators. Driving failures remain in the denominator.

Five fixed seed bundles, 61001–61005, define training, collection and evaluation randomness. Methods and checkpoints share evaluation panels within a seed; panel content is regenerated identically across replay budgets. The primary effects are E_gap(FIFO) − E_gap(Reservoir), in meters, and 100[S(Reservoir) − S(FIFO)], in percentage points, at M1 on the old regime. ABA and BAB receive equal weight within each seed before seed aggregation. AAA and BBB are reported separately. The analysis also reports each method's change from M0 and its performance in the new regime.

All pairings use episode and origin identifiers with matching validity masks. Prediction origins are not independent replicates. Percentile intervals use 10,000 paired seed-bundle bootstrap draws with a fixed analysis RNG. They describe variation of the joint training/data/panel bundle, not training randomness conditional on a single fixed test set. Five bundles provide limited precision; per-seed effects and success/failure discordant counts accompany the intervals. Neither nonsignificance nor interval overlap establishes equivalence or prediction–decision decoupling. The finite matrix is not extended to obtain significance.

Return-stage prediction curves are evaluated at 0, 250, 500, 750, and 1,000 updates; closed-loop return evaluations use the endpoints. The horizontal axis measures gradient updates after phase collection, not time spent driving online. No test-dependent early stopping, best-checkpoint selection, or unsubstantiated recovery-time threshold is used.

## Information ambiguity and interpretation

A separate development diagnostic compares matched A/B trajectories driven by shared commands. Strata depend exclusively on ten valid historical transitions, current observations, historical commands, masks, shared context, and the hidden-state initialization rule, with absolute tolerance 10^-6 and zero relative tolerance. Matched, already diverged, and unpaired or insufficient histories are retained. Future gap differences are outcomes of this diagnostic and never inputs or sampling labels. An observed intent indicator is not treated as proof that the latent response regime is identified.

Reanalysis of the existing diagnostic trajectories yields 160 matched-history origins, 702 diverged-history origins, and 774 unpaired or insufficient origins. These overlapping origins are dependent development examples, not an independent sample size or a bound on irreducible uncertainty. Their role is to constrain interpretation. Nonzero old-regime error can reflect incomplete information; an error increase after updates on a fixed panel remains an operational retention loss, but does not uniquely demonstrate erasure of a conditional mechanism. Post-policy information strata are not fixed causal subgroups across methods.

## Evidence boundaries and reproducibility

The experiment can reveal consistent improvements, conditional tradeoffs, no clear difference, or wide intervals. None of these outcomes is a protocol failure. Candidate-action regret is limited to the fixed simulator branches and the declared gap surrogate. The design does not identify a causal mediation path from prediction error through action selection to safety, and does not validate long-term fleet deployment, rare-event reliability or traffic-network performance.

E3 is deferred: the local project inventory contains literature describing INTERACTION but no verified licensed trajectory dataset for the proposed component study. No real-data transfer result is claimed. This limits external validity without preventing the controlled E1/E2 case study.

The reproduction package preserves source and configuration hashes, independent preformal evidence, raw episode identifiers and masks, checkpoints with optimizer and random-generator states, replay contents and generator state, resource counters, failures, and the append-only decision log. Formal access begins when formal samples are generated or read by the evaluator. The freeze is an internal reproducibility measure and is not described as independent preregistration.

## Claim–evidence–scope map

| Claim | Evidence class and location | Allowed scope |
|---|---|---|
| Intervention dependencies and traffic scale constrain claims | Prior survey U01, PDF pp.3–5 and 15; existing evidence card | Cited conceptual framework, not original continual-learning performance |
| Motion-prediction retention has direct driving-component precedents | A10 §5, Tables 1–2; S02 §III–IV, Figs.2–3 | Component-level literature evidence; no extrapolated closed-loop benefit |
| Both current regimes admit successful trajectories | Development `dev_exact_reference_20260918` | Tested initializations and finite candidate set |
| Current hybrid GRU has a usable in-domain diagnostic | Development `dev_sumo_adequacy_20260918` | One development seed; gap components do not improve uniformly |
| Some matched histories have differing futures | Development `.research/history_strata` and original trajectory archive | Descriptive ambiguity examples; no main-panel exclusions |
| Replay strategy changes predictive/decision retention | Formal E1/E2, pending full execution | Claim direction must follow the frozen results, including negative outcomes |
| The evidence transfers to real-world driving | Not established; E3 deferred | Explicit limitation |

Citation keys and source cards remain in the project registry. This drafting pass uses existing page-grounded extraction records; it does not claim a new full-paper reread of A10 or S02.
