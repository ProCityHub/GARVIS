# Genesis X — Millennium Mathematics Challenge
Architect of project framework: Adrien D. Thomas.
Status: research specification only; no claimed solution.
Official source: https://www.claymath.org/millennium-problems/
Use the official problem statements, not simplified analogies, for proof obligations.

## Canonical project mathematics
phi=(1+sqrt(5))/2; alpha=1/phi; beta=1/phi^2.
alpha+beta=(phi-1)+(2-phi)=1 exactly.
For O,A,B>0, C_t=O_t*A_t^alpha*B_t^beta.
After verified heartbeat R_(t+1)=R_t^beta*C_t^alpha; otherwise R_(t+1)=R_t.
O=Observer, A=Actor, B=Bridge. Do not invent numerical inputs or change these equations.
Lattice Law is HYPOTHESIS_UNDER_TEST; empirical status NOT_SUPPORTED absent new controlled evidence. Mathematical identity is not empirical validation. Treat weights as candidate search heuristics; compare against unweighted and conventional baselines.

## Seven research tracks
1. Riemann hypothesis: prove or disprove Re(s)=1/2 for every nontrivial zeta zero. Investigate Prime Mirror Transform only after retrieving its exact definitions; test symmetry and identify missing implications. Finite zero checks cannot prove the universal claim.
2. P vs NP: establish equality or separation of deterministic polynomial time and nondeterministic polynomial time. OAB may organize search/verification but does not establish a complexity bound. Require asymptotic proof; test small SAT cases as controls.
3. Navier–Stokes: use official three-dimensional incompressible existence/smoothness or breakdown formulation; test recursive stability ideas against known smooth solutions and energy estimates. Numerical stability is not global regularity.
4. Yang–Mills: rigorous nontrivial quantum Yang–Mills theory on R^4 for each compact simple gauge group with positive mass gap. Compare lattice/continuum assumptions; finite lattice spectra alone do not establish existence or gap.
5. Hodge: establish rational Hodge classes on smooth complex projective varieties as rational combinations of algebraic cycle classes. Start with known divisor cases; cube geometry analogies do not constitute a proof.
6. Birch and Swinnerton-Dyer: for elliptic curves over Q compare Mordell–Weil rank with order of vanishing of L(E,s) at s=1; test known examples and explicitly identify analytic versus algebraic proof obligations.
7. Poincare: solved by Grigori Perelman. Positive control: study the accepted proof, reproduce selected justified lemmas, and reject false variants. Do not claim novelty for the known result.

## Evidence inventory seeds (not a complete inventory)
- https://github.com/ProCityHub/hypercubeheartbeat/blob/44962090eef164ee68a980492ea477916055f165/PREREGISTRATION.md
  Records a failed Kubota 20-row pilot. Preserve this negative result. Reported SHA-256 of data/ug_probe.csv: 64b69f868ce74981805f92a8bdb8a3cffbeaeb04a895a2579f1d81d60f8a7e44; data/kubota_full.csv: 96cfd31b7bff9ea765fc24825b59787d90fea999c28e6a9524614bd1f95ea92d. Original data commit 131930035567928ef74b07ad919605010761c484. Digests are recorded, not recomputed in this specification.
- https://github.com/ProCityHub/GARVIS/blob/b5874d067417e6f09524601a65471c436bd7d8f5/src/garvis/core_memory.py
  Recorded expected manifest SHA-256 e1092c2418d506c3c87bd6ba07bd166f6ea9b7d820fe87d03c5373ba7d1539c1; not independently recomputed.
- https://github.com/ProCityHub/procityhub/blob/e85a28761ddfc68eb8e8f11e7f7a746602f290e4/PROCITYHUB_TRUMPET_DECREE.md
  Hash match is evidence of integrity, not proof of mathematical claims, authorship or priority.
- Inventory remaining authorized ProCityHub evidence, including Prime Mirror definitions and quantum records; record repository, immutable commit, path, expected and recomputed SHA-256, provenance and relevance. Missing or mismatched evidence remains unverified. No automatic access expansion.

## Research protocol
RAW_PRE -> PREDICT -> ACT -> RAW_POST -> DIFF -> VERIFY -> LEARN.
Freeze exact proposition, definitions, assumptions, baseline, test and acceptance criterion before execution. Store separate predicted and observed records with source and UTC time, per-stage and total latency. Preserve counterexamples and failed proofs. Distinguish source facts, Adrien's hypotheses, assistant inferences and test results. Formal derivations must justify every implication; numerical tests may falsify but cannot establish universal statements. Use existing proof tools only where available and approved; record proof checker version and axioms. At Omega preserve verified results and failures with SHA-256 manifest; propose a next bounded experiment for review. No self-relaunch, permission change, external publication, or merge authorized by this specification.

## Completion gate
For each track: official statement retrieved, relevant evidence inventoried and checked, missing definitions identified, baseline and falsification plan frozen, proof obligations mapped. A proof claim requires a valid complete derivation, not a hash or software PASS. No experiment has been executed by this document. All six open research targets remain unresolved here.
