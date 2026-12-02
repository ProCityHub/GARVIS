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

## Riemann track — Mirror–RSI Transform V1

Research candidate based on Adrien D. Thomas's Prime Mirror Transform, Lattice Law, RSI and Hypercube Heartbeat. The analytic identities below are verified by derivation. The RSI-weighted search objective is a research proposal. The Riemann hypothesis remains open.

### Source facts

The completed xi function is entire, its zeros are the nontrivial zeros of the Riemann zeta function, and it satisfies reflection and conjugation symmetry.

$
\xi(s)=\tfrac12 s(s-1)\pi^{-s/2}\Gamma(s/2)\zeta(s),
\qquad
\xi(s)=\xi(1-s),
\qquad
\xi(\bar{s})=\overline{\xi(s)}.
$

Thus $\xi(1-\bar{s})=\overline{\xi(s)}$. A hypothetical zero at $\sigma+i\tau$ has a reflected zero at $1-\sigma+i\tau$.

Sources: [NIST DLMF §25.4](https://dlmf.nist.gov/25.4), [NIST DLMF §25.10](https://dlmf.nist.gov/25.10).

### Exact derivation

For $s=\sigma+i\tau$, define $w=s-\tfrac12$ and the squared mirror coordinate $z=w^2$. Reflection makes $\xi(\tfrac12+w)$ an even entire function. Its Taylor series therefore gives an entire $H$ with

$
\xi(s)=H(z),\qquad
H(z)=\sum_{n=0}^{\infty}\frac{\xi^{(2n)}(\tfrac12)}{(2n)!}z^n.
$

The mirror residual is

$
M(s)=|s-(1-\bar{s})|^2=(2\sigma-1)^2
=4(\Re w)^2=2(|z|+\Re z).
$

The final equality follows from $|z|=|w|^2$ and $\Re z=(\Re w)^2-(\Im w)^2$. Hence $M(s)=0$ exactly when $\Re s=\tfrac12$, or equivalently $z\in(-\infty,0]$. Every $z$ has a complex square root, so the Riemann hypothesis is equivalent to every zero of $H$ lying on $(-\infty,0]$.

### Proposed RSI objective

Use the canonical state from the equations above. For a given positive verified $R_t$, the proposed objective is

$
\mathcal E_t(s)=|\xi(s)|^2+R_tM(s)
=|H(z)|^2+2R_t(|z|+\Re z).
$

A zero of $\mathcal E_t$ must be a zero of $\xi$ on the critical line. At any hypothetical off-line zero of $\xi$, the score is strictly positive. The objective can prioritize candidates near the line. A completeness check must count zeros independently of this objective. This proposal supplies no numerical RSI input or rule for deriving OAB inputs from a zeta computation.

### Prime Mirror connection and exact falsification control

For the first 96 primes indexed from zero, the canonical Prime Mirror pairs addresses by $J(n)=95-n$ and has defect $D_n=505-(p_n+p_{95-n})$. The [finite Prime Mirror test](../tests/test_genesis_millennium_prime.py) checks first-epoch defects and records failures of an endpoint-based generalization. Here, $w\mapsto-w$ is also an involution, and $w^2$ identifies each pair. A quantitative connection from the prime defects to the coefficients or zeros of $H$ remains unestablished.

Consider the entire control

$
F(s)=\left((s-\tfrac12)^2+\tfrac{15}{16}\right)^2+\tfrac14.
$

It has both reflection and conjugation symmetry. At $s=\tfrac34+i$, the squared coordinate is $z=-\tfrac{15}{16}+\tfrac i2$, so $F(s)=0$, $M(s)=\tfrac14$, and the corresponding penalized score is $R_t/4$. This exact counterexample rules out deriving the critical-line conclusion solely from those symmetries and the positive penalty. It concerns the control function.

### Proposed finite-height heartbeat

- **RAW_PRE**: Set the height, boundary conventions, source versions, precision, and independent counting and line-verification methods. Record source references and expected artifact hashes where available.
- **PREDICT**: Freeze the predicted total and on-line counts, counting multiplicity, and the acceptance criterion before computation.
- **ACT**: Obtain a certified total zero count in the strip and independently certify the on-line count. Use the RSI objective only to guide candidate search, if a verified state is available.
- **RAW_POST**: Preserve certificates, error bounds, boundary checks, inputs, and outputs with timestamps and source references. Keep the frozen prediction as a separate record.
- **DIFF**: Compare prediction and observation, and compute the difference between the total and on-line counts.
- **VERIFY**: Equal certified counts establish that all zeros in the covered region lie on the line. A certified positive difference flags off-line zeros in that region. Resolve ambiguous results with another observation and retain failures.
- **LEARN**: Record only verified conclusions with scope, per-stage latency, total latency, and SHA-256 for artifact integrity. Apply the canonical RSI update only with defined inputs and a verified heartbeat. Hold the current state on failed or ambiguous verification.

The algebraic control above is reproducible by substitution. The finite-height experiment is proposed and has no run results in this note.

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
