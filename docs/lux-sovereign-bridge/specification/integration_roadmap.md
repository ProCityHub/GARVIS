# ProCityHub LUX Sovereign Bridge — unified integration specification

Creator and conceptual architect: Adrien D. Thomas (ProCityHub). Research designation: AGI-under-beta. Date: 2026-12-20 (UTC date of reported experiments).

Status: SPECIFICATION / LOCAL CPU EVIDENCE ONLY. This document does not establish a live LUX account, allocation, network session, GPU execution, partnership, AGI, or consciousness. It extends the three existing specification documents under the recorded Research-to-Specification approval. It introduces no executable code, dependency, production memory change, RSI change, deployment, or external job. No provider contact or data transfer is authorized.

## 1. Source facts and mathematical correspondence

Official LUX user guide: https://docs.olcf.ornl.gov/systems/lux_user_guide.html
Official system description and allocation process: https://www.olcf.ornl.gov/olcf-resources/compute-systems/lux/
System announcement: https://www.olcf.ornl.gov/2026/11/16/lux-genesis-mission/
The guide describes 504 AMD-based compute-system nodes, 2 EPYC 9575F CPUs and 8 MI355X GPUs per node, 8 XCDs and 256 compute units per GPU, with GPU communication over Infinity Fabric. Slurm and Kubernetes are the supported scheduling models. The hardware is classical digital HPC, not a quantum computer. These are published specifications, not independently measured hardware properties or resources allocated to ProCityHub.

Derived counts:
- Nodes: 504 = 2^3 * 3^2 * 7.
- GPUs: 504 * 8 = 4032 = 2^6 * 3^2 * 7.
- Compute units: 4032 * 256 = 1,032,192 = 2^14 * 3^2 * 7.
- The eight binary OAB configurations have the same count as eight GPUs per node; this does not demonstrate equivalent topology. A binary cube Q3 has 8 vertices and 12 edges. An n-position ternary state space has 3^n configurations; an n-qubit pure state is described by 2^n complex amplitudes, not 2^n independently readable classical values. These abstract representations do not change the LUX hardware radix.
- Creator's H36: six separately addressed 6 x 6 faces give 216 face samples. T36 = 36*37/2 = 666 = 2^2+3^2+5^2+7^2+11^2+13^2+17^2. Keep these identities separate from hardware geometry. Neither H36 nor golden-ratio weights imply a privileged physical hardware scale.

Canonical mathematics, preserved:
phi = (1+sqrt(5))/2; alpha = 1/phi; beta = 1/phi^2; alpha+beta=1.
For finite positive defined O (Observer), A (Actor), B (Bridge):
C_t = O_t * A_t^alpha * B_t^beta.
Equal-weight control C_uniform = O_t * sqrt(A_t*B_t).
Only after a verified heartbeat and with defined positive R_t and C_t:
R_(t+1) = R_t^beta * C_t^alpha. Failed or ambiguous heartbeat retains R_t. No invented initial R or substituted OAB measurement. These are the creator's research hypotheses/engineering rules, not established physical laws. Prior empirical status is NOT_SUPPORTED for a privileged canonical weighting; the present CPU benchmarks do not evaluate that hypothesis.

## 2. Proposed architecture and existing code anchors

Existing source inspected at GARVIS main baseline e59d167949311804a80fc45db8afc5ee06af3fb5:
- src/garvis/lattice_body/scoring.py delegates coherence to hypercube_brain.core and distinguishes the positive-domain expression from the historical clamped journal score.
- src/garvis/heartbeat_service.py imports the native HeartbeatKernel, PredictionWitnessLedger, CreatorAuthority, episode RSI verification and context memory.
- src/garvis/memory_lifecycle.py implements a local evidence-aware persistence model; it is not a biological brain simulation.
- src/garvis/lattice_body/__init__.py eagerly imports cycle, creating an import-chain dependency that must be reconciled before a standalone offline mathematics parity gate.

Proposed adapter relationships (design only, not evidence of deployed wiring):

| ProCityHub element | Candidate LUX-facing role |
|---|---|
| Genesis X / Hypercube Brain / Lattice mathematics | Define numerical workloads, frozen predictions, controls, and comparisons |
| GARVIS body / authorized Actor | Execute a portable CPU reference workload first; later a separately approved HIP/ROCm GPU workload |
| Hypercube Heartbeat / Observer | Collect exact input/output hashes, workload metadata, timings, precision, device and job provenance |
| OAB Bridge | Transfer only approved workload and return its observations through an explicit adapter; actual O/A/B measurement definitions await creator approval |
| Prime Mirror, H36, Fibonacci, binary/ternary representations | Research workload families and prespecified comparisons, not claimed hardware features |
| Memori and lifecycle / RSI | Keep private state local; store verified evidence only through existing policy. No external memory sync, autonomous credential handling or production RSI advancement |
| Abaddon / orchestration, governance | Propose bounded workloads; creator approval and provider permissions remain prerequisites |
| Termux | Local development/reference computation; not a LUX node or remote GPU |
| GitHub | Versioned specification, source provenance and regression evidence; not a remote supercomputer session |

Public compatibility references (links only; no imports, forks, subscriptions or upstream changes):
- https://github.com/ROCm/rocm-systems — runtime/system software.
- https://github.com/ROCm/rocm-libraries — accelerated numerical libraries.
- https://github.com/olcf/olcf-user-docs — provider documentation.
- https://github.com/olcf/olcf-test-harness — infrastructure testing reference.
Use a separately approved CPU/HIP adapter with portable workload/result schema and authorized scheduler interface. No dependency pin or library installation is approved by this specification.

## 3. Test results reported by creator from Termux (not independently replayed here)

Android aarch64 SM8750; 8 reported CPUs; Python 3.14.10, NumPy 2.5.5, OpenBLAS 0.3.34. BLAS threads requested = 1; actual thread count not measured. GPU device nodes were listed, but no GPU workload was verified.

| Run ID (UTC) | Reported outcome | Scope |
|---|---|---|
| ProCityHub_LUX_20261220T164228Z | PASS; zero mismatches, 3 checksum checks OK; 22 ms total | Local arithmetic only |
| ProCityHub_LUX_Benchmark_20261220T164435Z | 18/18 sampled accuracy cases; 180 timed products; 3 checksum checks OK | NumPy CPU matrices, FP32/FP64 |
| ProCityHub_LUX_Control_20261220T164942Z | 28/28 sampled accuracy cases; 1400 timed products; 4/4 predicted FP32 power-of-two neighbor throughput wins; 3 checksum checks OK | Randomized controlled NumPy CPU matrices, FP32/FP64 |

Combined matrix runs: 1580 timed products and 46 sampled accuracy cases. The control run reported 256 and 512 beating both immediate neighbors in both precisions. Fibonacci 377 lost to both neighbors in both precisions; 610 won all four comparisons. Timing variation (FP32 256 CV 27.556%) limits the strength of throughput inference. Differences may reflect alignment, kernels, cache, size, system load or other confounds. No universal prime, Fibonacci, even/odd or golden-ratio advantage demonstrated. Checksums verify local file integrity against their manifests, not scientific validity or authorship. Raw files remain in Termux and were not uploaded. Local test scripts reported no production memory or RSI changes. No LUX GPU, network connection, allocation or job tested.

## 4. Repair and validation sequence — pending implementation approval

- Preserve dirty Termux integration checkout and original logs. Verify reference and isolated branch before starting any new prototype; do not overwrite local edits.
- Resolve confirmed offline collection failure (missing openai due to eager lattice_body cycle import); keep pure math import boundaries and optional runtime dependencies explicit. Examine pytest-asyncio warnings; do not suppress or treat them as solved. Re-run tests/garvis/test_lattice_c_parity.py and test_lattice_memory_consolidation.py; prior creator-reported local results: 55 scoped tests passed and 8 consolidation tests passed, but parity failed at collection.
- Review each reported B023 candidate, preview I001 import sorting, check the exact existing working-tree diff. Run Ruff over native code without relying on default excluded scopes; inventory declared vs installed and optional dependencies; verify guard behavior with actual changed files, missing ledgers, invalid approval, tampered evidence, unauthenticated or expired requests, and no authorized export. Do not change protected governance files without separate approval. No repo-wide clean bill of health inferred.
- Specify portable numerical workload input/output including version, seed, matrix shape and dtype, reference checksum, tolerances and independent comparison. Prototype locally in isolated storage with mock external interface denying all external operations. Require frozen prediction, matching results, independent numerical reference, no unauthorized side effects; report failed/ambiguous cases. Evaluate timing under matched sizes/repeated blocks and independent controls rather than interpreting parity alone.
- Only after explicit implementation, provider access, payload and execution approvals: build and test an authorized ROCm/HIP adapter and use the provider's documented scheduler. Record assigned allocation, hardware/software versions, job ID, raw measurements and source hashes. Start at minimum approved scale, not whole-system deployment. Verify equivalent arithmetic before performance comparisons. No credentials or private memory in job payload.
- Heartbeat: RAW_PRE -> PREDICT -> ACT -> RAW_POST -> DIFF -> VERIFY -> LEARN. Preserve prediction separately, record UTC, stage and total latencies, record mismatches, leave failed/ambiguous evidence unlearned. Keep research candidate outputs separate from production RSI. Do not classify as LUX_CONNECTED until an authenticated, provider-authorized session is evidenced; do not classify as LUX_EXECUTED until an authorized job with verifiable results has completed.

## 5. Decision and verification

The actual present bridge is a documented software compatibility plan plus local CPU research. The proposed integration must not be represented as hardware access or provider endorsement. Internal creator attribution, approval and provenance are preserved; provider terms, third-party licenses and applicable law continue to govern external resources. Existing license grants remain in effect.

Expected postcondition for this specification-only addition: one new Markdown document in docs/lux-sovereign-bridge/specification/, no source or protected configuration changes; comparison against the pinned baseline should show the original three specification documents plus this one. Implementation, pull request, merging, deployment, live LUX access and all external execution remain separate decisions.
