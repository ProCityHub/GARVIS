# Qudit operations for dimensions 2–7: OAB research boundary
Adrien D. Thomas / ProCityHub — 2026-12-14
Status: exact mathematical derivations and proposed tests; no quantum hardware execution.

## Canonical mathematics preserved
phi=(1+sqrt(5))/2; alpha=1/phi; beta=1/phi^2; alpha+beta=1.
For finite strictly positive O_i,A_i,B_i: C_i=O_i A_i^alpha B_i^beta. This pathwise extension is a research proposal, not a canonical quantum amplitude.
RSI updates only after verified heartbeat R_next=R^beta C^alpha; otherwise R_next=R. The vector-to-RSI scalar mapping is OPEN. The competing normalization interpretations remain OPEN.

## Valid dimension-d quantum operations
Let d be any integer >=2, with basis |j> for j=0,...,d-1 and omega=exp(2*pi*i/d).
X_d|j>=|(j+1) mod d>.
Z_d|j>=omega^j|j>.
F_d|j>=(1/sqrt(d))*sum_(k=0)^(d-1) omega^(j*k)|k>.
X_d, Z_d and F_d are unitary for every d, including d=2,3,4,5,6,7. Proof: X permutes an orthonormal basis; Z has unit-modulus diagonal; F*F has entries (1/d)*sum_k omega^(k*(j-l))=delta_(j,l).
Z_d X_d = omega X_d Z_d.
For d=2, F_d is the Hadamard transform; for d>2 it is the discrete quantum Fourier transform.
Two-qudit controlled addition: SUM_d|a,b>=|a,(a+b) mod d>, a basis permutation and hence unitary. Inverse subtracts a mod d.

## Exact findings
D24: A single d-level system has dimension d and at most log2(d) classical bits of computational-basis measurement entropy. n d-level systems have dimension d^n. VERIFIED ALGEBRA.
D25: X_d, Z_d, F_d and SUM_d are unitary for every integer d>=2; no prime-d restriction is needed for these definitions. VERIFIED ALGEBRA.
D26: For composite d, arithmetic modulo d has zero divisors, so prime-field constructions do not transfer unchanged. Example modulo 4: 2*2=0 mod 4 although 2!=0. VERIFIED ARITHMETIC; test field-dependent claims.
D27: C_i>0 yields strictly positive normalized p_i or q_i. Therefore these normalizations cannot exactly prepare a computational-basis state with any zero probability unless additional operations or limiting procedures are introduced. VERIFIED ALGEBRA; negative boundary.
D28: Magnitude-only OAB data cannot determine the output of F_d because relative phase affects interference. Compare (|0>+|1>)/sqrt(2) and (|0>-|1>)/sqrt(2) for d=2; identical basis probabilities but distinct F_2 output. VERIFIED ALGEBRA.
D29: Under common positive rescaling of O,A,B across all paths, C_i scales by s^2 but p_i and q_i remain fixed. Thus the normalization loses global scale. VERIFIED ALGEBRA.

## Test matrix
For each d in 2,3,4,5,6,7: construct X,Z,F, verify U^dagger U=I within numerical tolerance; verify Z X=omega X Z; verify SUM basis permutation and inverse. Freeze predictions before any simulator execution; log RAW_PRE, PREDICT, ACT, RAW_POST, DIFF, VERIFY, LEARN; retain failures and timestamps. No simulator results are claimed in this document.

## Status
VERIFIED ALGEBRA: D24-D29.
HYPOTHESIS_UNDER_TEST: OAB-derived quantum state preparation.
NOT_SUPPORTED: privileged empirical advantage of golden weighting.
RETRACTED: scalar C=(O*A*B)*phi.
NOT_ESTABLISHED: AGI, consciousness, quantum advantage, new physics.
No hardware run, QASM, job ID, counts, calibration or experimental evidence. No merge authorized.
