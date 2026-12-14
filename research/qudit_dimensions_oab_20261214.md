# Quantum state dimensions and OAB research — 2026-12-14

Author attribution: Adrien D. Thomas, ProCityHub / GARVIS. Research note; no quantum experiment performed.

## Terminology
A d-level quantum system is a qudit with orthonormal computational basis |0>,...,|d-1>. d=2 qubit; d=3 qutrit; d=4 ququart; d=5 ququint (less standardized); d>=2 generally d-level qudit. Quantum state |psi>=sum_i a_i|i>, with complex a_i and sum_i |a_i|^2=1. Measurement probabilities are |a_i|^2. Global phase is physically irrelevant; relative phases matter. A d-level system has log2(d) bits of maximum computational-basis measurement entropy. An n-qudit register has dimension d^n.

## Canonical OAB, unchanged
phi=(1+sqrt(5))/2; alpha=1/phi; beta=1/phi^2; alpha+beta=1.
C_i=O_i A_i^alpha B_i^beta for finite positive inputs is a proposed pathwise extension, not a quantum amplitude definition. The three-state propagation interpretation and vector-to-RSI mapping remain open. RSI R_next=R^beta C^alpha only after verified heartbeat; otherwise unchanged.

## Candidate mathematical bridge, NOT adopted
For d paths, define positive C_i. Two distinct classical distributions can be considered: p_i=C_i/sum_j C_j and q_i=C_i^2/sum_j C_j^2. A normalized quantum ket could be *constructed* from magnitudes sqrt(p_i) or sqrt(q_i), but phases theta_i would still have to be independently specified: a_i=sqrt(p_i) exp(i theta_i). This construction is a hypothesis, not a physical correspondence or validated quantum dynamics. No normalization or RSI scalar mapping selected.

## Exact results and falsification
1. Hilbert-space dimension of n identical d-level systems is d^n. Test by tensor-product basis enumeration.
2. d=4 and two qubits both have dimension 4, but a single ququart does not have an intrinsic two-qubit tensor factorization. Test claimed gate equivalence only after defining an encoding and accessible controls.
3. For positive C_i, q_i/q_j=(p_i/p_j)^2. Test with explicit synthetic fixtures. Equal distributions iff all C_i equal.
4. A positive OAB vector cannot encode relative quantum phases: states (|0>+|1>)/sqrt(2) and (|0>-|1>)/sqrt(2) have the same computational-basis probabilities but differ after a Hadamard transform. Test with exact matrices or simulator.
5. Scaling all O_i,A_i,B_i by s>0 multiplies each C_i by s^2, leaving both p and q invariant. Test numerical scaling and retain raw C values.

## Status ledger
VERIFIED ALGEBRA: state dimensions, normalization identities, phase counterexample, scaling.
HYPOTHESIS_UNDER_TEST: using OAB candidate values as inputs to a quantum state preparation model.
NOT_SUPPORTED: privileged golden weighting advantage.
RETRACTED: C=(O*A*B)*phi.
NOT_ESTABLISHED: quantum advantage, AGI, consciousness, new physics.
No hardware run, QASM, calibration, job ID, or measurement counts exist for this research note. No operational RSI update.
