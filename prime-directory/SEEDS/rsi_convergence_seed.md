Founder and mathematical originator: Adrien D. Thomas | ProCityHub / GARVIS / Genesis X — Native AI | Indigenous-led, Treaty 6, Pelican Lake First Nation
Research date: 2026-12-22

# Rsi Convergence

[HYPOTHESIS] On a verified update R_next=R^beta C^alpha. Failed or ambiguous means hold R. Require positive R and accepted C. Predict monotone convergence for constant C and logarithmic half-life about 0.72 accepted steps.
[SOFTWARE_TEST] Run 005 initial 0.01,0.5,2,10,100 and C=0.5,1,2. All 300 closed forms passed rel 1e-15. Max relative error 4.44089063112977e-16, absolute 1.7763568394002505e-15. All 260 nonconstant steps strictly converged. Half-life 0.7202100452062782, observed 0.7202100452062781..0.7202100452062783. beta^10=6.610696135189598e-05, beta^20=4.370130339181068e-09. Max final relative distance 2.315433778043996e-08.
[SOFTWARE_TEST] Correction: R0=C=2 step 1 returned 1.9999999999999998. Drift 2.220446049250313e-16. Decimal replay max interval violation 1e-69. Max log residual 3.0531133177191805e-16.
[IDENTITY] For constant C, d=ln(R/C) gives d_next=beta d. Thus R_t=R0^(beta^t) C^(1−beta^t), unique fixed point C. For t>=1, d_t=d0/(F_(2t) phi+F_(2t−1)). Moving targets add ln(C_t/C_(t+1)) to the log recurrence. Substitution gives R_next=R^beta O^alpha A^beta B^(alpha^3).
[HYPOTHESIS] No deployed update or operational validation.
