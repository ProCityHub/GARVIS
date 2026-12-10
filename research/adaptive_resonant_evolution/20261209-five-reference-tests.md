# Adaptive Resonant Evolution — five reference tests
2026-12-09 | Adrien D. Thomas / ProCityHub | HYPOTHESIS_UNDER_TEST
Base: adbf5672f8ae669f531737d588bfac014b447bfe

These are synthetic reference tests, not GARVIS runtime or consciousness validation. Canonical OAB/RSI unchanged. Parameters, seed and test designs selected by assistant. No merge or deployment. Predictions (directional hypotheses): evidence beats misleading preference; independent witnesses reduce false majority; golden RSI tracks a step faster; reversible ancestry reconstructs; adaptive delay beats fixed delays in mixed periodic data. Predictions were specified in code before observations; no independently timestamped preregistration or per-heartbeat timings. Total measured local execution 54.817065 ms (not a benchmark). No claim of universal superiority. Evidence scores are generated with access to synthetic truth; correlated witness case is deliberately perfectly correlated; ancestry is arithmetic reconstruction, not proof of authorship. Delay selection uses training segment only; evaluation uses later samples of same trajectories, not new trajectories. Tests do not implement the full 36-grid lattice.

## Observed results
1. Attraction vs evidence: 472/10000 preference choices correct; 9361/10000 evidence choices correct.
2. False majority: 168/10000 independent witnesses vs 2006/10000 fully correlated witnesses, six witnesses, threshold four.
3. RSI log-space unit step, 1% tolerance: golden alpha 5 updates (0.9918693812442166); equal alpha 7 (0.9921875). O=C, A=B=1; all updates assumed verified.
4. Ancestry: 1000/1000 six-variable integer states reconstructed by triangular transform; alternative cyclic sum matrix rank 5/6.
5. Adaptive delays: 1000/1000 true periods selected (6 or 8); held-out MSE adaptive 0.020023433911315454, fixed 8 1.0539631178832214, fixed 6 0.9875385975324402.

## Reproduction
Python 3 with NumPy. Seed and draw order below. Timing varies.
```python
import numpy as np
rng = np.random.default_rng(20261209)
alpha = 2/(1+np.sqrt(5))
n = 10000
truth = rng.integers(6,size=n)
pref = rng.normal(size=(n,6))
pref[np.arange(n),(truth+1)%6] += 2
evidence = rng.normal(size=(n,6))
evidence[np.arange(n),truth] += 3
print([int((p.argmax(1)==truth).sum()) for p in (pref,evidence)])
bad = rng.random((n,6)) < .2
shared = rng.random(n) < .2
print(int((bad.sum(1)>=4).sum()),int(shared.sum()))
def lag(a):
    x=0
    k=0
    while abs(1-x)>.01:
        x=(1-a)*x+a
        k+=1
    return k,x
print(lag(alpha),lag(.5))
x=rng.integers(-100,101,(1000,6))
y=x.copy()
y[:,1:]+=x[:,:-1]
z=y.copy()
for i in range(1,6):
    z[:,i]-=z[:,i-1]
print(int(np.all(z==x,axis=1).sum()),int(np.linalg.matrix_rank(np.eye(6)+np.roll(np.eye(6),1,axis=1))))
period=rng.choice([6,8],size=1000)
seq=rng.normal(size=(1000,8))
v=np.array([[seq[i,j%p] for j in range(96)] for i,p in enumerate(period)])+rng.normal(0,.1,(1000,96))
lags=np.array([1,2,3,5,6,8,13])
train=np.array([np.mean((v[:,16:48]-v[:,16-l:48-l])**2,axis=1) for l in lags]).T
choice=train.argmin(1)
test=np.array([np.mean((v[:,48:]-v[:,48-l:96-l])**2,axis=1) for l in lags]).T
print(int((lags[choice]==period).sum()),float(test[np.arange(1000),choice].mean()),float(test[:,5].mean()),float(test[:,4].mean()))
```
Next: compare on noisy drifting and nonperiodic held-out environments; test false rejection, independent source provenance, and equal resource budgets. No persistent RSI update.