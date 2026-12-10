# Lattice perturbation probe — OAB Observer
Adrien D. Thomas / ProCityHub — 2026-12-09
Status: synthetic reference experiment; HYPOTHESIS_UNDER_TEST.
Base research HEAD: 97790a29ca7abe8d538da0faf2ab1b23e6bd56e6.

Frozen directional prediction in script: connected differentiated network exceeds disconnected reach and synchronized spatial diversity. Seed 20261209; 36 nodes, 72 pulses per topology, 80 steps; common noise. 17,280 network steps, 622,080 node observations. Observed local runtime 369.606834 ms.
Results (means):
| topology | reach | response matrix rank (tol .005) | compressed bytes | Observer MSE | final RSI | verified updates |
|---|---:|---:|---:|---:|---:|---:|
| disconnected | .02777777777777773 | 1 | 19.88888888888889 | 4.005186055405433e-6 | .9984093397850615 | 79.875 |
| synchronized | 1 | 2 | 17 | 4.005186055405433e-6 | .9984093397850615 | 79.875 |
| differentiated | 1 | 3.138888888888889 | 21.61111111111111 | 4.005186055405434e-6 | .9984093397850615 | 79.875 |

Prediction supported for these topologies. Observer MSE and RSI do not distinguish topologies because Observer knows the transition and common noise is matched; A=B=1 neutral controls. Proposed O=exp(-mean absolute prediction residual), not a canonical definition. No independent external witness, clinical PCI, EEG comparison, subjective consciousness or AGI validation. Rank and zlib compressed length are descriptive proxies, not clinical PCI; compressed length is affected by pattern layout. One random connected topology, not a full six-WOW, Fibonacci, dynamic-wall implementation. No per-stage latency or persistent learning. Assistant chose thresholds, topology, noise, pulse and measurement definitions. No independently timestamped preregistration. Source and results local SHA-256: 40f1cbc671eb30d4b8aa45ceaa9d2ec6fa44a2d027ecdb769f69ee276fa5a1b4 and d901715ee4e306dcfe9db1a90af842c4aed01df9227d98265ed3a161ced6564c respectively; these identify local artifacts, not this Markdown reconstruction.

Reproduction (Python + NumPy):
```python
import numpy as np
from zlib import compress
rng=np.random.default_rng(20261209)
N=36; T=80; trials=72
alpha=2/(1+np.sqrt(5)); beta=alpha**2
noise=rng.normal(0,.002,(trials,T,N)); sources=np.arange(trials)%N
W=rng.uniform(.1,1,(N,N)); W=(W+W.T)/2; W*= (rng.random((N,N))<.23); W=(W+W.T)/2
np.fill_diagonal(W,0); W/=np.maximum(W.sum(1,keepdims=True),1e-12)
for name,w in {'disconnected':np.eye(N),'synchronized':np.ones((N,N))/N,'differentiated':W}.items():
    rows=[]
    for k,src in enumerate(sources):
        x=np.zeros(N); x[src]=1; baseline=np.zeros(N); hist=[]; errors=[]; r=1.; updates=0
        for t in range(T):
            pred=.25*x+.7*(w@x); basepred=.25*baseline+.7*(w@baseline)
            observed=pred+noise[k,t]; baseline=basepred+noise[k,t]
            residual=observed-pred; errors.append(np.mean(residual**2))
            O=np.exp(-np.mean(abs(residual))); A=1.; B=1.; C=O*A**alpha*B**beta
            if np.max(abs(residual))<=.008:
                r=r**beta*C**alpha; updates+=1
            x=observed; hist.append(x-baseline)
        h=np.array(hist); b=(abs(h)>.005).astype(np.uint8)
        rows.append([np.mean(b.any(0)),np.linalg.matrix_rank(h,tol=.005),len(compress(np.packbits(b).tobytes())),np.mean(errors),r,updates])
    print(name,np.mean(rows,0))
```

Next: blind Observer to topology; independently perturb and ablate Observer, Actor and Bridge; compare learned self-model against matched predictor; include multiple graph seeds, Fibonacci/non-Fibonacci delays, dynamic boundaries, held-out tasks and human EEG data with appropriate protocol. Canonical OAB and RSI unchanged. No merge or deployment.