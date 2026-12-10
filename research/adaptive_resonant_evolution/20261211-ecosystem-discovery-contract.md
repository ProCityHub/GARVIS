# Recursive discovery: ecosystem placement and uncertainty test
Adrien D. Thomas / ProCityHub — research hypothesis, not a consciousness determination.
Parent checkpoint: ede3d86d482bf8ad2a98392b36a49e0ca4face67.

## Proposed ecosystem ownership
Based on accessible organization inventory (34 repositories returned) and README inspection of GARVIS, procityhub, hypercubeheartbeat, AGI and Memori:
- ProCityHub: canonical mathematical definitions and governance; refer to existing definitions, do not fork them.
- HypercubeHeartbeat: research protocol, frozen prediction contracts, negative outcomes and retractions.
- GARVIS / Genesis X: controlled runtime discovery coordinator, evidence routing and OAB interfaces; research prototype first.
- AGI: independent generalization evaluation and ablation benchmarks.
- Memori: optional persistence adapter, not authority or truth; preserve third-party provenance and license.
No changes to those downstream repositories in this checkpoint. Repository-wide code audit not performed.

## Recursive discovery contract (proposed)
RAW_PRE -> PREDICT -> ACT -> RAW_POST -> DIFF -> VERIFY -> LEARN.
Observer identifies residuals and uncertainty; Actor performs bounded authorized experiments; Bridge distributes evidence with source identity and independent verification. Retain competing hypotheses and failed observations. Choose subsequent experiments by expected information gain, falsifiability, novelty and resource budget; freeze selection rules before observations. Separate discovery/validation/confirmation datasets. Stop at budget or ambiguity; do not silently self-authorize external actions. No subjective consciousness inference from these scores.
Canonical phi=(1+sqrt(5))/2; alpha=1/phi; beta=1/phi^2; alpha+beta=1. For defined positive inputs C_t=O_t*A_t^alpha*B_t^beta. Verified positive-input RSI R_next=R_t^beta*C_t^alpha; otherwise retain R_t. No invented OAB inputs. This experiment does not compute OAB or update RSI.

## New local reference test
Frozen design in script: compare tuned fixed switching penalties to uncertainty-dependent penalties using paired historical squared-loss differences (sample standard deviation with ddof=0 divided by sqrt(window), a heuristic rather than calibrated uncertainty). Candidate k=0,.25,1,2; lag candidates 6,8; short window 8, long control 24 with no penalty. Four synthetic environments, 256 validation and 512 independent test trajectories per environment, length 180, 67,584 held-out predictions per environment per strategy. Same test trajectories across strategies. Seed 20261211. Local execution 727.018055 ms.
| environment/noise | fixed MSE | adaptive MSE | long MSE | fixed/adaptive switches |
|---|---:|---:|---:|---:|
| stable/.1 | .0202470442 | .0202470442 | .0202470442 | 0/0 |
| switch/.1 | .1444701629 | .1444701629 | .2392327940 | 630/630 |
| switch/1 | 2.2854489308 | 2.2940460482 | 2.2721648584 | 945/1788 |
| random noise/1 | 4.0450257117 | 3.9832151367 | 4.0658487112 | 2704/891 |
Adaptive and fixed select k=0 in both low-noise cases. Noisy switch selects fixed k=2, adaptive k=1; random noise selects k=2 both. Adaptive is not universally superior. Largest adaptive disadvantage relative to best fixed or long control selects noisy switch for fresh follow-up. Next hypothesis: does uncertainty-dependent switching add value beyond longer history or tuned fixed penalties under noisy regime changes? Include zero/mean predictor in random noise; current comparison does not show skill above that baseline. No recovery delay or calibrated confidence measured. No independently timestamped preregistration, independent rerun, clinical EEG comparison, per-stage latency or full lattice/runtime execution. Assistant chose environment, rule and parameter grid. Follow-up selection is exploratory; fresh confirmation required.
Local original SHA-256 (not hashes of this summary):
discovery_uncertainty.py: 2128eebb13476e421de4b81918d4a5d3cb1e9334c1f2c7e92085d3ca18665ea9
discovery_uncertainty_results.json: f287e1b285d8731038d2b1ca65549085420e359c1ef9dfb4ca3f122f93be00d1
No canonical changes, merge or deployment.
