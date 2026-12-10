# Recursive Discovery Array — verified reproduction checkpoint
Adrien D. Thomas / ProCityHub
2026-12-09 local date (2026-12-10 UTC for follow-up seed).
Research status: HYPOTHESIS_UNDER_TEST. Base research HEAD: 9fce3e8e9b809b97d027f7866d6fff23b75f2a1f.

## Evidence
Both original Python/NumPy reference scripts were copied into a temporary directory and rerun. Parsed JSON outputs matched the original results exactly after excluding elapsed_ms. Original artifacts were not overwritten. Original SHA-256:
- discovery_array.py: 5c5d2a2490d486ec226732ba5aa62dc601c841b2d6275bec2733623f46716e70
- discovery_results.json: 197c3f4b8f68102594b9d923ca67d13d15e4c95819ff001b8647a4fe0db1188a
- discovery_next.py: 77cc66bca4ef1e434b554e7947ba59cb5390f63f1566e82f935409c7951b4f1f
- discovery_next_results.json: 825e4a6eace4664318ce0363ffd97d6722829d2b58c5e66d887c85293d478308

These identify local original artifacts, not this summary. Script reconstructions in this document omit exact formatting and are not claimed to match those hashes.

## Discovery cycle 1
Seed 20261209; 256 trajectories per four groups plus 256 validation and 256 held-out follow-up trajectories; 120 samples per trajectory.
Early versus recent MSE: period6 .08155233472449107 vs .08168788242501586; period8 .0804543223090867 vs .0804543223090867; switch 1.977597964479896 vs .07653992046996835; noise 2.0973867492054694 vs 2.0864232729240086. Fixed-six noise baseline 2.0671942639466323 beats recent selection. Frozen rule selects largest relative gain, switching group. Validation chooses 24-cycle memory; held-out 12 and 24 tie at .08120821035360579, 36 gives .08546346478499978. Original elapsed 7.8351510001084534 ms.
Canonical reference: alpha .6180339887498948, beta .3819660112501051; synthetic O=2,A=3,B=5,R=2; C=7.292726599161977; verified R_next=4.4491652186792. Failed_R=2 is a recorded literal, not a runtime gating test in this script.

## Discovery cycle 2
Seed 20261210; 180 samples per trajectory; periods 8 then 6. 256 trajectories per noise level, 256 validation, 512 test. Short (8) vs long (24) history MSE: noise .1: .14125811094876237 vs .2342825032750763; .5: .6408470537127787 vs .7139157773188646; 1: 2.385284221546018 vs 2.317627276192984. Frozen rule selects largest short-memory disadvantage, noise=1. Validation selects switching penalty 1 from [0,.05,.2,.5,1]. Held-out short memory no penalty: MSE 2.332914255473599, 6106 switches. Penalty 1: MSE 2.2783511469700817, 1942 switches. Long unpenalized: MSE 2.278157681779815, 2327 switches. Original elapsed 243.14174399978583 ms.
Next hypothesis generated: Test confidence-dependent switching against fixed penalties. Do not claim all reduced switches were unnecessary.

## Proposed next test
Freeze candidate uncertainty-dependent penalties and compare with matched fixed-penalty, long-memory and no-switch controls on independent trajectories with noisy, stable, drifting and abrupt-change conditions. Measure MSE, switch count, recovery delay and confidence calibration jointly. Select next hypothesis based on held-out contradictions, not a preferred conclusion. Separate discovery, validation and final test data. Preserve prediction, observation, diff, verification and learning records separately.

## Limits
Synthetic reference models; no full GARVIS runtime, subjective consciousness, AGI, or empirical golden-ratio superiority demonstrated. Assistant chose candidate sets, seeds and discovery rules. First script does not implement all heartbeat stages or independent verification gating; second script is not canonical RSI. No persistent learning, per-stage timings, or clinical EEG comparison. No canonical equation changes. No merge or deployment.
