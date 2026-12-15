# PR 159 reconciliation — December 15, 2026

Architect and mathematical author: Adrien D. Thomas / ProCityHub.

Source: `75b93a7c567b80164e6cd8b7e4e6c7324e40d008`; replacement starting head: `30de5530186fee5a6bfa0dfbe1b3cc9d4e663fa1`. Main: `a66955a21a3a28aa5b64fcf5f9657b1aab5df483`.

Each original changed path is accounted for below. Restored means included in the candidate, not independently security-approved. Historical research outputs are retained on the original branch and are not represented as results of this rebuild.

| Original path | Candidate disposition |
|---|---|
| `pyproject.toml` | Superseded: archive-specific exclusions are unnecessary without copying historical snapshots. |
| `research/article_xxii/evidence_20261205/README.md` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/README.md` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/SHA256SUMS` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/brainAdapter.mjs` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/evaluator_cli.py` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/garvis/article_xix_math.py` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/garvis/body_brain_evaluator.py` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/integration.test.mjs` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/reverification-results.txt` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/body_brain/offline_20261205/test-results.txt` | Historical evidence retained at original commit; excluded from executable integration. |
| `research/knowledge_propagation/runtime_20261206/README.md` | Historical evidence retained at original commit; excluded from executable integration. |
| `src/garvis/adaptive_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/article_xix_learning.py` | Original additive changes applied to current implementation; current status normalization retained. |
| `src/garvis/authority_audit.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/body_brain_evaluator.py` | Already present in replacement 182; retained. |
| `src/garvis/brain_binding.py` | Original additive changes applied to current implementation; current status normalization retained. |
| `src/garvis/brain_research.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/creator_authority.py` | Original additive changes applied to current implementation; current status normalization retained. |
| `src/garvis/durable_frontier.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/frontier_proposal.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/heartbeat_kernel.py` | Reconciled: retain current episode/RSI protections; port timing and authority checks; prediction-based DIFF. |
| `src/garvis/heartbeat_service.py` | Reconciled: retain current episode/RSI protections; port timing and authority checks; prediction-based DIFF. |
| `src/garvis/hybrid_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/knowledge_map.py` | Already present in replacement 182; retained. |
| `src/garvis/knowledge_persistence.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/probability_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/recursive_research.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/research_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/research_scheduler.py` | Restored from original source; current canonical source pin updated where required. |
| `src/garvis/self_authority.py` | Original additive changes applied to current implementation; current status normalization retained. |
| `src/garvis/timing_evidence.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/garvis/test_article_xix_heartbeat.py` | Original additive changes applied to current implementation; current status normalization retained. |
| `tests/garvis/test_article_xxii_authority.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/garvis/test_body_brain_evaluator.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/garvis/test_heartbeat_service.py` | Original additive changes applied to current implementation; current status normalization retained. |
| `tests/garvis/test_knowledge_map.py` | Already present in replacement 182; retained. |
| `tests/test_adaptive_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_authority_audit.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_authority_recovery.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_brain_research.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_crash_recovery.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_durable_frontier.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_frontier_proposal.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_hybrid_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_probability_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_recursive.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_research_reasoning.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_research_scheduler.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_temporal_authority.py` | Restored from original source; current canonical source pin updated where required. |
| `tests/test_timing_evidence.py` | Restored from original source; current canonical source pin updated where required. |

## Integration boundary

The candidate connects bounded local source research, persistent knowledge, restart reconciliation, authority checks, and learned source relationships to the existing heartbeat. It does not enable external actions. Synthetic/model-only states remain separate from operational RSI.

The DIFF callback now receives the frozen prediction and raw post-observation. Source research compares predicted symbols; the service compares predicted and observed sequence. Existing external callers must migrate to this contract. Historical DIFF records are not rewritten.

Timing uses monotonic nanoseconds. RAW_POST_CAPTURE and LEARN_CALLBACK retain their original explicit names; copying an action return is not claimed to be an independent external observation. Interrupted cycles can retain partial timing without fabricated durations.

Authority and stored hashes establish local consistency only. Independently anchored authentication and production trust configuration still require review. Proposal A deployment settings are not changed here. No AGI or consciousness claim is established.

## Validation

Local: syntax compilation and an actual service cycle passed. Three original source-research regression functions passed, including restart and failed-pin retention. Full automated results must be read from GitHub for the exact final head. No merge or deployment authorized by this report.
