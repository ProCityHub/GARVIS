# Article XXII scoped regression evidence
Architect: Adrien D. Thomas / ProCityHub. Test commit: 3738886b91b4fabaac398fb4d7df211c6a19cc93.
Observed UTC start: 2026-12-05T23:50:42Z. Python 3.13.5, pytest 9.0.2. Actual result: 62 passed in 0.09 s, exit 0. Nineteen protected action categories tested against both authority classes. Earlier counts of 58 and 18 were incorrect.
Both authority modules and regression suite are byte-for-byte matches to fetched GitHub blobs (git hash-object): creator 7ccfad7a6308fa8ffd2ee78ed9b1c377b6fba74d; self 91b61479a3fa0a996c32559f2f89db09be89e172; test a5267ce58e846c5d53147187874ab59d88310329.
Limitation: stage_gate.py is a local fixture containing only the exact ProtectedAction enum from repository blob 49f15b94af004b9ae9443f4cf13a01ba9a645ed3, not the complete stage gate module. No full checkout: GitHub DNS lookup failed in local container. This is a scoped unit test, not complete runtime verification or proof of secure isolation. No protected actions executed. No repository changes made in this test run.
Reproduce in this directory: python -m pytest test_article_xxii_authority.py -v --durations=0 --junitxml=article_xxii_results.xml
Raw output and JUnit XML retained. SHA-256 manifest establishes file integrity only. Test suite duration is not heartbeat latency.
