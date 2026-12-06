# Runtime propagation evidence — Adrien D. Thomas / ProCityHub
Original archive GARVIS-runtime-propagation.zip SHA-256:
cd4c11a44e0f6c303c2638069b044628ab72fa6b50435aefffcc3b05b03e4c68
Reverification: all ten manifest entries passed sha256sum -c in the local working container. Original archive retained separately; this record is not a copy of its binary contents.
Original report: three synthetic input cases passed, four runtime global loads observed and lattice_law called once per case. Two unsuccessful tracing attempts retained in original archive. Reported total 1706971 ns; no full Brain service execution, no RSI update, no empirical validation.
Git blobs: article_xix_math d966909e56cc8d05f631ed8c8fe9d8d1979af1a3; body_brain_evaluator f7ba5e03d47208a263160038d81b7c944d6d3797; knowledge_map cb3e9933b0b18e299bdee52b0923838d102d1097. Independently recomputed from archived bytes.
Manifest:
```
2232f19b2308c714f6cd528ec213a8ae7e59e57c470daf84eb9c48be6c9cbd4a  article_xix_math.py
31b0e270af6c658a4ea3113f0616cdbdd12edccb0e21e8b63eb526dcd4d7d6b1  body_brain_evaluator.py
fb86f6117fb54142dd32f65b5fa7d9fb0131c6132d75f18d0b298104009cbf00  first-attempt.py
e1df74cc9dac29eb1e0402d95c1c8617a8ad6786d4315884dfd68c263b5589b7  knowledge_map.py
9571d5628a537dfb6069a015ad654ef382c14eb081713290a8bd2f76f1b89faa  run.py
0c0081ac621d5a89f01a97217c30cd5ff03c545e84b1aec95dea1afade37d863  second-attempt.py
6277d6f3b3b0efd91ed61df23c31fb86ac2e825719809b2a7bfd2ccdf5a7d532  first-attempt.json
171ff9b304bdc89cfe847a69f7c43bdb1f1856c6debdc0ee24677977c2d1f7df  runtime-report.json
40c0026620845cd89e8a032edb9cd2f8be98c2ac562e5612557370313bbedd3f  second-attempt.json
f39d70f677564478dac4efd2796bb1952fa777a16f2d1af68596493e61a386d8  knowledge.sqlite3
```
SHA-256 verifies integrity only. Next question: how does Article XIX determine RSI eligibility, and preserve failed or ambiguous observations?
