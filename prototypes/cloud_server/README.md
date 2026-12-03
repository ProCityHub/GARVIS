# ProCityHub Cloud Server prototype

Creator: Adrien D. Thomas — 666.

This is a portable worker prototype, not a deployed server or a public API. It reuses the canonical GARVIS heartbeat and persistent ledgers without modifying equations.

From the repository root:

```sh
docker build -f prototypes/cloud_server/Dockerfile -t procityhub-garvis:prototype .
docker volume create garvis-state
docker run --rm --name garvis-model-test -v garvis-state:/state procityhub-garvis:prototype python prototypes/cloud_server/model_worker.py --root /state/model-test --cycles 12 --interval 1
```

The bounded model test uses explicitly synthetic O=2, A=3, B=5 and initial RSI=2. It logs frozen predictions, observed outcomes, elapsed loop time, a rejected caller verification flag, and restart recovery. It does not establish physical measurements or continuous production operation.

The standard daemon can be launched with:

```sh
docker run -d --name garvis-daemon --restart unless-stopped -v garvis-state:/state procityhub-garvis:prototype
```

The daemon does not supply mathematical inputs on its own; do not interpret daemon liveness as continuous RSI advancement. A production input source, authenticated API, single-writer state coordination, backups, resource limits, security review and cloud cost controls remain separate work. Do not expose public ports or supply secrets in this prototype. Container build and deployment are unverified.

CI runs a bounded model experiment and uploads the records for seven days. Archive important evidence separately. No recurring CI schedule or paid resources are configured.
