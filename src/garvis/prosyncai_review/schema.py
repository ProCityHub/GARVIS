"""Strict offline evidence validation; never grants operational authority."""

import re
from collections import Counter
from datetime import datetime, timedelta
from .core import (
    STAGES,
    canonical,
    digest,
    positive,
    coherence,
    rsi_candidate,
    validate_event,
    predict,
)

HEX = re.compile(r"[0-9a-f]{64}")
EP = re.compile(r"[0-9a-f]{32}")
RULE = "any recognized synthetic signal => REVIEW"
LEARN_KEYS = {
    "OAB_source",
    "coherence_candidate",
    "RSI_before",
    "RSI_after",
    "RSI_candidate",
    "status",
    "verdict",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def equal(a, b):
    return canonical(a) == canonical(b)


def timestamp(s):
    require(
        type(s) is str
        and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:\+00:00|Z)", s
        ),
        "Invalid timestamp",
    )
    # Python 3.10 accepts explicit UTC offsets, but not a trailing Z.
    t = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
    require(t.utcoffset() == timedelta(0), "Timestamp must be UTC-aware")
    return t


def validate_learning(p, v):
    require(
        set(p) in (LEARN_KEYS, LEARN_KEYS | {"OAB_inputs"}), "Invalid learning fields"
    )
    r, c, k = p["RSI_before"], p["coherence_candidate"], p["RSI_candidate"]
    require(
        all(x is None or positive(x) for x in (r, c, k)),
        "Invalid mathematical candidate",
    )
    require(
        equal(r, p["RSI_after"]) and p["verdict"] == v,
        "RSI mutation or verdict mismatch",
    )
    source = p["OAB_source"]
    if "OAB_inputs" in p:
        oab = p["OAB_inputs"]
        require(
            source in ("absent", "caller_supplied_unverified", "invalid_input"),
            "Invalid OAB source",
        )
        require(
            (
                source == "caller_supplied_unverified"
                and type(oab) is dict
                and set(oab) == {"O", "A", "B"}
                and all(positive(x) for x in oab.values())
            )
            or (source in ("absent", "invalid_input") and oab is None),
            "Invalid OAB input record",
        )
        require(equal(c, coherence(oab)), "Coherence recomputation mismatch")
    else:
        # Legacy v0.2 absent-input records can be read; nonempty legacy
        # candidates cannot be independently recomputed and are held.
        require(
            source == "absent" and c is None,
            "Legacy OAB candidate lacks recorded inputs",
        )
    expected = rsi_candidate(r, c, v)
    require(equal(k, expected), "RSI candidate mismatch")
    require(
        p["status"]
        == ("NO_RESONANT_ESTIMATE" if c is None or r is None else "SYNTHETIC_ONLY"),
        "Learning status mismatch",
    )


def inspect(records, *, expected_head=None, allow_pending=False):
    require(type(records) is list and len(records) <= 7000, "Invalid record count")
    prev = "0" * 64
    episodes = {}
    recovered = set()
    counts = Counter()
    active = None
    for i, row in enumerate(records, 1):
        require(
            type(row) is dict and set(row) == {"body", "sha256"}, "Invalid envelope"
        )
        b = row["body"]
        sha = row["sha256"]
        require(
            type(b) is dict
            and set(b)
            == {
                "seq",
                "previous_sha256",
                "episode",
                "stage",
                "utc",
                "latency_ns",
                "elapsed_ns",
                "payload",
            },
            "Invalid record",
        )
        require(
            type(sha) is str
            and HEX.fullmatch(sha)
            and type(b["seq"]) is int
            and b["seq"] == i
            and b["previous_sha256"] == prev
            and digest(b) == sha,
            "Chain mismatch",
        )
        timestamp(b["utc"])
        ep = b["episode"]
        stage = b["stage"]
        p = b["payload"]
        require(
            type(ep) is str
            and EP.fullmatch(ep)
            and type(stage) is str
            and type(p) is dict,
            "Invalid episode/stage/payload",
        )
        if ep not in episodes:
            require(active is None, "Overlapping episodes")
            active = ep
            episodes[ep] = []
        e = episodes[ep]
        require(
            active == ep and ep not in recovered and len(e) < 7,
            "Closed or out-of-order episode",
        )
        if stage == "RECOVERY":
            require(
                0 < len(e) < 7 and b["elapsed_ns"] is None and b["latency_ns"] is None,
                "Invalid recovery timing",
            )
            require(
                equal(
                    p,
                    {
                        "reason": "INTERRUPTED_HEARTBEAT",
                        "last_stage": e[-1]["body"]["stage"],
                        "last_sha256": e[-1]["sha256"],
                        "verdict": "ABORTED_UNVERIFIED",
                        "operational_rsi_update": False,
                    },
                ),
                "Invalid recovery record",
            )
            recovered.add(ep)
            active = None
        else:
            require(stage == STAGES[len(e)], "Stage order mismatch")
            require(
                all(
                    type(b[k]) is int and 0 <= b[k] <= 2**63 - 1
                    for k in ("latency_ns", "elapsed_ns")
                ),
                "Invalid timing",
            )
            require(
                b["elapsed_ns"]
                == (e[-1]["body"]["elapsed_ns"] if e else 0) + b["latency_ns"],
                "Timing mismatch",
            )
            if stage == "RAW_PRE":
                require(equal(p, validate_event(p)), "Noncanonical event")
            else:
                pred = predict(e[0]["body"]["payload"])
                if stage == "PREDICT":
                    require(
                        equal(
                            p,
                            {
                                "classification": pred,
                                "rule": RULE,
                                "status": "HYPOTHESIS_UNDER_TEST",
                            },
                        ),
                        "Prediction mismatch",
                    )
                elif stage == "ACT":
                    require(
                        equal(
                            p,
                            {
                                "action": "LOCAL_REVIEW_RECOMMENDATION"
                                if pred == "REVIEW"
                                else "LOCAL_NO_ACTION",
                                "prediction_sha256": e[1]["sha256"],
                                "external_effect": False,
                            },
                        ),
                        "Action boundary mismatch",
                    )
                elif stage == "RAW_POST":
                    o = p.get("classification")
                    require(
                        (o is None or type(o) is str and o in ("REVIEW", "NO_ALERT"))
                        and equal(
                            p,
                            {
                                "classification": o,
                                "source": "SYNTHETIC_ORACLE",
                                "not_real_world_evidence": True,
                            },
                        ),
                        "Invalid observation",
                    )
                else:
                    o = e[3]["body"]["payload"]["classification"]
                    v = "AMBIGUOUS" if o is None else "PASS" if pred == o else "FAIL"
                    if stage == "DIFF":
                        require(
                            equal(
                                p,
                                {
                                    "predicted": pred,
                                    "observed": o,
                                    "match": None if o is None else pred == o,
                                },
                            ),
                            "Diff mismatch",
                        )
                    elif stage == "VERIFY":
                        require(
                            equal(
                                p,
                                {
                                    "verdict": v,
                                    "scope": "synthetic classification only",
                                },
                            ),
                            "Verdict mismatch",
                        )
                    elif stage == "LEARN":
                        validate_learning(p, v)
                        counts[v] += 1
                        active = None
        e.append(row)
        prev = sha
    require(expected_head is None or prev == expected_head, "Anchor mismatch")
    require(allow_pending or active is None, "Incomplete heartbeat")
    return {
        "integrity": True,
        "complete": active is None and not recovered,
        "resolved": active is None,
        "records": len(records),
        "episodes": len(episodes),
        "head_sha256": prev,
        "pending_episode": active,
        "aborted_episodes": len(recovered),
        "verdicts": {k: counts[k] for k in ("PASS", "FAIL", "AMBIGUOUS")},
    }
