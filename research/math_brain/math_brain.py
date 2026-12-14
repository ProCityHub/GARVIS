"""Math-first deterministic scalar heartbeat; Adrien D. Thomas / ProCityHub."""
from dataclasses import dataclass
from math import sqrt, isfinite
from time import perf_counter_ns
PHI=(1+sqrt(5))/2
ALPHA=1/PHI
BETA=1/PHI**2

def positive(x):
    x=float(x)
    if not isfinite(x) or x<=0: raise ValueError("finite positive value required")
    return x

def coherence(o,a,b):
    return positive(positive(o)*positive(a)**ALPHA*positive(b)**BETA)

def candidates(paths):
    if len(paths)<2: raise ValueError("at least two paths required")
    return tuple(coherence(*p) for p in paths)

@dataclass(frozen=True)
class Heartbeat:
    records: tuple
    verified: bool
    r_before: float
    r_after: float
    total_ns: int

def run(*,raw_pre,prediction,action_delta,raw_post,tolerance,o,a,b,r_before,trusted=True):
    start=perf_counter_ns()
    vals=[raw_pre,prediction,action_delta,raw_post,tolerance]
    if not all(isfinite(float(v)) for v in vals) or tolerance<0:
        raise ValueError("finite fixtures and nonnegative tolerance required")
    r_before=positive(r_before)
    c=coherence(o,a,b)
    records=[]
    def record(stage,value): records.append((stage,value,perf_counter_ns()-start))
    record("RAW_PRE",float(raw_pre))
    frozen=float(prediction)
    record("PREDICT",frozen)
    record("ACT",{"delta":float(action_delta),"expected":float(raw_pre+action_delta)})
    observed=float(raw_post)
    record("RAW_POST",observed)
    diff=abs(observed-frozen)
    record("DIFF",diff)
    verified=bool(trusted) and diff<=tolerance
    record("VERIFY",{"verified":verified,"trusted":bool(trusted),"tolerance":tolerance})
    r_after=positive(r_before**BETA*c**ALPHA) if verified else r_before
    record("LEARN",{"before":r_before,"after":r_after,"updated":verified})
    return Heartbeat(tuple(records),verified,r_before,r_after,perf_counter_ns()-start)
