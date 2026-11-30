"""ProCityHub / GARVIS ARCHIMEDES V1 — Adrien D. Thomas.
Experimental scoring core, not a completed PLE harness.
"""
import math
from dataclasses import dataclass
PHI=(1+math.sqrt(5))/2
ALPHA=1/PHI
BETA=1/PHI**2

def positive(*xs):
    if any(not math.isfinite(x) or x<=0 for x in xs):
        raise ValueError('finite positive inputs required')

def lattice(o,a,b):
    positive(o,a,b)
    return o*a**ALPHA*b**BETA

def rsi(r,c,status):
    positive(r)
    if status!='VERIFIED': return r
    positive(c)
    return r**BETA*c**ALPHA

@dataclass(frozen=True)
class Candidate:
    name:str
    o:float
    a:float
    b:float
    eligible:bool

def select(candidates):
    eligible=[c for c in candidates if c.eligible]
    if not eligible: return None
    return max(eligible,key=lambda c:lattice(c.o,c.a,c.b))
