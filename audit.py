#!/usr/bin/env python3
"""Separate exact-arithmetic audit. Does not import explore.py.

Cube-weight probability vectors make BOTH squared functionals rational, so
comparison checks use no floating point tolerances or numerical optimizers.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement
from pathlib import Path
import json


def distribution(weights):
    total=sum(a**3 for a in weights)
    return [F(a**3,total) for a in sorted(weights,reverse=True)], total


def squared_vv(weights,delta):
    q,total=distribution(weights)
    length=next(k for k in range(1,len(q)+1) if sum(q[k:])<=delta)
    a=sorted(weights,reverse=True)[1:length]
    # (sum q_i^(2/3))^3 = (sum a_i^2)^3/(sum a_i^3)^2.
    return F(sum(v*v for v in a)**3,total**2), sum(q[length:])


def squared_b(q,eta):
    s=1-2*eta
    if s==0: return F(0)
    if s==1: return F(len(q))
    candidates=[]
    for cut in range(len(q)):
        small=q[cut:]
        lam=(s-sum(q[:cut]))/sum(p*p for p in small)
        if lam<=0: continue
        y=[min(F(1),lam*p) for p in q]
        if sum(p*z for p,z in zip(q,y))!=s: continue
        b=[min(p,1/lam) for p in q]
        a=[p-v for p,v in zip(q,b)]
        t2=sum(z*z for z in y)
        # Exact primal and dual certificates. The objective t||b||_2
        # equals lambda*sum b_i^2 because y=lambda*b.
        assert all(z==lam*v for z,v in zip(y,b))
        assert sum(a)+lam*sum(v*v for v in b)==s
        assert t2==lam*lam*sum(v*v for v in b)
        candidates.append(t2)
    assert candidates and len(set(candidates))==1
    return candidates[0]


def main():
    counts={'vectors':0,'inverse_certificates':0,'lower':0,'upper_actual_tail':0,
            'upper_budget_tail':0,'specialized':0,'endpoints':0,
            'exact_tail_equalities':0,'exact_upper_witnesses':0}
    for length in range(1,6):
        for weights in combinations_with_replacement(range(1,6),length):
            q,total=distribution(weights)
            counts['vectors']+=1
            assert squared_b(q,F(0))==length
            assert squared_b(q,F(1,2))==0
            counts['endpoints']+=2
            for k in range(1,length+1):
                delta=sum(q[k:])
                phi2,tau=squared_vv(weights,delta)
                assert tau==delta
                counts['exact_tail_equalities']+=1
            for eta in [F(1,10000),F(1,100),F(1,16),F(1,10),F(1,4),F(49,100)]:
                b2=squared_b(q,eta)
                counts['inverse_certificates']+=1
                for ratio in [F(2000001,1000000),F(201,100),F(3),F(18)]:
                    delta=ratio*eta
                    if delta>=1: continue
                    phi2,tau=squared_vv(weights,delta)
                    assert phi2*(1-2*eta/delta)**2<=b2
                    counts['lower']+=1
                for ratio in [F(1,1000),F(1,16),F(1,2),F(1),F(19,10),F(1999999,1000000)]:
                    delta=ratio*eta
                    phi2,tau=squared_vv(weights,delta)
                    assert b2<=1+phi2/(16*(2*eta-tau)**2)
                    assert b2<=1+phi2/(16*(2*eta-delta)**2)
                    # On cube weights the explicit witness is rational too:
                    # c*q_i^(1/3) = a_i*sum(retained a_j^2)/(4*d*total).
                    length_kept=next(k for k in range(1,len(q)+1)
                                     if sum(q[k:])<=delta)
                    ordered=sorted(weights,reverse=True)
                    S_integer=sum(v*v for v in ordered[1:length_kept])
                    d=2*eta-tau
                    z=[F(1)]+[min(F(1),F(v*S_integer,1)/(4*d*total))
                               for v in ordered[1:length_kept]]+[F(0)]*(len(q)-length_kept)
                    assert sum(p*(1-v) for p,v in zip(q,z))<=2*eta
                    assert sum(v*v for v in z)<=1+phi2/(16*d*d)
                    counts['exact_upper_witnesses']+=1
                    counts['upper_actual_tail']+=1
                    counts['upper_budget_tail']+=1
                phi2,_=squared_vv(weights,eta)
                assert phi2<=F(81,64)*squared_b(q,eta/18)
                phi2,_=squared_vv(weights,eta/16)
                assert b2<=1+F(16,961)*phi2/(eta*eta)
                counts['specialized']+=2
    report={'status':'PASS','method':'Fraction arithmetic on normalized integer cubes; no imports from explore.py',
            'counts':counts,'floating_point_tolerances':False}
    Path('audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
