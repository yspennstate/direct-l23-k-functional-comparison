#!/usr/bin/env python3
"""Reproducible checks for l23-k-functional; no simulated statistical observations.

Run: python3 explore.py
Dependencies: numpy, scipy, sympy. Writes checks.json and exact_cases.json.
Independent routes: rational active-set formula, scalar bisection, constrained
coverage QP, and minimization of the original infimal convolution.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement
from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import brentq, minimize
import sympy as sp


def canonical(q):
    q = sorted((F(x) for x in q if x > 0), reverse=True)
    assert q and sum(q) == 1
    return q


def truncate_exact(q, delta):
    """Retain q[1:m], where m>=1 is least with sum(q[m:])<=delta."""
    q = canonical(q)
    delta = F(delta)
    assert delta >= 0
    tail = sum(q[1:])
    m = 1
    while tail > delta:
        tail -= q[m]
        m += 1
    return q[1:m], tail, m


def vv_exact(q, delta):
    r, tail, m = truncate_exact(q, delta)
    total = sum((sp.Rational(x.numerator, x.denominator) ** sp.Rational(2, 3)
                 for x in r), sp.Integer(0))
    return total ** sp.Rational(3, 2), tail, m


def inverse_exact(q, eta):
    """Return exact B^2, lambda, saturated count; includes both endpoints."""
    q = canonical(q)
    eta = F(eta)
    assert 0 <= eta <= F(1, 2)
    s = 1 - 2 * eta
    if s == 0:
        return F(0), F(0), 0
    if s == 1:
        return F(len(q)), None, len(q)
    head = F(0)
    square_tail = sum(x*x for x in q)
    for k in range(len(q)):
        lam = (s-head)/square_tail
        if lam > 0 and (k == 0 or lam*q[k-1] >= 1) and lam*q[k] <= 1:
            return F(k) + (s-head)**2/square_tail, lam, k
        head += q[k]
        square_tail -= q[k]**2
    raise AssertionError((q, eta))


def inverse_bisect(q, eta):
    q = np.asarray(q, dtype=float)
    s = 1-2*eta
    if s <= 0:
        return 0., np.zeros_like(q), 0.
    if eta == 0:
        y = (q > 0).astype(float)
        return np.linalg.norm(y), y, math.inf
    # Solve deficit rather than coverage: this avoids cancellation near s=1.
    fun = lambda lam: np.dot(q, np.maximum(0., 1-lam*q))-2*eta
    hi = 1.
    while fun(hi) > 0:
        hi *= 2
    lam = brentq(fun, 0., hi, xtol=1e-13, rtol=1e-14)
    y = np.minimum(1., lam*q)
    return np.linalg.norm(y), y, lam


def vv_float(q, delta):
    q = np.sort(np.asarray(q, dtype=float))[::-1]
    # Reverse summation, rather than 1 minus a prefix, preserves tiny tails.
    tails = np.r_[np.cumsum(q[::-1])[::-1], 0.]
    m = next(i for i in range(1, len(q)+1) if tails[i] <= delta)
    r = q[1:m]
    return float(np.sum(r**(2/3))**1.5), float(tails[m]), m


def partitions(n, minimum=1):
    if n == 0:
        yield []
    for first in range(minimum, n+1):
        for rest in partitions(n-first, first):
            yield [first]+rest


def close(x, y, tol=2e-8):
    assert abs(x-y) <= tol*max(1., abs(x), abs(y)), (x,y)


def exact_grid_checks():
    count = 0
    # Enumerate every rational distribution represented by an integer
    # partition of denominator at most 13, not just random small vectors.
    for denominator in range(1, 14):
        for parts in partitions(denominator):
            q = canonical([F(x, denominator) for x in parts])
            for eta in [F(1,64), F(1,16), F(1,10), F(1,4), F(49,100), F(1,2)]:
                b2, lam, k = inverse_exact(q, eta)
                if lam:
                    y = [min(F(1), lam*x) for x in q]
                    assert sum(x*z for x,z in zip(q,y)) == 1-2*eta
                    assert sum(z*z for z in y) == b2
                    b = [min(x, 1/lam) for x in q]
                    # Exact objective equality: t||b||_2 = lambda sum b_i^2.
                    assert sum(x-z for x,z in zip(q,b))+lam*sum(z*z for z in b) == 1-2*eta
                bf, _, _ = inverse_bisect([float(x) for x in q], float(eta))
                close(bf*bf, float(b2), 2e-10)
                count += 1
            # Exact <= convention at *every* attainable tail boundary.
            for m in range(1, len(q)+1):
                delta = sum(q[m:])
                r, tail, actual_m = truncate_exact(q, delta)
                assert actual_m == m and tail == delta
                if delta > 0:
                    below = delta-q[m-1]/1000
                    assert truncate_exact(q, below)[2] > m
    return count


def independent_optimization_checks(rng):
    checks = []
    for case in range(90):
        n = int(rng.integers(1, 11))
        q = rng.dirichlet(np.full(n, .7))
        eta = float(rng.uniform(.01, .49))
        s = 1-2*eta
        t, y, lam = inverse_bisect(q, eta)
        # Generic QP: no active-set/clipping formula in the optimizer.
        qp = minimize(lambda z: np.dot(z,z), np.ones(n),
                      jac=lambda z: 2*z, bounds=[(0.,1.)]*n,
                      constraints=[{'type':'ineq', 'fun':lambda z: np.dot(q,z)-s,
                                    'jac':lambda z: q}], method='SLSQP',
                      options={'ftol':1e-12, 'maxiter':1000})
        assert qp.success, qp.message
        close(qp.fun, t*t, 2e-8)
        # A generic minimizer of the original K infimum, with b in [0,q].
        # Coordinate clipping to [0,q] can only reduce both objective terms.
        # Use independent starts, not the purported minimizing b.
        errs = []
        for factor in [.5, 1., 1.2]:
            u = factor*t
            expected = s if factor == 1 else None
            fun = lambda b: np.sum(q-b)+u*np.linalg.norm(b)
            grad = lambda b: -np.ones(n)+u*b/max(np.linalg.norm(b),1e-300)
            fits = [minimize(fun, init, jac=grad, bounds=list(zip(np.zeros(n),q)),
                             method='SLSQP', options={'ftol':1e-12,'maxiter':1500})
                    for init in [q.copy(), q*.37]]
            successful = [res for res in fits if res.success]
            assert successful, [res.message for res in fits]
            val = min(res.fun for res in successful)
            if factor == 1:
                close(val, s, 3e-7)
                errs.append(abs(val-s))
            elif factor < 1:
                assert val < s-1e-8
            else:
                assert val > s-1e-8
        checks.append({'n':n,'eta':eta,'qp_abs_error':abs(qp.fun-t*t),
                       'k_abs_error':max(errs)})
    return {'cases':len(checks),
            'max_qp_abs_error':max(c['qp_abs_error'] for c in checks),
            'max_original_k_abs_error':max(c['k_abs_error'] for c in checks)}


def comparison_checks(rng):
    counts = {'first':0,'second':0,'specialized':0,'witness':0}
    max_ratios = {'first':0.,'second':0.}
    vectors = [np.array([1.]), np.array([.5,.5]), np.array([.5,1/3,1/6])]
    for n in [2,3,4,8,32,128,1024]:
        vectors.extend([np.ones(n)/n,
                        (1/np.arange(1,n+1))/np.sum(1/np.arange(1,n+1)),
                        np.geomspace(1.,1e-15,n)/np.sum(np.geomspace(1.,1e-15,n))])
        for eta in [.0001,.01,.1,.4]:
            mass = min(1.5*eta, .8)
            vectors.append(np.r_[1-mass,np.full(n-1,mass/(n-1))])
    for _ in range(700):
        n = int(rng.integers(2,180))
        v = rng.dirichlet(np.full(n, rng.choice([.1,.5,1.,5.])))
        vectors.append(v)
    for q in vectors:
        q = np.sort(q[q>0])[::-1]
        q /= q.sum()
        for eta in [.0001,.003,.03,.1,.249,.49]:
            b, y, _ = inverse_bisect(q, eta)
            # Check both sides at many independent parameter ratios.
            for ratio in [2.000001,2.01,3.,18.]:
                delta = ratio*eta
                if delta >= 1: continue
                phi, _, _ = vv_float(q,delta)
                bound = b/(1-2*eta/delta)
                assert phi <= bound+2e-8*max(1,bound)
                counts['first'] += 1
                max_ratios['first'] = max(max_ratios['first'],phi/bound)
            for ratio in [.001,1/16,.5,1.,1.9,1.999999]:
                delta = ratio*eta
                phi,tau,m = vv_float(q,delta)
                # The stronger bound uses the actual deleted tail tau.
                local = math.hypot(1.,phi/(4*(2*eta-tau)))
                bound = math.hypot(1.,phi/(4*(2*eta-delta)))
                assert b <= local+2e-8*max(1,local)
                assert local <= bound+2e-8*max(1,bound)
                r = q[1:m]
                z = np.zeros(len(q)); z[0] = 1.
                if len(r):
                    S = np.sum(r**(2/3)); c = S/(4*(2*eta-tau))
                    z[1:m] = np.minimum(1.,c*r**(1/3))
                    assert np.sum(r*(1-z[1:m])) <= 2*eta-tau+2e-12
                    assert np.dot(z,z) <= local*local+2e-7*max(1,local*local)
                assert np.dot(q,1-z) <= 2*eta+2e-12
                counts['witness'] += 1
                counts['second'] += 1
                max_ratios['second'] = max(max_ratios['second'],b/bound)
            eps = eta
            phie,_,_ = vv_float(q,eps)
            small_b,_,_ = inverse_bisect(q,eps/18)
            assert phie <= 9/8*small_b+2e-8
            small_phi,_,_ = vv_float(q,eps/16)
            assert b <= math.hypot(1.,4*small_phi/(31*eps))+2e-8
            counts['specialized'] += 2
    return {'vectors':len(vectors),'counts':counts,'max_lhs_rhs_ratios':max_ratios}


def sharpness_and_examples():
    # Exact algebra for the scalar 1/4, including the full range u>=0.
    u,c = sp.symbols('u c', positive=True)
    assert sp.simplify(1/(4*c)-u*(1-c*u)-(sp.sqrt(c)*u-1/(2*sp.sqrt(c)))**2) == 0
    for n in [1,2,7,100]:
        M = F(1,4); d = M/2
        S = float(n*(M/n)**F(2,3))
        cv = S/(4*float(d))
        y = min(1.,cv*float(M/n)**(1/3))
        close(y,.5)
        close(math.sqrt(n)*y,float(M)*math.sqrt(n)/(4*float(d)))
    # Exact full upper-bound equality, with tau=0, at four equal small atoms.
    q = [F(3,4)]+[F(1,16)]*4
    phi,tau,_ = vv_exact(q,F(1,32))
    b2,_,_ = inverse_exact(q,F(1,16))
    assert tau == 0 and phi == sp.Rational(1,2) and b2 == 2
    assert sp.simplify(1+(phi/(4*(sp.Rational(1,8)-tau)))**2-b2) == 0
    # Earlier Pinelis point-mass obstruction, not a new counterexample.
    assert vv_exact([F(1)],F(1,10))[0] == 0
    assert inverse_exact([F(1)],F(1,10))[0] == F(16,25)
    examples=[]
    for m in [1,2,4,16,64]:
        # VV(eta)=3 sqrt(3)/16 is constant; B(eta)^2=1+m^2.
        eta=F(1,16*m); n=4*m*m
        # Verify the active regime and whole-coordinate truncation by algebra;
        # avoid symbolic power sums on the largest long vectors.
        qhead=1-4*eta; atom=4*eta/n
        lam=F(1,2)/atom
        assert lam*qhead >= 1
        assert qhead+F(n,2)*atom == 1-2*eta
        assert 1+F(n,4) == 1+m*m
        retained=3*m*m
        assert (n-retained)*atom == eta
        phiexact=sp.Rational(atom.numerator,atom.denominator)*sp.Integer(retained)**sp.Rational(3,2)
        assert sp.simplify(phiexact-3*sp.sqrt(3)/16) == 0
        # For same-parameter lower-bound failure, eta=1/10, mass=3/20.
        n2=3*m*m
        qq=[F(17,20)]+[F(3,20*n2)]*n2
        r,tau,mindex=truncate_exact(qq,F(1,10))
        assert len(r)==m*m
        p=sp.Rational(3,20*n2)*sp.Integer(len(r))**sp.Rational(3,2)
        assert sp.simplify(p-sp.Rational(m,20)) == 0
        exactb2,_,k=inverse_exact(qq,F(1,10))
        assert k==0 and exactb2 < 1
        examples.append({'m':m,'epsilon_factor_example_eta':str(eta),
                         'B_squared':str(1+m*m),'VV':'3*sqrt(3)/16',
                         'same_parameter_lower_failure_VV':str(F(m,20)),
                         'same_parameter_lower_failure_B_squared':str(exactb2)})
    cases=[]
    specifications=[([F(1)],F(1,10),F(1,10)),
                    ([F(1,4)]*4,F(1,10),F(1,4)),
                    ([F(1,2),F(1,3),F(1,6)],F(1,10),F(1,6)),
                    ([F(1,2),F(1,3),F(1,6)],F(1,4),F(1,2)),
                    ([F(3,4),F(1,4)],F(1,20),F(1,4)),
                    ([F(3,4)]+[F(1,16)]*4,F(1,16),F(1,32))]
    for q,eta,delta in specifications:
        b2,lam,k=inverse_exact(q,eta)
        phi,tau,m=vv_exact(q,delta)
        cases.append({'q':[str(x) for x in q],'eta':str(eta),'delta':str(delta),
                      'B_squared':str(b2),'lambda':str(lam),'saturated':k,
                      'VV':str(phi),'deleted_tail':str(tau),'prefix_length':m})
    return {'sharp_constant_full_example':'B^2=2; VV=1/2; actual tail=0',
            'counterexample_families':examples,'small_cases':cases}


def countable_geometric_check():
    # Infinite q_i=2^-i: exact tails and exact squared-tail sums, no
    # renormalized finite approximation is passed off as the infinite case.
    results=[]
    for eta in [F(1,10000),F(1,100),F(1,10),F(1,4),F(49,100)]:
        s=1-2*eta
        for k in range(100):
            H=1-F(1,2**k)
            Q=F(1,3*4**k)
            lam=(s-H)/Q
            if lam>0 and (k==0 or lam*F(1,2**k)>=1) and lam*F(1,2**(k+1))<=1:
                b2=k+(s-H)**2/Q
                # The tail's contribution is an infinite geometric series.
                assert H+lam*Q == s
                for ratio in [F(3),F(18)]:
                    delta=ratio*eta
                    if delta>=1: continue
                    m=1
                    while F(1,2**m)>delta: m+=1
                    phi=sum(2**(-2*i/3) for i in range(2,m+1))**1.5
                    assert phi <= math.sqrt(float(b2))/float(1-2*eta/delta)+1e-12
                for ratio in [F(1,16),F(1),F(19,10)]:
                    delta=ratio*eta; m=1
                    while F(1,2**m)>delta: m+=1
                    tau=F(1,2**m)
                    phi=sum(2**(-2*i/3) for i in range(2,m+1))**1.5
                    assert math.sqrt(float(b2))<=math.hypot(1,phi/(4*float(2*eta-tau)))+1e-12
                results.append({'eta':str(eta),'saturated':k,'B_squared':str(b2)})
                break
        else: raise AssertionError('no geometric regime')
    return results


def main():
    rng=np.random.default_rng(340776)
    report={'seed':340776,'rational_inverse_cases':exact_grid_checks(),
            'independent_optimization':independent_optimization_checks(rng),
            'comparison':comparison_checks(rng),
            'countable_geometric':countable_geometric_check()}
    cases=sharpness_and_examples()
    Path('exact_cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    report['status']='PASS'
    report['scope']='Sanity checks; mathematical proofs are in PAPER.tex. No formal proof assistant.'
    Path('checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
