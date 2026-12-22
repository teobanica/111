"""Reproduce the finite-window checks for Thoughts on the Banica-Vega theorem.

Python 3, numpy and scipy.  Run python3 check.py. All calculations are
deterministic.  The two-corner drive keeps the leading terms in the
Banica-Vega expansion.  It does not approximate the NLS dynamics by a
superposition at arbitrary positive times.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import sici

PI = math.pi
A = math.sqrt(math.log(2) / PI)


def transitions(midpoints, h, t, centers, steps):
    """Evolve an up spin independently on each cell by RK4.

    i psi' = (Re q sigma_x + Im q sigma_y) psi/2.  Transition
    probabilities are the same from down. A common phase of q can
    be omitted. Here every leading coefficient is A.
    """
    left = midpoints - h / 2
    ds = h / steps
    def field(s):
        return A / math.sqrt(t) * sum(np.exp((0.25j / t) * (s-b)**2)
                                      for b in centers)
    def rhs(q, v):
        return -0.5j * np.array([q.conj() * v[1], q * v[0]])
    v = np.zeros((2, len(left)), dtype=complex)
    v[0] = 1
    qa = field(left)
    for k in range(steps):
        qm = field(left + (k+0.5)*ds)
        qb = field(left + (k+1)*ds)
        k1 = rhs(qa, v)
        k2 = rhs(qm, v + (ds/2)*k1)
        k3 = rhs(qm, v + (ds/2)*k2)
        k4 = rhs(qb, v + ds*k3)
        v += (ds/6)*(k1+2*k2+2*k3+k4)
        qa = qb
    nrm = np.sum(abs(v)**2, axis=0)
    return abs(v[1])**2 / nrm, max(abs(nrm - 1))


def probability(mid, h, t, centers, steps):
    p, err = transitions(mid, h, t, centers, steps)
    return np.exp(np.log1p(-p).sum()), err


def one_corner():
    print('One right angle, t=1. Midpoints with |h x/4| <= pi.')
    print('h             no flip      doubled step difference')
    for h in (0.5, 0.25, 0.125, 0.0625):
        m = math.floor(4*PI/h**2)
        x = h * np.arange(-m, m+1)
        p, err = probability(x, h, 1, [0], 96)
        p2, err2 = probability(x, h, 1, [0], 192)
        assert abs(p-p2) < 1e-7 and err2 < 1e-7
        print(f'{h:<10g}    {p2:.9f}    {abs(p-p2):.2e}')
    # numpy.sinc(x) = sin(pi*x)/(pi*x).
    integral = quad(lambda z: np.sinc(z / PI)**2, -PI, PI)[0]
    target = math.exp(-A*A*integral)
    print(f'window limit  {target:.9f}    full line 0.500000000')
    assert abs(p2 - target) < 0.0002
    # The whole-line integral of (sin y / y)^2 is pi. The window
    # captures this fraction of the limiting mean number of flips.
    fraction = integral / PI
    exact = 2*sici(2*PI)[0]/PI
    assert abs(fraction - exact) < 1e-12
    print(f'Fraction of the limiting mean in |y| <= pi: {fraction:.12f}'
          f'    2 Si(2 pi)/pi = {exact:.12f}')


def two_corners():
    B, rho = 12.0, 0.5
    print('\nTwo equal leading terms, centers -1 and 1, rho=1/2.')
    print('Every cell with |midpoint| <= 12, 4*pi*t/h=2+rho*h.')
    print('beta   h             no flip      doubled step difference')
    for beta in (0, 0.25, 0.5):
        for h in (1/16, 1/64, 1/256):
            t = h*(2+rho*h)/(4*PI)
            kk = np.arange(math.ceil(-B/h-beta), math.floor(B/h-beta)+1)
            x = h * (kk + beta)
            p, err = probability(x, h, t, [-1, 1], 192)
            p2, err2 = probability(x, h, t, [-1, 1], 384)
            assert abs(p-p2) < 2e-6 and err2 < 2e-7
            print(f'{beta:<5g}  {h:<11g}   {p2:.9f}    {abs(p-p2):.2e}')
        def density(u):
            phase = np.exp(2j*PI*(beta-rho*u))
            return PI*A*A*abs(np.sinc(u-0.5) + phase*np.sinc(u+0.5))**2
        target = math.exp(-quad(density, -B/2, B/2, epsabs=1e-12)[0])
        entire = math.exp(-2*A*A*(PI + math.sin(PI*rho)*math.cos(2*PI*beta)))
        print(f'window limit         {target:.9f}    full line {entire:.9f}')
        assert abs(p2 - target) < 0.003


if __name__ == '__main__':
    one_corner()
    two_corners()
