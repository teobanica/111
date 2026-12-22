"""Finite-window inverse test for a 3-corner leading Hasimoto pulse.

Run python3 inverse.py. Requires NumPy and SciPy. Integrate the *exact*
one-cell two-level system for the specified pulse, then demodulate log
no-flip probabilities. The nonlinear NLS remainder is omitted. Two pairs
have the same separation. No noise or Monte Carlo is used.
"""
import numpy as np
from scipy.integrate import quad

alpha = np.array([0.48+0j, 0.21+0.38j, -0.29+0.43j])
sites = np.array([0, 1, 2])
pi = np.pi
shifts = 16
frequencies = 16


def probelog(u, steps=48):
    """Sample all shifts on [-1/2,5/2) at reciprocal mesh u. Units are hbar=1."""
    h, t = 1/u, 1/(4*pi*u)
    # A rectangular array would need padding for non-integer u. Instead
    # interleave grids, with the shift index as the low radix digit.
    k = np.arange(int(np.ceil(-0.5*u*shifts)), int(np.ceil(2.5*u*shifts)))
    x = k / (u*shifts)
    mid = x
    beta = (k % shifts)/shifts
    coeff = alpha*np.exp(-0.5j*abs(alpha)**2*np.log(t))/np.sqrt(t)
    v = np.zeros((2, len(mid)), dtype=complex)
    v[0] = 1

    def q(r):
        return sum(a*np.exp((0.25j / t)*(mid + r*h - j)**2)
                   for a, j in zip(coeff, sites))

    def rhs(v, field):
        return -0.5j*np.array([field.conj()*v[1], field*v[0]])

    dx = h/steps
    f0 = q(-0.5)
    for k in range(steps):
        fm = q((k+0.5)/steps-0.5)
        f1 = q((k+1)/steps-0.5)
        a = rhs(v, f0)
        b = rhs(v+(dx/2)*a, fm)
        c = rhs(v+(dx/2)*b, fm)
        e = rhs(v+dx*c, f1)
        v += (dx/6)*(a+2*b+2*c+e)
        f0 = f1
    p = abs(v[1])**2 / np.sum(abs(v)**2, axis=0)
    return mid, beta, -np.log1p(-p)/shifts


def check(L):
    # Recover the diagonal from three fixed window integrals, to avoid
    # estimating pointwise densities from finite differences.
    gram = np.array([[pi*quad(lambda x:np.sinc(x-k)**2, j-.5, j+.5)[0]
                      for k in sites] for j in sites])
    pairs = [(0,1),(1,2),(0,2)]
    diag = np.zeros(len(sites))
    prod = np.zeros(len(pairs),dtype=complex)
    for r in range(frequencies):
        u = L + (r+0.5)/frequencies
        x, beta, cost = probelog(u)
        for j in sites:
            diag[j] += cost[(j-.5<=x) & (x<j+.5)].sum()/frequencies
        for b,(j,k) in enumerate(pairs):
            m = k-j
            I = (j<=x) & (x<k)
            phase = np.exp(2j*pi*m*((j+m/2)*u-beta[I]))
            prod[b] += (cost[I]*phase).sum()/frequencies
    mass = np.linalg.solve(gram,diag)
    mass_err = max(abs(mass-abs(alpha)**2))
    print(f'L = {L}: squared moduli {mass}, max error {mass_err:.4e}')
    errors = []
    for b,(j,k) in enumerate(pairs):
        m = k-j
        kap = pi*quad(lambda z: np.sinc(z)*np.sinc(z-m), 0, m)[0]
        eta = (mass[j]-mass[k])/2
        value = prod[b]*np.exp(1j*eta*np.log(1/(4*pi*L)))/kap
        target = alpha[j]*np.conj(alpha[k])
        errors.append(abs(value-target))
        print(f'{j},{k}  {value: .7f}   target {target: .7f}   error {errors[-1]:.4e}')
    return mass_err, max(errors)


if __name__ == '__main__':
    print("One time rule t = h/(4*pi), 16 shifts and 16 reciprocal meshes per block")
    for L in (16,64,256):
        a,b = check(L)
    assert a < 0.00025 and b < 0.0012
