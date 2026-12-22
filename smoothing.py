"""Section 9. Box averages of the prescribed spatial pulses.

Run python3 -B smoothing.py with NumPy and SciPy. All one-mark checks
integrate the spin equation with the prescribed box average at t=h/(4*pi).
"""
import math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import fresnel

pi = math.pi
A = math.sqrt(math.log(2) / pi)


def box_factor(r):
    return 1 - r/3 if r <= 1 else 1/r - 1/(3*r*r)


def check_factor():
    """Check the overlap formula by quadrature in Fourier space.

    In units of h, the two normalized boxes have transforms sinc(u)
    and sinc(r*u). Integrate their squared product by unit intervals.
    """
    print('Box factor from the squared Fourier transform')
    print('w/h    quadrature    overlap')
    L = 256
    v, weight = np.polynomial.legendre.leggauss(32)
    u = np.arange(L)[:, None] + (v+1)/2
    for r in (0, .25, .5, 1, 2, 4):
        # Evenness cancels the Jacobian 1/2.
        value = np.sum(weight * (np.sinc(u)*np.sinc(r*u))**2)
        if r == 0:
            # At zero width the tail decays more slowly. Integrate
            # 2 sinc(u)^2 = (1 - cos(2 pi u))/(pi u)^2 on [L,infinity).
            cosine = quad(lambda x: x**-2, L, np.inf, weight='cos',
                          wvar=2*pi, epsabs=1e-12)[0]
            value += (1/L - cosine)/pi**2
            tail = 0.
        else:
            tail = 2/(3*pi**4*r*r*L**3)
        print(f'{r:<5g}  {value:.9f}   {box_factor(r):.9f}')
        assert abs(value - box_factor(r)) < tail + 2e-12


def no_flip(x, h, steps):
    """Evolve spins at all cell midpoints x, t=h/(2*pi), w=h."""
    def field(y):
        # sqrt(2*pi*t) = sqrt(h). SciPy returns S, C in that order.
        def primitive(z):
            s, c = fresnel(z/math.sqrt(h))
            return c + 1j*s
        return (math.sqrt(2*pi)*A/h) * sum(
            primitive(y-j+h/2) - primitive(y-j-h/2) for j in (-1, 1))

    def rhs(q, v):
        return -0.5j * np.array([q.conj()*v[1], q*v[0]])

    ds = h/steps
    left = x - h/2
    spin = np.zeros((2, len(x)), dtype=complex)
    spin[0] = 1
    qa = field(left)
    for k in range(steps):
        qm = field(left + (k+.5)*ds)
        qb = field(left + (k+1)*ds)
        k1 = rhs(qa, spin)
        k2 = rhs(qm, spin + ds*k1/2)
        k3 = rhs(qm, spin + ds*k2/2)
        k4 = rhs(qb, spin + ds*k3)
        spin += (ds/6)*(k1+2*k2+2*k3+k4)
        qa = qb
    norm = np.sum(abs(spin)**2, axis=0)
    p = abs(spin[1])**2 / norm
    return np.exp(np.log1p(-p).sum()), np.max(abs(norm - 1))


def check_pair():
    B = 12
    print('\nTwo equal right angles at -1 and 1, w=h, D=2')
    print('No flip on cells with |midpoint| <= 12')
    print('beta   h          RK4           step doubling difference')
    for beta in (0, .25, .5):
        phase = np.exp(2j*pi*beta)

        def density(u):
            # In the coordinate u=x/2 the relative phase is constant.
            return pi*A*A*abs(np.sinc(u-.5)**2 + phase*np.sinc(u+.5)**2)**2

        window = math.exp(-quad(density, -B/2, B/2, epsabs=1e-12)[0])
        entire = math.exp(-4*pi*A*A/3 - 2*A*A*phase.real/pi)
        for h in (1/16, 1/64, 1/256):
            k = np.arange(math.ceil(-B/h-beta), math.floor(B/h-beta)+1)
            x = h*(k+beta)
            coarse, _ = no_flip(x, h, 64)
            fine, err = no_flip(x, h, 128)
            print(f'{beta:<5g}  {h:<10g} {fine:.9f}   {abs(fine-coarse):.2e}')
            assert abs(fine-coarse) < 2e-8 and err < 1e-7
        print(f'window limit     {window:.9f}   full line  {entire:.9f}')
        assert abs(fine - window) < .0001 and 0 <= window - entire < .0001


c = math.sqrt(2) - 1
s = math.sqrt(3) - math.sqrt(2)


def probability(sites, coefficients, h, r, order):
    """Integrate a single cell, with pulse phases at c in coefficients.

    The bend at j is averaged over positions j + r*h*v. The rescaled
    arclength is u = (x-c)/h. Keep both linear and quadratic phases.
    """
    v, weight = np.polynomial.legendre.leggauss(order)
    v, weight = v/2, weight/2
    linear = 2*(c-np.asarray(sites))[:, None]
    prefactor = math.sqrt(pi*h)*np.asarray(coefficients)

    def rhs(u, spin):
        d = u - r*v
        off = prefactor @ (np.exp(1j*pi*d*(linear + h*d)) @ weight)
        return -1j*np.array([off.conjugate()*spin[1], off*spin[0]])

    sol = solve_ivp(rhs, (-.5, .5), [1+0j, 0j], method='DOP853',
                    atol=2e-16, rtol=3e-14)
    assert sol.success
    return abs(sol.y[1,-1])**2


def single_probability(j, mass, h, order, r=1):
    # The phase at the mark is immaterial for a lone bend.
    return probability([j], [math.sqrt(mass)], h, r, order)


def recover(widths, probabilities, r=1):
    """Infer the location from the first two coefficients of p/h."""
    H = widths[0]
    a, bH, _ = np.polynomial.polynomial.polyfit(
        widths/H, probabilities/widths, 2)
    ratio = (bH/H)/a**2
    z = (1 + ratio*math.sin(pi*c)**2)*math.tan(pi*c)
    site = c - z/pi
    d = c-round(site)
    mass = a/(pi*(np.sinc(d)*np.sinc(r*d))**2)
    return a, site, mass


def check_single():
    print('\nOne unknown bend, w=h, D=1, mark c=sqrt(2)-1')
    print('h=(sqrt(3)-sqrt(2))/n, n=2048,4096,8192')
    print('coefficient a  estimated site   estimated |alpha|^2   true site and mass')
    widths = s/np.array([2048, 4096, 8192])
    for j, mass in [(0, .25), (1, 1.), (-1, .5), (2, .5)]:
        def data(order):
            return np.array([single_probability(j, mass, h, order)
                             for h in widths])
        p = data(32)
        assert np.max(abs(p - data(16))/p) < 1e-10
        a, site, estimate = recover(widths, p)
        print(f'{a:.9f}   {site: .7f}        {estimate:.8f}            {j:2d}  {mass:g}')
        assert abs(a - pi*mass*np.sinc(c-j)**4) < 1e-8
        assert abs(site-j) < .0001 and abs(estimate-mass) < 1e-7


ratios = [('1/2', .5), ('3/2', 1.5), ('2', 2.), ('3', 3.),
          ('sqrt(3)', math.sqrt(3))]


def check_widths():
    """Recover a lone bend at the same mark for five admissible ratios."""
    print('\nOne unknown bend at -1, squared amplitude 0.5, w=r*h')
    print('r        coefficient a  estimated site   estimated |alpha|^2')
    j, mass = -1, .5
    widths = s/np.array([2048, 4096, 8192])
    for name, r in ratios:
        p = np.array([single_probability(j, mass, h, 32, r) for h in widths])
        a, site, estimate = recover(widths, p, r)
        target = pi*mass*(np.sinc(c-j)*np.sinc(r*(c-j)))**2
        print(f'{name:7}  {a:.9f}    {site: .7f}        {estimate:.8f}')
        assert abs(a/target - 1) < 1e-8
        assert abs(site-j) < .001 and abs(estimate-mass) < 1e-7

    # Control at the exceptional ratio sqrt(2), which has r*(c+1)=2.
    r = math.sqrt(2)
    p = np.array([single_probability(j, mass, h, 32, r) for h in widths])
    print('sqrt(2) control at site -1, p/h:', p/widths)
    assert np.allclose((p/widths)[1:]/(p/widths)[:-1], .25, rtol=1e-4, atol=0.)


def check_three():
    """Check signed weights in the interference of three averaged pulses."""
    sites = np.array([-1, 0, 1])
    alpha = np.array([.48, .21+.38j, -.29+.43j])
    d = c-sites
    print('\nThree bends at -1, 0, 1, w=r*h')
    print('Maximum absolute error in p/(pi*h) over N <= n < N+8')
    print('r          N=128       N=512       N=2048      N=8192')
    for name, r in ratios:
        factors = np.sinc(d)*np.sinc(r*d)

        def error(n):
            h = s/n
            phase = pi*d**2/h - .5*np.abs(alpha)**2*math.log(h/(4*pi))
            coefficients = alpha*np.exp(1j*phase)
            p = probability(sites, coefficients, h, r, 32)
            target = abs(coefficients @ factors)**2
            return abs(p/(pi*h)-target)

        sizes = (128, 512, 2048, 8192)
        errors = [max(error(n) for n in range(N, N+8)) for N in sizes]
        print(f'{name:7}  ' + '   '.join(f'{e:.3e}' for e in errors))
        assert max(N*e for N, e in zip(sizes, errors)) < .5
        assert errors[-1] < errors[0]/10


if __name__ == '__main__':
    check_factor()
    check_pair()
    check_single()
    check_widths()
    check_three()
