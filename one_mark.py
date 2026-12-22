"""One fixed center, both parts of Theorem 8.1.

Use block ratios for a pair of sites. For a lone bend the order-h^2
coefficient is estimated from probabilities only, in the unrotated frame.
"""
import numpy as np
from scipy.integrate import solve_ivp
from two_cells import simulate, c, d, pi

s = d-c


def block(N, sites, amplitudes):
    """Simulate only the mark c. Return frequencies zero and omega_jk."""
    j, k = sites
    # Center the block so the logarithmic phase is evaluated at N.
    L = int(np.sqrt(N))//2
    n = N + np.arange(-L,L+1)
    h = s/n
    p = simulate(n, amplitudes, steps=256, grid=sites, marks=np.array([c]))[0]
    y = p/(pi*h)
    weights = np.sin(pi*(np.arange(len(n))+.5)/len(n))**2
    weights /= weights.sum()
    omega = ((k-j)*(c-(j+k)/2)/s) % 1
    return weights@y, weights@(y*np.exp(-2j*pi*omega*n))


def recover_pair(N, sites, blocks):
    """The receiver knows the sites. No coefficients enter this step."""
    j,k = sites
    sj,sk = np.sinc(c-j), np.sinc(c-k)
    zero, base = blocks[1]
    r2, r3 = [blocks[m][1]/base for m in (2,3)]
    # For exact limiting data |eta| <= zero/(2 min(sj^2,sk^2)).
    # Include two extra branches to allow for finite numerical errors.
    bound = zero/(2*min(sj**2,sk**2))
    K = int(np.ceil(bound*np.log(2)/(2*pi)))+2
    choices = (np.angle(r2) + 2*pi*np.arange(-K,K+1))/np.log(2)
    eta = choices[np.argmin(abs(np.exp(1j*choices*np.log(3))-r3/abs(r3)))]
    b = abs(base/(sj*sk))
    weights = np.hypot(eta,b) + np.array([eta,-eta])
    product = base*np.exp(1j*eta*np.log(s/(4*pi*N)))/(sj*sk)
    return eta, weights, product


def single_probability(j, mass, n):
    """Integrate the spin equation before the rotating-frame change.

    A constant phase may be removed. The remaining chirp has a quadratic
    term which is retained in the integration. mass is |alpha_j|^2.
    """
    h = s/n
    g = np.sqrt(pi*mass*h)

    def rhs(u,v):
        off = g*np.exp(1j*pi*(2*(c-j)*u+h*u*u))
        return -1j*np.array([off.conjugate()*v[1],off*v[0]])

    sol = solve_ivp(rhs,(-.5,.5),[1+0j,0j],method='DOP853',
                    atol=2e-16,rtol=3e-14)
    assert sol.success
    return abs(sol.y[1,-1])**2


def recover_single(n, probabilities):
    """Fit p/h versus h at h_n, h_2n, h_4n and recover the site first."""
    H = s/n
    ratios = np.array([1.,.5,.25])
    # Quadratic interpolation in h/H estimates a and b H.
    a,bH,_ = np.polynomial.polynomial.polyfit(ratios,probabilities/(H*ratios),2)
    R = (bH/H)/a**2
    z = (1+R*np.sin(pi*c)**2)*np.tan(pi*c)
    site = c-z/pi
    mass = a/(pi*np.sinc(c-round(site))**2)
    return a,site,mass


def test():
    print('Only one mark c = sqrt(2)-1. Pair recovery with known sites.')
    # The second pair has eta=5, for which the phase at ratio 2 wraps.
    for sites,alpha in [([0,3],np.array([.5,.3+.28j])),
                        ([-1,1],np.array([np.sqrt(10.36),.6j]))]:
        N = 10**6
        blocks = {r:block(r*N,sites,alpha) for r in (1,2,3)}
        eta,w,prod = recover_pair(N,sites,blocks)
        target = abs(alpha)**2
        expected = alpha[0]*alpha[1].conj()
        print(f'sites {sites}, eta {eta:.7f}, masses {w}, target {target}')
        print(f'pair product {prod:.7f}, target {expected:.7f}')
        assert max(abs(w-target)) < 0.001 and abs(prod-expected)<.005
    print('Lone bend, unknown site and squared amplitude')
    print('The first two examples have equal leading coefficients.')
    for j,mass in [(0,.25),(1,.25*((c-1)/c)**2),(-2,.25),(3,.1684)]:
        n = 2048
        data = np.array([single_probability(j,mass,m*n) for m in (1,2,4)])
        a,site,w = recover_single(n,data)
        expected = mass*pi*np.sinc(c-j)**2
        print(f'a {a:.9f}   site {site: .8f} -> {round(site):2d}   '
              f'mass {w:.8f} (target {mass:.8f})')
        assert abs(a-expected) < 1e-8
        assert abs(site-j) < .001 and abs(w-mass)<1e-7


if __name__ == '__main__':
    test()
