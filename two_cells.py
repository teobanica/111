"""Recover corners from probabilities on two short cells, as in Section 8.

Only the forward simulation uses the true coefficients.  The list of
candidate sites is a finite search range for this numerical illustration.
"""
from itertools import combinations
import numpy as np

pi = np.pi
c, d = np.sqrt(2)-1, np.sqrt(3)-1
locations = np.array([c, d])
sites = np.arange(3)
truth = np.array([0.48+0j, 0.21+0.38j, -0.29+0.43j])
pairs = list(combinations(sites, 2))


def simulate(n, amplitudes, steps=192, grid=sites, marks=locations):
    """RK4 for selected cells, simultaneously over a block of mesh indices n."""
    h = (d-c)/n[None, :]
    t = h/(4*pi)
    # x + r*h is a point in the cell with center x, -1/2 <= r <= 1/2.
    x = marks[:, None]
    coeff = [a*np.exp(-0.5j*abs(a)**2*np.log(t))/np.sqrt(t)
             for a in amplitudes]

    def field(r):
        return sum(b*np.exp(1j*pi*((x-j)**2/h + 2*r*(x-j) + h*r*r))
                   for j, b in zip(grid, coeff))

    def rhs(v, q):
        return -0.5j*np.array([q.conj()*v[1], q*v[0]])

    v = np.zeros((2, len(marks), len(n)), dtype=complex)
    v[0] = 1
    dx = h/steps
    f0 = field(-0.5)
    for k in range(steps):
        fm = field((k+0.5)/steps-0.5)
        f1 = field((k+1)/steps-0.5)
        a = rhs(v, f0)
        b = rhs(v+(dx/2)*a, fm)
        g = rhs(v+(dx/2)*b, fm)
        e = rhs(v+dx*g, f1)
        v += (dx/6)*(a+2*b+2*g+e)
        f0 = f1
    return abs(v[1])**2 / np.sum(abs(v)**2, axis=0)


def extract(n, probabilities, grid=sites):
    """Zero mode and complex off-diagonal modes. Use both cells by projection."""
    data = probabilities*n/(pi*(d-c))
    s = np.sinc(locations[:, None]-grid)
    taper = np.sin(pi*(np.arange(len(n))+0.5)/len(n))**2
    taper = taper/taper.sum()
    diag = data@taper
    modes = {}
    for j,k in combinations(range(len(grid)),2):
        a, b = grid[j], grid[k]
        freq = (b-a)*(c-(a+b)/2)/(d-c)
        col = s[:, j]*s[:, k]
        value = (data*np.exp(-2j*pi*(freq % 1)*n))@taper
        modes[j,k] = col@value/(col@col)
    return diag, modes, s**2


def recover(n, probabilities, support, grid=sites):
    """Given the indices of occupied sites in grid, recover their squared moduli and pair products."""
    diag, modes, weights = extract(n, probabilities, grid)
    squared = np.zeros(len(grid))
    if len(support) <= 2:
        squared[support] = np.linalg.lstsq(weights[:,support], diag, rcond=None)[0]
    else:
        def mag(j,k):
            return abs(modes[min(j,k),max(j,k)])
        for j in support:
            k,l = [k for k in support if k != j][:2]
            squared[j] = mag(j,k)*mag(j,l)/mag(k,l)
    logt = np.log((d-c)/(4*pi*n.mean()))
    products = {(j,k): modes[j,k]*np.exp(0.5j*(squared[j]-squared[k])*logt)
                for j,k in combinations(support,2)}
    return squared, products


def test():
    print('c = sqrt(2)-1, d = sqrt(3)-1, h = (d-c)/n, t = h/(4*pi)')
    print('Three occupied sites 0,1,2. Maximum absolute errors.')
    print('        N  samples    squared moduli      pair products       RK4 change')
    for N in (10**3, 10**4, 10**5, 10**6):
        n = N+np.arange(int(np.sqrt(N)))
        prob = simulate(n, truth, 192)
        a, z = recover(n, prob, list(sites))
        _, z2 = recover(n, simulate(n, truth, 384), list(sites))
        delta = max(abs(z2[key]-z[key]) for key in z)
        err_a = np.max(abs(a-abs(truth)**2))
        err_z = max(abs(z[j,k]-truth[j]*truth[k].conj()) for j,k in pairs)
        print(f'{N:9d}  {len(n):7d}    {err_a:14.4e}     {err_z:14.4e}    {delta:13.3e}')
    assert err_z < 1e-5 and err_a < 1e-5 and delta < 1e-7
    print('Last block, pair products and targets')
    for j,k in pairs:
        print(j,k, f'{z[j,k]:.7f}', f'{truth[j]*truth[k].conj():.7f}')
    # Check the two exceptional support sizes. Select a singleton by
    # comparing its ratio of diagonal means with the candidate ratios.
    single = np.array([0,0,truth[-1]])
    D,_,W = extract(n, simulate(n, single))
    chosen = np.argmin(abs(W[0]/W[1]-D[0]/D[1]))
    assert chosen == 2
    print('Singleton inferred at', chosen)
    double = truth.copy()
    double[1] = 0
    prob = simulate(n, double)
    _,modes,_ = extract(n,prob)
    active = max(modes, key=lambda pair:abs(modes[pair]))
    assert active == (0,2)
    a,z = recover(n,prob,list(active))
    print('Two sites inferred at', tuple(map(int,active)), 'squared moduli', a)
    assert np.max(abs(a-abs(double)**2)) < .002
    assert abs(z[0,2]-double[0]*double[2].conj()) < .005


    # A finite search on a larger candidate set. Neither mark borders
    # a bend. The receiver only knows the grid and the probabilities.
    grid = np.arange(-2,5)
    pulses = np.zeros(len(grid),complex)
    pulses[[0,4,5]] = truth
    p = simulate(n, pulses, grid=grid)
    _,modes,_ = extract(n,p,grid)
    strong = [q for q,z in modes.items() if abs(z) > 0.01]
    occupied = sorted({i for pair in strong for i in pair})
    print('Occupied sites inferred among integers from -2 to 4:', grid[occupied])
    assert np.array_equal(grid[occupied], [-2,2,3])
    a,z = recover(n,p,occupied,grid)
    err = max(abs(v-pulses[j]*pulses[k].conj()) for (j,k),v in z.items())
    print(f'Maximum product error in this search: {err:.4e}')
    assert err < .001


if __name__ == '__main__':
    test()
