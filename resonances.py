"""Section 6. Check the linear cell integral identity independently.

Here the only truncation is the finite set of cells. Their chirp integrals
are evaluated with SciPy's Fresnel functions, without periodizing.
"""
import numpy as np
from scipy.special import fresnel

pi = np.pi
h, beta = 1/64, 0.173
a = 0.5
minus, plus = a, a*np.exp(0.72j)


def linear_sum(D, radius):
    t = D*h/(4*pi)
    n = int(np.ceil(radius/h))
    edges = h*(np.arange(-n, n+2)+beta-0.5)
    scale = np.sqrt(2*pi*t)

    def integral(center):
        s, c = fresnel((edges-center)/scale)
        return np.sqrt(2*pi)*np.diff(c+1j*s)

    z = minus*integral(-1)+plus*integral(1)
    return (abs(z)**2).sum()/4


def test():
    print('Fresnel cell sums at h=1/64, beta=0.173; complex relative phase 0.72')
    print('order   rho        D      radius 128   radius 1024   full line')
    for ell, rho in [(1,.5), (2,-.25), (3,.15), (3,.53), (2,0), (0,0)]:
        D = (2+rho*h)/ell if ell else 1.5
        target = 2*pi*a*a
        if ell:
            z = minus*plus.conjugate()*np.exp(2j*pi*ell*beta)
            target += 2*(-1)**(ell+1)*np.sin(pi*ell*abs(rho))*z.real/ell
        x,y = linear_sum(D,128), linear_sum(D,1024)
        print(f'{ell:3}   {rho:5.2f}  {D:9.6f}    {x:9.6f}    {y:9.6f}    {target:9.6f}')
        assert x <= y <= target+1e-8 and target-y < .0006
    print('Order 0 denotes the off-resonant control D=1.5.')


if __name__ == '__main__':
    test()
