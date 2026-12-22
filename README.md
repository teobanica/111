# Thoughts on the Banica-Vega theorem

These calculations require Python 3, NumPy and SciPy. Run the scripts in this directory.

```sh
python3 check.py
python3 resonances.py
python3 inverse.py
python3 two_cells.py
python3 one_mark.py
python3 smoothing.py
```

The six scripts check tolerances and print the quantities they compute. The corresponding *-output.txt files record a reference run. Small platform-dependent rounding differences are expected. NumPy uses sinc(x) = sin(πx)/(πx).

## Forward problem

The spin starts up in each cell. The probability of a flip from either incoming sign is the same by unitarity. We solve i ψ' = H ψ with H = [[0, conjugate(q)], [q, 0]] / 2 by fourth-order Runge-Kutta, normalize at the end of each cell and form the no-flip product via log(1 − p). The probabilities are ideal. There is no Monte Carlo sampling.

The introductory example asks what fraction of the limiting mean number of flips lies between the first zeros of S(y) = sin(y)/y. In the coordinate y = hx/(4t), the whole-line integral of S² is π. **check.py** integrates S² from −π to π, divides by π and checks the result against 2 Si(2π)/π, where Si is the sine integral. The fraction is about 0.902823334, or 90.28%. In arclength the window is |x| ≤ 4πt/h. At fixed t, replacing h by h/2 doubles its width from 8πt/h to 16πt/h.

- **check.py** gives the finite-window probability for one right angle in Section 5 and the grid-shift table for two equal bends in Section 6. The one-corner drive is exact. The two-corner calculation drops a common phase. The code integrates the limiting density over the finite window separately, then evaluates the full-line formula. In x = D u coordinates, the limiting relative phase is 2π(β − ρu).
- **resonances.py** tests the linear integral identity in the proof of Theorem 6.1 for orders 1, 2 and 3, including exact alignment and an off-resonant control. It integrates each quadratic exponential by Fresnel functions and sums |J|²/4 over two finite index ranges. Here the radius parameter selects indices from −ceil(radius/h) to ceil(radius/h). Increasing this cutoff approaches the full-line prediction.

## Inverse problem

The three-corner table in Section 8 uses the coefficients (0.48, 0.21 + 0.38i, −0.29 + 0.43i) at the known locations 0, 1, 2. The two methods in this table use t = h/(4π) and infer squared moduli along with the pair products. The forward calculation uses the leading terms of the Banica-Vega expansion, including the relative logarithmic phases. As in the two-corner check, it omits the nonlinear remainder. The scripts solve the spin equation for those prescribed pulses. The article controls the remainder analytically in the limit. No finite vortex core is modeled.

- **inverse.py** implements Section 7. It takes 16 equally spaced offsets at each of 16 reciprocal mesh values in [L,L+1], with half-open windows. The zeroth harmonic on the three unit windows centered at 0, 1 and 2 gives a small linear system for the squared moduli. Harmonics 1 and 2 give all pair products, including two pairs with the same separation. The script uses 48 integration steps per cell.
- **two_cells.py** implements the two-mark calculation in Section 8. The only measured cells have centers √2 − 1 and √3 − 1. For n from N to N + floor(√N) − 1, their widths are h = (√3 − √2)/n. We compute p/(πh) for both cells. Fourier averages use weights proportional to sin²(π(r+1/2)/floor(√N)), where r = n − N. We combine the two estimates by least squares and remove the logarithmic phase at the block midpoint. The table uses 192 integration steps per cell. The script repeats with 384 steps to check convergence and also exercises the one-site and two-site cases.
- A final test puts the same amplitudes at −2, 2 and 3. The search uses all candidate sites from −2 through 4 at N = 10⁶, retaining pairs whose estimated product magnitude exceeds 0.01. This threshold is specific to the example. There is no bend on the closed interval [0,1] containing both marks.

The two methods use different mesh ranges. The table does not compare their efficiency. The exact identification theorem uses an entire tail of probabilities, and small signals or close frequencies can make recovery sensitive to noise at finite resolution.

## A single mark (Theorem 8.1)

Run **one_mark.py** in the same folder as two_cells.py. It imports the spin integrator and uses only the first mark c = √2 − 1. The width is h = (√3 − √2)/n. The two examples address different parts of the proof.

1. For a known pair of sites, the code computes a complex Fourier coefficient in three blocks centered at N, 2N and 3N, with N = 10⁶. Each block contains roughly the square root of its central index in samples. Centering and sine-squared weights reduce the effect of the slowly varying phase. The code tests integer branches for the phase at ratio 2 and selects the closest match at ratio 3. The average at frequency zero bounds the search in the limit. The two extra branches on either side provide a finite-sample margin. The first example uses sites 0 and 3 with coefficients 0.5 and 0.3 + 0.28i. The second has a phase change exceeding π at ratio 2. Both drives use the leading pulses, with 256 Runge-Kutta steps per cell.
2. For a single unknown bend, the self-similar drive is exact. SciPy's DOP853 integrates the original spin equation on the rescaled cell, retaining the quadratic phase. The code fits p/h at n = 2048, 4096 and 8192, infers the location from the first two coefficients, then recovers the squared modulus. Two test bends have identical leading coefficient, so the second coefficient is essential for this test. The additional sites −2 and 3 test bends on both sides of the mark.

The tests use ideal probabilities. They do not give uniform error bounds for noisy data or a universal number of meshes.

## Averaging along the filament (Section 9)

Run **smoothing.py** to check the spatial model.

- For the ratio r = w/h, Fourier quadrature of sinc²(u) sinc²(ru) checks the overlap factor F(r) at six ratios from 0 to 4. The code controls the tail outside [−256,256] separately.
- For two right angles at −1 and 1 with equal real amplitudes, w = h and D = 2, the code evaluates the averaged pulses with Fresnel integrals. It solves the spin equation for all cells with centers in [−12,12] using 64 and 128 Runge-Kutta steps per cell. It compares no-flip products at three shifts with independent quadrature for the window limit and the full-line expression.
- For a single bend, w = h and D = 1, the solver uses DOP853 with 16 and 32 Gauss-Legendre nodes for the box integral. It recovers the site and squared amplitude from p/h at the same three widths as in one_mark.py. The examples (0, 1/4) and (1, 1) now share the same first coefficient. The fit distinguishes them by the second coefficient.

### Varying the averaging width (Proposition 9.2)

The final part of **smoothing.py** keeps c = √2 − 1 and sets w = rh for r = 1/2, 3/2, 2, 3 and √3. Each ratio satisfies r(c − j) ∉ ℤ for every integer j. For r = √3 this follows from the irrationality of √6 − (1+j)√3. The solver integrates the spin equation with the full quadratic phase, using 32 Gauss-Legendre nodes to average the displacement of each bend.

- For one bend at −1 of squared amplitude 1/2, the fit recovers the site from b/a², then the mass from a = π|α|² sinc²(c − j) sinc²(r(c − j)). The three meshes are those used in **one_mark.py**. As a control, √2 gives r(c + 1) = 2 at the same site. The leading coefficient vanishes, and p/h falls by about a factor of four on each halving of h. Whether higher-order terms allow recovery at an exceptional ratio is a separate question.
- For three bends at −1, 0, 1 with the coefficients of the Section 8 table in that order, the test compares p/(πh) with the squared modulus of the predicted sum. The factors sinc(c − j) sinc(r(c − j)) keep their signs, which affect the interference. For each N from 128 to 8192 in steps of a factor of four, the table gives the largest absolute error for N ≤ n < N+8.

The averaging width is prescribed along the filament. These tests do not simulate a condensate, a transverse vortex core or a sonic horizon. The acoustic experiment in Section 9 is an open question.
