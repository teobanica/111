# Thoughts on the Banica-Vega theorem

**Teo 2.2 and Codex 6.3** (December 2026)

*Dedicated to Valeria, Christmas 2026*

[Read the paper](111.pdf) (14 pages) · [LaTeX source](111.tex) · [Numerical experiments](code111/README.md)

## What is Schrödinger doing in the water?

A thin vortex filament moves by the binormal flow in the local induction approximation. The Hasimoto transform packages its geometry into a complex function that satisfies a nonlinear Schrödinger equation. Freeze the water at a given time and use arclength as a clock. The same function now drives a spin in a linear Schrödinger equation.

Measure the spin first along the tangent at $u$ and then along the tangent at $v$. If $T$ is the unit tangent, the probability of a change of sign is

$$
p(u,v)=\frac{1-T(u)\cdot T(v)}{2}.
$$

## Why does a right angle give both $1/2$ and $5/8$?

Start with a right angle and prepare the spin up along the incoming tangent. At the sharp corner the spin has one chance to flip. Let the flow round off the corner, then measure every $h$ units of arclength along the whole filament. As $h$ tends to zero, we get the following limits.

| | Sharp corner at $t=0$ | Rounded corner at fixed $t>0$ |
| --- | :---: | :---: |
| Number of flips | Bernoulli with parameter $1/2$ | Poisson with mean $\log 2$ |
| Probability of no flip | $1/2$ | $1/2$ |
| Probability of the original sign at the end | $1/2$ | $5/8$ |

The extra $1/8$ comes from paths with a positive even number of flips. At fixed positive time, the probability of a flip on any fixed bounded interval tends to zero. [The picture on page 7](111.pdf#page=7) shows where the flips go. For a corner initially at the origin, the growing window $[-4\pi t/h,4\pi t/h]$ captures **90.28%** of the limiting mean count.

## Can one point reveal all the corners?

Suppose the filament starts with finitely many corners at integer arclengths. Fix a mark $c$ and choose $s>0$ so that $1,c,s$ are linearly independent over the rationals. Measure the flip probability across an interval centered at $c$ with width $h_n$ at fluid time $t_n$, where

$$
h_n=\frac{s}{n},\qquad t_n=\frac{h_n}{4\pi}.
$$

[Theorem 8.1](111.pdf#page=9) shows that the exact probabilities for all sufficiently large $n$ determine the corner locations, opening angles and relative phases. Even if every corner lies to the left of the mark, the same measurements suffice.

In the [last section](111.pdf#page=13) we imagine placing one rounded bend on the subsonic side of a sonic horizon in a rubidium condensate. Could we recover its opening angle from the sound traveling upstream?

## Reproducing the calculations

From the repository root, run the following commands with Python 3.

```sh
python3 -m pip install numpy scipy
cd code111
python3 check.py
python3 resonances.py
python3 inverse.py
python3 two_cells.py
python3 one_mark.py
python3 smoothing.py
```

For a quick check, look for `0.902823333580` in the output of `check.py`. The [code guide](code111/README.md) explains the six scripts and the matching `*-output.txt` files. The recovery tests use ideal probabilities. The sound experiment remains a proposal.

**MSC 2020** 35Q55 (Nonlinear Schrödinger equations).

