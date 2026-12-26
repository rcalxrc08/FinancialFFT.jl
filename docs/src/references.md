```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Reference</span> Bibliography</p>
```

# References


```@raw html
<nav class="fc-toc">
<a href="#Fourier-pricing"><b>01</b>Fourier pricing</a>
<a href="#Models"><b>02</b>Models</a>
<a href="#Tail-bounds"><b>03</b>Tail bounds</a>
<a href="#Calibration"><b>04</b>Calibration</a>
<a href="#Implicit-function-theorem"><b>05</b>Implicit function theorem</a>
<a href="#Sensitivities-from-densities"><b>06</b>Sensitivities from densities</a>
<a href="#Fourier-Greeks"><b>07</b>Fourier Greeks</a>
</nav>
</div>
```
## Fourier pricing

- P. Carr and D. B. Madan, *Option Valuation Using the Fast Fourier Transform*, Journal of Computational Finance 2(4),
  61–73, 1999. The damped call transform and its FFT ([`CarrMadanMethod`](@ref)).
- A. L. Lewis, *A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes*, 2001,
  [SSRN 282110](https://ssrn.com/abstract=282110). The integral along the line ``\operatorname{Im} u = 1/2``
  ([`LewisMethod`](@ref), [`CarrMadanLewisMethod`](@ref)).
- F. Fang and C. W. Oosterlee, *A Novel Pricing Method for European Options Based on Fourier-Cosine Series
  Expansions*, SIAM Journal on Scientific Computing 31(2), 826–848, 2008. The COS method ([`CosMethod`](@ref),
  [`CosDensityMethod`](@ref)), and the rule of the cumulants for its range that the package replaces with a Chernoff
  bound ([Truncation range](@ref)).
- R. W. Lee, *Option Pricing by Transform Methods: Extensions, Unification, and Error Control*, Journal of Computational
  Finance 7(3), 51–86, 2004. Bounds of the truncation and of the sampling error of the Fourier methods from the moments of the
  model ([Error control](error_control.md)).
- L. N. Trefethen and J. A. C. Weideman, *The Exponentially Convergent Trapezoidal Rule*, SIAM Review 56(3), 385–458,
  2014. Why the trapezoidal rule converges geometrically on the Lewis line.
- G. Junike and K. Pankrashkin, *Precise Option Pricing by the COS Method – How to Choose the Truncation Range*, Applied
  Mathematics and Computation 421, 126935, 2022. A range for the COS method from Markov's inequality.
- C. W. Clenshaw, *A Note on the Summation of Chebyshev Series*, Mathematical Tables and Other Aids to Computation
  9(51), 118–120, 1955. The recurrence that sums the cosine series of a smile, and of a density, at one `sincos` per
  point.
- W. M. Gentleman, *An Error Analysis of Goertzel's (Watt's) Method for Computing Fourier Coefficients*, The Computer
  Journal 12(2), 1969. Reinsch's form of the recurrence, accurate near ``\theta = 0`` ([Summing the series of a smile](@ref)).
- J. Oliver, *An Error Analysis of the Modified Clenshaw Method for Evaluating Chebyshev and Fourier Series*, IMA Journal
  of Applied Mathematics 20(3), 379–391, 1977. The error bounds of the plain and modified recurrences.
- A. Fog, *Instruction Tables: Lists of Instruction Latencies, Throughputs and Micro-Operation Breakdowns for Intel, AMD
  and VIA CPUs*, Technical University of Denmark, <https://www.agner.org/optimize/instruction_tables.pdf>. The latency
  and throughput of fused multiply-adds, which set how many strikes one loop should sum.
- J. Revels, M. Lubin and T. Papamarkou, *Forward-Mode Automatic Differentiation in Julia*, arXiv:1607.07892, 2016.
  ForwardDiff's dual numbers, whose derivative in ``\theta`` the sums carry as a coefficient.

## Models

- R. C. Merton, *Option Pricing when Underlying Stock Returns Are Discontinuous*, Journal of Financial Economics
  3(1–2), 125–144, 1976.
- S. G. Kou, *A Jump-Diffusion Model for Option Pricing*, Management Science 48(8), 1086–1101, 2002.
- D. B. Madan, P. Carr and E. C. Chang, *The Variance Gamma Process and Option Pricing*, European Finance Review 2(1),
  79–105, 1998.
- O. E. Barndorff-Nielsen, *Processes of Normal Inverse Gaussian Type*, Finance and Stochastics 2(1), 41–68, 1998.
- S. L. Heston, *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency
  Options*, Review of Financial Studies 6(2), 327–343, 1993.
- H. Albrecher, P. Mayer, W. Schoutens and J. Tistaert, *The Little Heston Trap*, Wilmott Magazine, January 2007,
  83–92. The form of the Heston characteristic function that stays continuous in the maturity, used by the package.
- L. B. G. Andersen and V. V. Piterbarg, *Moment Explosions in Stochastic Volatility Models*, Finance and Stochastics
  11(1), 29–50, 2007. The time at which the moments of Heston explode, which bounds its truncation range.
- R. W. Lee, *The Moment Formula for Implied Volatility at Extreme Strikes*, Mathematical Finance 14(3), 469–480,
  2004. The slopes of the wings of the smile from the moment strip ([Moments and the wings of the smile](@ref)).
- S. Benaim and P. Friz, *Regular Variation and Smile Asymptotics*, Mathematical Finance 19(1), 1–12, 2009. When the
  upper limit of Lee's formula is a limit.

## Tail bounds

- H. Chernoff, *A Measure of Asymptotic Efficiency for Tests of a Hypothesis Based on the Sum of Observations*, Annals
  of Mathematical Statistics 23(4), 493–507, 1952. The exponential bound on the tails ([Chernoff bounds](@ref)).
- H. Cramér, *Sur un nouveau théorème-limite de la théorie des probabilités*, Actualités Scientifiques et
  Industrielles 736, 5–23, 1938. The rate of large deviations, the Legendre transform of the cumulant generating
  function.
- W. Squire and G. Trapp, *Using Complex Variables to Estimate Derivatives of Real Functions*, SIAM Review 40(1),
  110–112, 1998. The complex step that gives the cumulant generating function and its derivative in one evaluation
  ([Finding the minimum](@ref)).
- R. P. Brent, *Algorithms for Minimization without Derivatives*, Prentice-Hall, 1973, Chapter 4. The root finder of
  the truncation range.

## Calibration

- K. Levenberg, *A Method for the Solution of Certain Non-Linear Problems in Least Squares*, Quarterly of Applied
  Mathematics 2(2), 164–168, 1944.
- D. W. Marquardt, *An Algorithm for Least-Squares Estimation of Nonlinear Parameters*, Journal of the Society for
  Industrial and Applied Mathematics 11(2), 431–441, 1963. The damping scaled by the diagonal of ``J^\top J``
  ([Levenberg–Marquardt](@ref)).
- J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd edition, Springer, 2006, Chapter 10: nonlinear least
  squares, Gauss–Newton and Levenberg–Marquardt.
- P. Jäckel, *Let's Be Rational*, Wilmott 2015(75), 40–53, 2015. The implied volatility of `blsimpv` in
  FinancialToolbox.jl, used for the model and quoted volatilities.

## Implicit function theorem

- W. Rudin, *Principles of Mathematical Analysis*, 3rd edition, McGraw-Hill, 1976, Theorem 9.28.
- S. G. Krantz and H. R. Parks, *The Implicit Function Theorem: History, Theory, and Applications*, Birkhäuser, 2002.

It gives the derivatives of the model volatilities ([Derivatives of the model volatilities](@ref)) and the sensitivities
of the calibrated parameters to the quotes ([Sensitivity of the calibrated parameters to the quotes](@ref)) without
differentiating a solver.

## Sensitivities from densities

- M. Broadie and P. Glasserman, *Estimating Security Price Derivatives Using Simulation*, Management Science 42(2),
  269–285, 1996. The likelihood ratio method, whose weights are the scores of a [`density`](@ref).
- M. B. Giles, *Vibrato Monte Carlo Sensitivities*, in Monte Carlo and Quasi-Monte Carlo Methods 2008, Springer, 2009,
  369–382.

## Fourier Greeks

- E. Eberlein, K. Glau and A. Papapantoleon, *Analysis of Fourier Transform Valuation Formulas and Applications*,
  Applied Mathematical Finance 17(3), 211–240, 2010, [arXiv:0809.3405](https://arxiv.org/abs/0809.3405). The
  hypotheses of the Fourier price and of its derivatives in ``S_0`` ([The Dual Spectral Theorem](spectral.md)).
- F. De Olivera and E. Mordecki, *Computing Greeks for Lévy Models: the Fourier Transform Approach*, 2014,
  [arXiv:1407.1343](https://arxiv.org/abs/1407.1343). Fourier Greeks up to the third order, jump parameters included.
- T. Behrens, G. Junike and W. Schoutens, *Failure of Fourier Pricing Techniques to Approximate the Greeks*, 2023,
  [arXiv:2306.08421](https://arxiv.org/abs/2306.08421). Where the derivatives of the integrand stop being integrable
  (Variance Gamma at short maturities, [Limits](spectral.md#Limits)).
- N. Scaramuzzino, [The Spectral Theorem](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/spectral/), in the
  documentation of VibratoMonteCarlo.jl. The theorem in price space, and the hypotheses and proofs of the dual one.
