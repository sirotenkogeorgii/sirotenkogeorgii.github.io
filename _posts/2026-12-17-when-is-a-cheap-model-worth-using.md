---
layout: post
title: "When is a cheap model worth using?"
date: 2026-12-17
tags: [Monte Carlo, variance reduction, multifidelity, information theory]
mathjax: true
---

Suppose you want the mean of a quantity that is expensive to compute: the output of a fine-grid PDE solve, a long simulation, a human label. Often there is also a cheap way to compute something similar: a coarse grid, a surrogate, a model's prediction. Multilevel Monte Carlo methods (Heinrich 1998; Giles 2008, 2015) and multifidelity Monte Carlo methods (Peherstorfer, Willcox and Gunzburger 2016, 2018) combine many cheap evaluations with a few expensive ones, and in practice this is often much faster than using the expensive evaluations alone. But not always. When is the mixture actually cheaper?

My first guess was that the cheap model has to share enough information with the expensive one, and that this information must be cheaper to obtain through the cheap model. This is right, with two corrections. "Information" has to mean *explained variance*, not mutual information. And "enough" has a precise source: splitting the work between two models has a price of its own. Mixing wins if and only if the correlation between the two models exceeds the ratio of the geometric to the arithmetic mean of their costs.

## Setup

We want $$\mathbb E P_1$$, where one sample of $$P_1$$ costs $$C_1$$. A cheap model $$P_0$$ costs $$C_0=cC_1$$ with $$c<1$$. Both are functions of the same random input $$\omega$$, so we can evaluate them on the same sample. Write $$\sigma_0^2,\sigma_1^2$$ for their variances and $$\rho$$ for their correlation.

Cheap samples alone converge to $$\mathbb E P_0$$, not to $$\mathbb E P_1$$, however many we take. So the cheap model cannot replace the expensive one; it can only reduce how many expensive samples we need. The standard way to do this is a control variate. The estimator below is the two-model case of the multifidelity Monte Carlo (MFMC) estimator of Peherstorfer, Willcox and Gunzburger (2016). Draw $$\omega_1,\dots,\omega_{N_0}$$, evaluate $$P_0$$ on all of them and $$P_1$$ only on the first $$N_1\le N_0$$, and set

$$
\hat\mu=\frac1{N_1}\sum_{i=1}^{N_1}P_1(\omega_i)+\alpha\Big(\frac1{N_0}\sum_{i=1}^{N_0}P_0(\omega_i)-\frac1{N_1}\sum_{i=1}^{N_1}P_0(\omega_i)\Big).
$$

The bracket has mean zero, so $$\hat\mu$$ is unbiased for every $$\alpha$$. With the best coefficient $$\alpha=\rho\sigma_1/\sigma_0$$, a short computation (Peherstorfer, Willcox and Gunzburger 2016) gives

$$
\operatorname{Var}\hat\mu=\sigma_1^2\Big(\frac{1-\rho^2}{N_1}+\frac{\rho^2}{N_0}\Big).
$$

This formula contains the whole story. The variance of $$P_1$$ splits into a part the cheap model explains, $$\rho^2$$, and a part it does not, $$1-\rho^2$$. The explained part is averaged over all $$N_0$$ samples, at price $$C_0$$ each. The unexplained part is averaged only over the $$N_1$$ expensive ones, at price $$C_1$$ each.

Notice what the formula does not contain: accuracy. The model $$P_0=P_1+1000$$ is useless as an approximation and perfect as a control variate: $$\rho=1$$, and the shift cancels in the bracket. Conversely, a model with exactly the right mean but independent fluctuations has $$\rho=0$$ and is worthless. A cheap model has to move with the expensive one, not stay close to it.

## The threshold

The total cost is $$N_1C_1+N_0C_0$$ (the cheap evaluations on the first $$N_1$$ samples are counted in $$N_0$$). By Cauchy–Schwarz, for any $$a_0,a_1\ge0$$,

$$
\Big(\frac{a_1}{N_1}+\frac{a_0}{N_0}\Big)\big(N_1C_1+N_0C_0\big)\ \ge\ \big(\sqrt{a_1C_1}+\sqrt{a_0C_0}\big)^2,
$$

with equality when $$N_\ell\propto\sqrt{a_\ell/C_\ell}$$. Take $$a_1=1-\rho^2$$, $$a_0=\rho^2$$, and fix the variance at $$\varepsilon^2$$. Then the cheapest mixture costs $$\sigma_1^2\varepsilon^{-2}C_1\big(\sqrt{1-\rho^2}+\lvert\rho\rvert\sqrt c\big)^2$$, while expensive samples alone cost $$\sigma_1^2\varepsilon^{-2}C_1$$. The ratio is

$$
R(\rho,c)=\frac{\text{cost of the mixture}}{\text{cost of expensive samples alone}}=\Big(\sqrt{1-\rho^2}+\lvert\rho\rvert\sqrt c\Big)^2,
$$

and the optimal mixture uses $$N_0/N_1=\lvert\rho\rvert/\sqrt{(1-\rho^2)\,c}$$ cheap samples per expensive one. Both formulas are the two-model case of the results of Peherstorfer, Willcox and Gunzburger (2016), who solve this allocation problem for any number of models. The rule $$N_\ell\propto\sqrt{a_\ell/C_\ell}$$ is the same one Giles (2008) uses to allocate samples across levels in multilevel Monte Carlo. Solving $$R<1$$ gives

$$
\lvert\rho\rvert>\frac{2\sqrt c}{1+c}=\frac{\sqrt{C_0C_1}}{(C_0+C_1)/2}.
$$

The correlation must exceed the ratio of the geometric to the arithmetic mean of the two costs. Read the other way, with $$s=\sqrt{1-\rho^2}$$, the cheap model must satisfy $$c<(1-s)/(1+s)$$:

| Correlation $$\lvert\rho\rvert$$ | Cheap model must be cheaper by a factor of at least |
|---|---|
| 0.9 | about 2.5 |
| 0.5 | about 14 |
| 0.2 | about 98 |

A free model ($$c\to0$$) helps at any nonzero correlation. A model nearly as expensive as the original ($$c\to1$$) needs a correlation near 1.

One detail: the derivation ignored the constraint $$N_0\ge N_1$$. It never binds where it matters. Whenever $$R<1$$, the optimal ratio $$N_0/N_1$$ is greater than 1. In practice $$\rho$$ and the variances are unknown and are estimated from a small pilot run (Giles 2008; Peherstorfer, Willcox and Gunzburger 2016).

![Where mixing a cheap and an expensive model pays off]({{ site.baseurl }}/assets/images/cheap-expensive-threshold.png)
*(a) Mixing is cheaper above the curve $$\lvert\rho\rvert=2\sqrt c/(1+c)$$. The marked points are the rows of the table, labelled by the break-even cost ratio. (b) Speedup $$1/R$$ against correlation. For weak correlation and a moderately cheap model, mixing is slower than using the expensive model alone.*

## Why there is a threshold at all

Expand the square:

$$
R=\underbrace{(1-\rho^2)\cdot1+\rho^2\cdot c}_{\text{each part at its own price}}\;+\;\underbrace{2\lvert\rho\rvert\sqrt{c\,(1-\rho^2)}}_{\text{price of splitting}}.
$$

The first two terms are what you would pay if you could buy the unexplained variance at the expensive price and the explained variance at the cheap price. Their sum is $$1-\rho^2(1-c)$$, which is below 1 for every $$\rho\neq0$$. By that count, any shared information would help, however little of it there is.

The cross term is why that count is wrong. Look again at the variance formula: the unexplained part depends only on $$N_1$$, and the explained part only on $$N_0$$. Money spent on cheap samples does nothing for the unexplained part. Money spent on expensive samples does nothing for the explained part either, because the estimator subtracts the cheap model's values on those samples and replaces them with the cheap average. A single-level estimator wastes nothing: each expensive sample reduces both parts at once. The mixture buys the two parts separately, and each budget is partly wasted on the part it cannot reduce. Mixing wins exactly when the saving on the explained part, $$\rho^2(1-c)$$, exceeds this price of splitting.

## Shared information is explained variance

Is $$\rho^2$$ just an artefact of the linear estimator? Give the cheap model every advantage: make it free, so that we know the mean of any function $$g(P_0)$$ exactly, and allow any $$g$$. The best estimator then averages $$P_1-g(P_0)+\mathbb E g(P_0)$$ over the expensive samples. The best $$g$$ is $$\mathbb E[P_1\mid P_0]$$, and the speedup over plain Monte Carlo is

$$
S=\frac{\operatorname{Var}P_1}{\mathbb E\operatorname{Var}(P_1\mid P_0)}.
$$

The denominator is the variance of $$P_1$$ that no function of $$P_0$$ explains. This is the nonlinear version of $$1-\rho^2$$, and in a related statistical setting it is known to be the best possible: in semi-supervised mean estimation, where unlabelled covariates play the cheap model, Zhang, Brown and Cai (2019) show that $$\mathbb E\operatorname{Var}(Y\mid X)/n$$ cannot be beaten in a minimax sense.

How does this relate to mutual information? For jointly Gaussian $$P_0,P_1$$ we have $$\operatorname{Var}(P_1\mid P_0)=(1-\rho^2)\operatorname{Var}P_1$$ and $$I(P_0;P_1)=-\tfrac12\log(1-\rho^2)$$ (Cover and Thomas 2006, Ch. 8), so

$$
S=\frac1{1-\rho^2}=e^{2I(P_0;P_1)}.
$$

Here "shared information" is literally the right quantity. In general it is not. Let $$P_1$$ be uniform on $$[0,1]$$ and consider two cheap models built from its binary digits.

* **$$P_0$$ is the first $$k$$ digits.** Given $$P_0$$, $$P_1$$ is uniform on an interval of length $$2^{-k}$$, so $$S=4^k$$. The information is $$I=k\log2$$, so again $$S=e^{2I}$$.
* **$$P_0$$ is all the digits after the $$k$$-th.** Given $$P_0$$, $$P_1$$ is one of $$2^k$$ equally likely points spaced $$2^{-k}$$ apart, so $$\mathbb E\operatorname{Var}(P_1\mid P_0)=(1-4^{-k})/12$$ and $$S=1/(1-4^{-k})<4/3$$. But $$P_0$$ is a continuous function of $$P_1$$, so $$I=\infty$$.

The second model carries infinitely more information and is almost useless: it knows the fine details, while the variance sits in the leading digits.

One direction does survive. If $$P_1$$ has a density, the Gaussian maximises entropy at fixed variance, so each conditional variance is at least $$e^{2h(P_1\mid P_0=x)}/2\pi e$$. Cover and Thomas (2006, §8.6) prove this bound as an estimation counterpart of Fano's inequality. Averaging over $$x$$ with Jensen's inequality gives

$$
S\ \le\ \frac{\operatorname{Var}P_1}{N(P_1)}\,e^{2I(P_0;P_1)},\qquad N(X)=\frac{e^{2h(X)}}{2\pi e}\le\operatorname{Var}X,
$$

with equality in the last step for Gaussians (for the uniform distribution the prefactor is $$2\pi e/12\approx1.42$$). So little information limits the gain, but a lot of information does not guarantee one. The information has to be about the large-scale variation of the target.

## Remarks

**Many levels.** Multilevel Monte Carlo (Heinrich 1998; Giles 2008) applies the same argument repeatedly. With models $$P_0,\dots,P_L$$ of increasing cost, write $$\mathbb EP_L=\mathbb EP_0+\sum_{\ell\ge1}\mathbb E(P_\ell-P_{\ell-1})$$ and estimate each term independently. If $$V_\ell$$ is the variance of the $$\ell$$-th term ($$V_0=\operatorname{Var}P_0$$) and $$C_\ell$$ the cost of one sample of it, the same Cauchy–Schwarz argument gives a total cost of $$\varepsilon^{-2}\big(\sum_\ell\sqrt{V_\ell C_\ell}\big)^2$$ (Giles 2008, 2015). If the corrections were uncorrelated, plain Monte Carlo on $$P_L$$ would cost $$\varepsilon^{-2}C_L\sum_\ell V_\ell$$, and Cauchy–Schwarz once more gives

$$
\Big(\sum_\ell\sqrt{V_\ell C_\ell}\Big)^2\le\sum_\ell V_\ell\ \sum_\ell C_\ell .
$$

When costs grow geometrically, $$\sum_\ell C_\ell$$ is a constant times $$C_L$$, so the multilevel estimator loses at most a constant factor, with equality when $$V_\ell\propto C_\ell$$. It wins by a large factor when most of the variance lives where computation is cheap, that is, when $$V_\ell$$ decays faster than $$C_\ell$$ grows. Giles's complexity theorem (Giles 2008, Theorem 3.1; generalised in Giles 2015) makes this precise. PDEs with smoothing have this structure: coarse grids already capture most of the randomness. Cliffe, Giles, Scheichl and Teckentrup (2011) work this out for elliptic PDEs with random coefficients. The telescoping sum fixes every coefficient at 1, which is not optimal: Gorodetsky et al. (2020) show that such recursive estimators cannot reduce variance more than a single cheap model with known mean would, and Schaden and Ullmann (2020) study the best linear unbiased estimator over all levels.

**The machine-learning version.** Prediction-powered inference (Angelopoulos et al. 2023) estimates a mean $$\mathbb EY$$ from a few labelled pairs $$(X,Y)$$ and many unlabelled $$X$$. It averages a model's predictions $$f(X)$$ over the unlabelled data and corrects with $$Y-f(X)$$ on the labelled data. This is the two-level estimator above with $$\alpha=1$$, the network as the cheap model, and $$c\approx0$$. With $$\alpha$$ fixed at 1, a poor model can make the estimate worse than ignoring it. PPI++ (Angelopoulos, Duchi and Zrnic 2023) tunes $$\alpha$$, which is the optimal coefficient above. With $$c\approx0$$ the threshold is zero, so any correlated predictor helps, and the gain is at most $$S$$.

**An open end.** Everything above takes the cheap model as given and asks when to use it. The harder question is about the problem rather than the estimator: when does a cheap approximation that explains most of the variance exist at all? I don't know a general answer.

## References

- S. Heinrich. *Monte Carlo complexity of global solution of integral equations.* J. Complexity 14(2), 151–175 (1998).
- M. Giles. *Multilevel Monte Carlo path simulation.* Operations Research 56(3), 607–617 (2008).
- M. Giles. *Multilevel Monte Carlo methods.* Acta Numerica 24, 259–328 (2015).
- K. A. Cliffe, M. Giles, R. Scheichl, A. Teckentrup. *Multilevel Monte Carlo methods and applications to elliptic PDEs with random coefficients.* Comput. Vis. Sci. 14(1), 3–15 (2011).
- B. Peherstorfer, K. Willcox, M. Gunzburger. *Optimal model management for multifidelity Monte Carlo estimation.* SIAM J. Sci. Comput. 38(5), A3163–A3194 (2016).
- B. Peherstorfer, K. Willcox, M. Gunzburger. *Survey of multifidelity methods in uncertainty propagation, inference, and optimization.* SIAM Review 60(3), 550–591 (2018).
- A. Gorodetsky, G. Geraci, M. Eldred, J. Jakeman. *A generalized approximate control variate framework for multifidelity uncertainty quantification.* J. Comput. Phys. 408, 109257 (2020).
- D. Schaden, E. Ullmann. *On multilevel best linear unbiased estimators.* SIAM/ASA J. Uncertain. Quantif. 8(2), 601–635 (2020).
- A. Zhang, L. Brown, T. Cai. *Semi-supervised inference: general theory and estimation of means.* Ann. Statist. 47(5), 2538–2566 (2019).
- A. Angelopoulos, S. Bates, C. Fannjiang, M. Jordan, T. Zrnic. *Prediction-powered inference.* Science 382(6671), 669–674 (2023).
- A. Angelopoulos, J. Duchi, T. Zrnic. *PPI++: Efficient prediction-powered inference.* arXiv:2311.01453 (2023).
- T. Cover, J. Thomas. *Elements of Information Theory*, 2nd ed., Wiley (2006).
