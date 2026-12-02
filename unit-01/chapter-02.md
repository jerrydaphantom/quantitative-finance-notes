<a name="chap-classical-inference"></a>

# Chapter 2 — Classical Inference and Hypothesis Tests

[Textbook home](../README.md) · [Unit I contents](README.md)

## Contents

- [2.1 Normal, chi-squared and Student's $t$ distributions](#section-2-1)
- [2.2 Confidence intervals and their interpretation](#section-2-2)
- [2.3 Hypothesis testing, significance and p-values](#section-2-3)
- [2.4 Testing a linear restriction on several coefficients](#section-2-4)
- [2.5 Spectral decomposition and Gaussian whitening](#section-2-5)
- [2.6 Joint linear restrictions: exact $F$-tests](#section-2-6)
- [2.7 Wald statistics and nonlinear restrictions](#section-2-7)
- [2.8 Restricted versus unrestricted least squares](#section-2-8)

**Motivation.** Chapter 1 established the ordinary least-squares estimator, its conditional mean and covariance, and the residual variance estimator. We now turn these sampling properties into statistical inference: how uncertain is an estimated coefficient, and how much evidence is there against a proposed relationship? In quantitative research, the same questions arise when assessing factor exposures or testing several model restrictions jointly.

**Scope.** We develop exact finite-sample inference under the classical Gaussian regression model, beginning with normal, chi-squared and Student's $t$ distributions. We extend single-coefficient tests to linear contrasts and joint $F$-tests, explain the spectral and Gaussian geometry underlying their distributions, and distinguish exact inference from asymptotic nonlinear Wald tests. Robust covariance estimates and diagnostics are deferred to Chapter 3.

| **Section** | **Topic and principal goals** |
| --- | --- |
| 2.1 | Sampling distributions: normal, chi-squared and Student's $t$; the role of estimating error variance. |
| 2.2 | Confidence intervals: quantiles, construction and frequentist coverage. |
| 2.3 | Hypothesis testing: significance levels, $t$-statistics and p-values. |
| 2.4 | Linear contrasts: variance of a linear combination and single-restriction tests. |
| 2.5 | Spectral decomposition and Gaussian whitening: inverse square roots and chi-squared quadratic forms. |
| 2.6 | Joint linear restrictions: exact $F$-tests, covariance and equivalent restrictions. |
| 2.7 | Wald statistics: exact linear tests, nonlinear restrictions and asymptotic calibration. |
| 2.8 | Restricted least squares: constrained optimisation and equivalence of the two $F$-test formulations. |

**Notation and conventions.** We retain Chapter 1's notation: $n$ observations, $p$ coefficients (including the intercept when present), $X$ of full column rank, $n>p$, and $s^2=\operatorname{SSE}/(n-p)$. Unless otherwise stated, exact finite-sample regression inference is conditional on $X$ and assumes $\varepsilon\mid X\sim N_n(0,\sigma^2 I_n)$ with $\sigma^2>0$. The true coefficient vector $\beta$ is fixed; $\hat\beta$ and $s^2$ are random before observing the sample. The residual degrees of freedom are $\nu=n-p$ in regression; $\nu$ also denotes generic degrees of freedom in distribution definitions.

We use $H_0$ and $H_1$ for the null and alternative, $\alpha$ for the significance level, and $t_{a,\nu}$ for the $a$-quantile of Student's $t_\nu$. For the $F$ distribution, $F_{a;q,\nu}$ denotes its $a$-quantile. The contrast vector is $c\in\mathbb{R}^p$; $R\in\mathbb{R}^{q\times p}$ has full row rank for $q$ independent linear restrictions $R\beta=r$. We use $S=R(X^\top X)^{-1}R^\top$ for their design-covariance shape, not their estimated covariance. Nonlinear Wald calibration requires separate asymptotic regularity conditions.

<a name="section-2-1"></a>

## 2.1 Normal, chi-squared and Student's $t$ distributions

<a name="section-2-1-1"></a>

### 2.1.1 Normality and the estimator

**Normal distribution: parameter convention.**
For a univariate normal distribution, $Z\sim N(\mu,\tau^2)$ means $\mathbb{E} Z=\mu$ and $\operatorname{Var} Z=\tau^2$: the second argument is a *variance*, not a standard deviation.

If $Z\sim N(4,9)$, then its mean is $4$ and standard deviation is $3$; it does *not* equal $4$ on every realisation.

Under Gaussian regression errors and for a coefficient $j$,

$$
\frac{\hat\beta_j-\beta_j}{\sigma\sqrt{[(X^\top X)^{-1}]_{jj}}}
 \sim N(0,1).
$$

The denominator here contains the unknown *true* error standard deviation $\sigma$.

<a name="section-2-1-2"></a>

### 2.1.2 Chi-squared as squared Gaussian length

<a name="def-ch2-chisq"></a>

**Definition 2.1.1 — Chi-squared distribution.**

If $Z_1,\ldots,Z_\nu$ are independent standard normal variables, then

$$
Q=\sum_{i=1}^\nu Z_i^2\sim\chi^2_\nu.
\tag{2.1}
$$

For instance, $1^2+(-2)^2+(0.5)^2=5.25$ is a possible realisation of a $\chi^2_3$ variable. Its expectation is $\mathbb{E} Q=\nu$ because $\mathbb{E} Z_i^2=1$.

Under the Gaussian regression model, the residual projection $M$ has rank $n-p$. An orthogonal change of coordinates expresses the projected Gaussian error vector in $n-p$ independent $N(0,\sigma^2)$ coordinates. Consequently,

<a name="eq-chisq"></a>

$$
\boxed{Q=\frac{\operatorname{SSE}}{\sigma^2}=\frac{(n-p)s^2}{\sigma^2}\sim\chi^2_{n-p}.}
\tag{2.2}
$$

This identifies the full finite-sample distribution of the residual variance estimator, beyond its mean.

<a name="fig-ch2-chi-densities"></a>

![Figure 2.1: Chi-squared densities](figures/figure_2.1_chi_squared_densities.png)

**Figure 2.1.** Chi-squared densities for $\nu=1,5,10$. The vertical axis is truncated to show the shapes clearly; the $\chi^2_1$ density is unbounded near zero. The distributions become less right-skewed as the degrees of freedom increase.

Figure [2.1](#fig-ch2-chi-densities) illustrates the support and shape of the chi-squared family. Since $Q$ is a sum of squares, it is non-negative. For small $\nu$ the distribution is strongly right-skewed; as $\nu$ increases its mean shifts to the right and its relative skewness decreases. The density for $\nu=1$ diverges at zero, although there is no point mass there.

<a name="section-2-1-3"></a>

### 2.1.3 Why estimating $\sigma$ produces a Student's $t$ variable

<a name="def-ch2-t"></a>

**Definition 2.1.2 — Student's $t$ distribution.**

Suppose $Z\sim N(0,1)$ and $Q\sim\chi^2_\nu$ are independent. Then the defining relation for Student's $t$ is

$$
T=\frac{Z}{\sqrt{Q/\nu}}\sim t_\nu.
\tag{2.3}
$$

In the Gaussian regression setting, the standardised coefficient estimator and the residual sum of squares are independent: they depend on orthogonal projections of a jointly Gaussian error vector. Since $Q=(n-p)s^2/\sigma^2$,

$$
\frac{s}{\sigma}=\sqrt{\frac{Q}{n-p}},
$$

and therefore

<a name="eq-tstat"></a>

$$
\boxed{\frac{\hat\beta_j-\beta_j}{s\sqrt{[(X^\top X)^{-1}]_{jj}}}\sim t_{n-p}.}
\tag{2.4}
$$

The denominator is random because $s$ is estimated from data. Occasional small values of $s$ make large-magnitude $T$ more likely, giving the Student's $t$ distribution heavier tails than $N(0,1)$. As the degrees of freedom grow, $t_\nu$ approaches the standard normal distribution.

<a name="fig-ch2-normal-t"></a>

![Figure 2.2: Standard normal and Student’s t densities and tail probabilities](figures/figure_2.2_normal_student_t_comparison.png)

**Figure 2.2.** Standard normal and Student's $t$ distributions with $\nu=3,10$. Panel (a) compares densities; panel (b) compares $\Pr(|W|>a)$ for a variable $W$ with each of the displayed laws. The heavier tails at small degrees of freedom explain why classical small-sample inference uses larger critical values than normal inference at conventional significance levels.

Figure [2.2](#fig-ch2-normal-t) compares the standard normal with two Student's $t$ distributions. Their densities are symmetric about zero, but the $t$ distributions put more probability in the far tails. The right panel shows the two-sided tail probability on a logarithmic scale, making the difference visible even where all three densities are close to zero. These are the usual $t_\nu$ laws, not variance-matched versions of them; for $\nu>2$, their variance is $\nu/(\nu-2)$.

<a name="section-2-2"></a>

## 2.2 Confidence intervals and their interpretation

<a name="section-2-2-1"></a>

### 2.2.1 Why a two-sided 95% interval uses 97.5%

The standard normal distribution is symmetric, and

$$
\Pr(-1.96\le Z\le1.96)\approx0.95.
$$

The missing $5\%$ is split into $2.5\%$ in each tail. Thus the *upper* cutoff has $97.5\%$ of the probability to its left. For a $t$ variable with $\nu$ degrees of freedom, the corresponding upper cutoff is written $t_{0.975,\nu}$:

$$
\Pr(T_\nu\le t_{0.975,\nu})=0.975.
$$

A *one-sided* 95% confidence bound would instead use the 95th percentile.

For an estimated coefficient $\hat\beta_j$, equation [(2.4)](#eq-tstat) gives

$$
\Pr\!\left(-t_{0.975,n-p}\le
 \frac{\hat\beta_j-\beta_j}{\operatorname{SE}(\hat\beta_j)}
 \le t_{0.975,n-p}\ \middle|\ X\right)=0.95,
$$

where $\operatorname{SE}(\hat\beta_j)=s\sqrt{[(X^\top X)^{-1}]_{jj}}$. Rearranging yields the familiar interval

**Two-sided 95% coefficient confidence interval.**

<a name="eq-ch2-ci"></a>

$$
\hat\beta_j\ \pm\ t_{0.975,n-p}\operatorname{SE}(\hat\beta_j).
\tag{2.5}
$$

<a name="section-2-2-2"></a>

### 2.2.2 Confidence interval from six observations

<a name="ex-ch2-six"></a>

**Example 2.2.1 — Confidence interval from six observations.**

Take

$$
X=\begin{pmatrix}1&-2\\1&-1\\1&0\\1&0\\1&1\\1&2\end{pmatrix},\qquad
 y=\begin{pmatrix}-2\\-2\\1\\1\\2\\6\end{pmatrix}.
$$

Find the 95% confidence interval for the slope.

**Solution.** Here,

$$
X^\top X=\begin{pmatrix}6&0\\0&10\end{pmatrix},\qquad
 X^\top y=\begin{pmatrix}6\\20\end{pmatrix},\qquad
 \hat\beta=\begin{pmatrix}1\\2\end{pmatrix}.
$$

The residuals are $e=(1,-1,0,0,-1,1)^\top$, so $\operatorname{SSE}=4$, $n-p=6-2=4$ and $s^2=4/4=1$. The estimated slope variance is $s^2(1/10)=1/10$; hence $\operatorname{SE}(\hat\beta_1)=\sqrt{0.1}\approx0.3162$. With $t_{0.975,4}\approx2.776$,

$$
\begin{aligned}
\mathrm{CI}_{95\%}(\beta_1)
 &=2\pm2.776(0.3162)\\
 &\approx2\pm0.878\\
 &=\boxed{(1.122,\ 2.878)}.
\end{aligned}
$$

<a name="section-2-2-3"></a>

### 2.2.3 Confidence interval from ten observations

<a name="ex-ch2-ten"></a>

**Example 2.2.2 — Confidence interval from ten observations.**

Suppose $n=10$, $p=2$, $\hat\beta_1=1.2$, $\operatorname{SSE}=16$ and

$$
(X^\top X)^{-1}=\begin{pmatrix}1/10&0\\0&1/8\end{pmatrix}.
$$

Find the 95% confidence interval for the slope.

**Solution.** Then $n-p=8$, $s^2=16/8=2$, and

$$
\widehat{\operatorname{Var}}(\hat\beta_1)=2\cdot\frac18=\frac14,
 \qquad \operatorname{SE}(\hat\beta_1)=\frac12.
$$

Using $t_{0.975,8}\approx2.306$ gives

$$
\boxed{\mathrm{CI}_{95\%}(\beta_1)=1.2\pm2.306(0.5)=(0.047,2.353).}
$$

<a name="section-2-2-4"></a>

### 2.2.4 Frequentist coverage is not a posterior probability

**Frequentist coverage.** The true parameter $\beta_j$ is fixed. Across repeated random samples, the endpoints $L(Y),U(Y)$ change. A valid 95% confidence procedure satisfies

$$
\Pr\big(L(Y)\le\beta_j\le U(Y)\mid X\big)=0.95
$$

under the assumed model. Thus, about 95% of repeated intervals would cover the same fixed parameter. After observing a particular interval, the classical interpretation does *not* assign a 95% probability to that fixed parameter being inside it. A Bayesian credible interval has a different probabilistic interpretation.

<a name="section-2-3"></a>

## 2.3 Hypothesis testing, significance and p-values

<a name="section-2-3-1"></a>

### 2.3.1 A single-coefficient $t$-test

To test

$$
H_0:\beta_1=b_0,\qquad H_1:\beta_1\ne b_0,
$$

form the statistic

<a name="eq-single-t"></a>

$$
\boxed{T_{\mathrm{obs}}=\frac{\hat\beta_1-b_0}{\operatorname{SE}(\hat\beta_1)}.}
\tag{2.6}
$$

Under $H_0$ and the Gaussian regression assumptions, $T$ follows $t_{n-p}$. A two-sided level-$\alpha$ test rejects if $|T_{\mathrm{obs}}|>t_{1-\alpha/2,n-p}$. The significance level is fixed *before* examining the data and controls the Type I error probability (rejecting a true null) under the model.

<a name="section-2-3-2"></a>

### 2.3.2 What a p-value means

For a two-sided test, the p-value is

<a name="eq-pvalue"></a>

$$
\boxed{p_{\mathrm{val}}=\Pr\!\left(|T|\ge|T_{\mathrm{obs}}|\ \middle|\ H_0\right)
 =2\Pr\!\left(T_\nu\ge|T_{\mathrm{obs}}|\right),\quad\nu=n-p.}
\tag{2.7}
$$

It is the probability, *assuming the null hypothesis and statistical model*, of observing a statistic at least as extreme as the one obtained. It is *not* $\Pr(H_0\mid\text{data})$. A large p-value does not prove $H_0$; a small p-value does not imply a large economic effect.

<a name="section-2-3-3"></a>

### 2.3.3 Two tests using the same slope estimate

<a name="ex-ch2-two-tests"></a>

**Example 2.3.1 — Two tests using the same slope estimate.**

Continue the ten-observation example: $\hat\beta_1=1.2$, $\operatorname{SE}(\hat\beta_1)=0.5$, and $\nu=8$.
Test the two null values $0$ and $1.5$ at the 5% level.

**Solution.** **Test A: $H_0:\beta_1=0$.** Then

$$
T_{\mathrm{obs}}=\frac{1.2-0}{0.5}=2.4.
$$

The two-sided p-value is approximately $0.0432$. It is below $0.05$, so we reject at the 5% level. The 95% confidence interval $(0.047,2.353)$ excludes zero, as expected.

**Test B: $H_0:\beta_1=1.5$.** Then

$$
T_{\mathrm{obs}}=\frac{1.2-1.5}{0.5}=-0.6.
$$

The two-sided p-value is approximately $0.5651$. It exceeds $0.05$, so we do not reject at the 5% level. The same confidence interval contains $1.5$.

**Confidence intervals and two-sided tests.** For a *two-sided* $t$-test of $\beta_1=b_0$, rejection at the 5% level is equivalent to $b_0$ lying outside the corresponding 95% confidence interval, provided both use the same model, variance estimator and degrees of freedom.

<a name="section-2-4"></a>

## 2.4 Testing a linear restriction on several coefficients

<a name="section-2-4-1"></a>

### 2.4.1 The statistical object is a linear combination

Suppose the regression includes an intercept and two predictors, with coefficient vector $\beta=(\beta_0,\beta_1,\beta_2)^\top$. We want to test

$$
H_0:\beta_1+\beta_2=1,
 \qquad H_1:\beta_1+\beta_2\ne1.
$$

Let $\theta=\beta_1+\beta_2$. Its estimator is $\hat\theta=\hat\beta_1+\hat\beta_2$. By [(1.7)](chapter-01.md#eq-sumvar),

<a name="eq-sumslopes"></a>

$$
\begin{aligned}
\operatorname{Var}(\hat\theta\mid X)
 &=\operatorname{Var}(\hat\beta_1\mid X)+\operatorname{Var}(\hat\beta_2\mid X)
 +2\operatorname{Cov}(\hat\beta_1,\hat\beta_2\mid X).
\end{aligned}
\tag{2.8}
$$

The *coefficient covariance* cannot generally be ignored, even if the original observation errors are uncorrelated.

<a name="section-2-4-2"></a>

### 2.4.2 The contrast-vector method

Define the contrast vector $c=(0,1,1)^\top$. Then $c^\top\beta=\beta_1+\beta_2$. For any fixed $c$,

$$
\operatorname{Var}(c^\top\hat\beta\mid X)
 =c^\top\operatorname{Cov}(\hat\beta\mid X)c
 =\sigma^2c^\top(X^\top X)^{-1}c.
$$

Estimate $\sigma^2$ by $s^2$, giving

<a name="eq-contrastvar"></a>

$$
\widehat{\operatorname{Var}}(c^\top\hat\beta)=s^2c^\top(X^\top X)^{-1}c,
 \qquad
 \operatorname{SE}(c^\top\hat\beta)=s\sqrt{c^\top(X^\top X)^{-1}c}.
\tag{2.9}
$$

For the general *single* linear restriction $H_0:c^\top\beta=r$,

**Single-contrast $t$-test.**

<a name="eq-ch2-contrast-test"></a>

$$
T=\frac{c^\top\hat\beta-r}{s\sqrt{c^\top(X^\top X)^{-1}c}}
 \sim t_{n-p}\quad\text{under }H_0.
\tag{2.10}
$$

<a name="section-2-4-3"></a>

### 2.4.3 Testing $\beta_1+\beta_2=1$

<a name="ex-ch2-contrast"></a>

**Example 2.4.1 — Testing $\beta_1+\beta_2=1$.**

Take five observations:

$$
X=\begin{pmatrix}
 1&-1&-1\\
 1&0&1\\
 1&1&0\\
 1&0&0\\
 1&0&0
 \end{pmatrix},\qquad
 y=\begin{pmatrix}0\\3\\3\\3\\1\end{pmatrix}.
$$

Test $H_0:\beta_1+\beta_2=1$ against a two-sided alternative.

**Solution.** The Gram matrix, inverse and normal-equation right-hand side are

$$
X^\top X=\begin{pmatrix}5&0&0\\0&2&1\\0&1&2\end{pmatrix},\quad
 (X^\top X)^{-1}=\begin{pmatrix}1/5&0&0\\0&2/3&-1/3\\0&-1/3&2/3\end{pmatrix},\quad
 X^\top y=\begin{pmatrix}10\\3\\3\end{pmatrix}.
$$

Hence

$$
\hat\beta=(X^\top X)^{-1}X^\top y=\begin{pmatrix}2\\1\\1\end{pmatrix},\qquad
 c^\top\hat\beta=2.
$$

The residuals are $e=(0,0,0,1,-1)^\top$, so

$$
\operatorname{SSE}=2,\qquad n-p=5-3=2,\qquad s^2=1.
$$

The estimated covariance matrix is therefore exactly the displayed inverse. Read off its lower-right block:

$$
\widehat{\operatorname{Var}}(\hat\beta_1)=\frac23,\quad
 \widehat{\operatorname{Var}}(\hat\beta_2)=\frac23,\quad
 \widehat{\operatorname{Cov}}(\hat\beta_1,\hat\beta_2)=-\frac13.
$$

Using the scalar identity [(2.8)](#eq-sumslopes),

$$
\widehat{\operatorname{Var}}(\hat\beta_1+\hat\beta_2)
 =\frac23+\frac23+2\left(-\frac13\right)=\frac23.
$$

Equivalently, the matrix calculation gives

$$
(X^\top X)^{-1}c=\begin{pmatrix}0\\1/3\\1/3\end{pmatrix},\qquad
 c^\top(X^\top X)^{-1}c=\frac23.
$$

Since $s^2=1$, the standard error of the sum is $\sqrt{2/3}$. The test statistic is

$$
T=\frac{2-1}{\sqrt{2/3}}=\sqrt{\frac32}\approx1.225.
$$

The relevant reference distribution is $t_2$. Its two-sided 5% critical value is $t_{0.975,2}\approx4.303$; the p-value is approximately $0.345$. Therefore *we do not reject* the null hypothesis at the 5% level.

<a name="section-2-4-4"></a>

### 2.4.4 Quadratic form, variance, SE and $T$

<a name="ex-ch2-contrast-correction"></a>

**Example 2.4.2 — Quadratic form, variance, SE and $T$.**

Suppose $n=11$, $p=3$, $s^2=2$,

$$
\hat\beta=\begin{pmatrix}0.5\\0.9\\0.5\end{pmatrix},\qquad
 (X^\top X)^{-1}=\begin{pmatrix}
 1/11&0&0\\0&1/4&-1/8\\0&-1/8&1/4
 \end{pmatrix},\qquad c=\begin{pmatrix}0\\1\\1\end{pmatrix}.
$$

Test $H_0:c^\top\beta=1$ against a two-sided alternative.

**Solution.** First compute the *quadratic form*, before multiplying by $s^2$:

$$
(X^\top X)^{-1}c=\begin{pmatrix}0\\1/8\\1/8\end{pmatrix},\quad
 c^\top(X^\top X)^{-1}c=\frac14.
$$

The estimated variance of the sum is $2\cdot\frac14=\frac12$, so its standard error is $\sqrt{1/2}=1/\sqrt2$. The estimated sum is $0.9+0.5=1.4$, whereas the null specifies $1$. Thus

$$
\boxed{T=\frac{1.4-1}{1/\sqrt2}=0.4\sqrt2\approx0.566.}
$$

There are $11-3=8$ residual degrees of freedom, and $|T|<2.306$, so we do not reject at the 5% level.

**Two common slips exposed by the exercise:** (i) $c^\top(X^\top X)^{-1}c=1/4$ is *not* the estimated variance; first multiply by $s^2=2$ to obtain $1/2$. (ii) The numerator is *estimate minus null value*, $1.4-1$, not merely the estimated sum $1.4$.

<a name="sec-whitening"></a>

<a name="section-2-5"></a>

## 2.5 Spectral decomposition and Gaussian whitening

The joint $F$-test is based on a standardised *vector* of estimated deviations. This requires matrix operations that generalize dividing a scalar random variable by its standard deviation. We first recall the finite-dimensional spectral theorem, then derive the relevant chi-squared quadratic form.

<a name="section-2-5-1"></a>

### 2.5.1 Orthogonal matrices and the finite-dimensional spectral theorem

<a name="def-ch2-orthogonal"></a>

**Definition 2.5.1 — Orthogonal matrix.**

A real square matrix $U=(u_1,\ldots,u_q)$ is *orthogonal* when its columns form an orthonormal basis, equivalently $U^\top U=I_q$.

The $(i,j)$ entry of $U^\top U$ is $u_i^\top u_j=\delta_{ij}$, so

<a name="eq-orthogonal"></a>

$$
U^\top U=I,\qquad \boxed{U^{-1}=U^\top}.
\tag{2.11}
$$

For square matrices, $U^\top U=I$ also implies $UU^\top=I$. Geometrically, orthogonal transformations preserve lengths and angles; their inverses reverse the corresponding rotations and reflections.

<a name="thm-ch2-spectral"></a>

**Theorem 2.5.2 — Finite-dimensional spectral theorem.**

Every real symmetric matrix $A=A^\top\in\mathbb{R}^{q\times q}$ possesses an orthonormal eigenbasis. Equivalently, there exist an orthogonal matrix $U$ and a real diagonal matrix $\Lambda$ with

$$
A=U\Lambda U^\top,\qquad \Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_q).
$$

If $A$ is positive definite, all eigenvalues satisfy $\lambda_j>0$.

*Proof sketch.* 
For the positivity statement, an eigenvector $u\ne0$ satisfies $u^\top Au=\lambda\|u\|^2>0$, hence $\lambda>0$. Eigenvectors associated with distinct eigenvalues are orthogonal because $u^\top Av=(Au)^\top v$ gives $(\lambda_u-\lambda_v)u^\top v=0$. The existence of an orthonormal eigenbasis follows by selecting a unit vector maximising the symmetric quadratic form (or its negative), obtaining an eigenvector via the Lagrange-multiplier condition, and repeating on the invariant orthogonal complement. This is the finite-dimensional proof mechanism; the compact-operator version is developed in [Appendix A](../appendices/appendix-a.md#app-compact).
$\square$

<a name="section-2-5-2"></a>

### 2.5.2 Positive-definite square roots and their transposes

<a name="def-ch2-inverse-root"></a>

**Definition 2.5.3 — Symmetric positive-definite inverse square root.**

For a symmetric positive-definite $A=U\Lambda U^\top$, define

<a name="eq-root"></a>

$$
A^{-1/2}=U\Lambda^{-1/2}U^\top,
 \qquad \Lambda^{-1/2}=\operatorname{diag}(\lambda_1^{-1/2},\ldots,\lambda_q^{-1/2}).
\tag{2.12}
$$

This is the *symmetric positive-definite inverse square root*.

Its transpose is itself:

$$
(A^{-1/2})^\top
 =(U\Lambda^{-1/2}U^\top)^\top
 =U(\Lambda^{-1/2})^\top U^\top
 =A^{-1/2},
$$

because diagonal matrices are symmetric and $(ABC)^\top=C^\top B^\top A^\top$. The notation $A^{-1/2}$ does *not* mean taking entrywise square roots.

Orthogonality $U^\top U=I$ yields both

<a name="eq-rootidentities"></a>

$$
\begin{aligned}
A^{-1/2}A^{-1/2}&=U\Lambda^{-1}U^\top=A^{-1},\\
 A^{-1/2}AA^{-1/2}&=U\Lambda^{-1/2}\Lambda\Lambda^{-1/2}U^\top=I.
\end{aligned}
\tag{2.13}
$$

These identities explain why the inverse square root is used to standardise a covariance matrix.

**Symmetric versus orthogonal.** Symmetry is $A^\top=A$; orthogonality is $A^\top=A^{-1}$. The symmetric inverse square root is generally *not* orthogonal. Its symmetry, rather than its orthogonality, justifies replacing $(A^{-1/2})^\top$ by $A^{-1/2}$ in covariance calculations.

<a name="section-2-5-3"></a>

### 2.5.3 Whitening a $2\times2$ covariance matrix

<a name="ex-ch2-whitening"></a>

**Example 2.5.1 — Whitening a $2\times2$ covariance matrix.**

Consider

$$
\Sigma=\begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

Find its inverse square root and verify the whitening identity.

**Solution.** The eigenvalues are $3$ and $1$. The corresponding orthonormal eigenvectors are $(1,1)^\top/\sqrt2$ and $(1,-1)^\top/\sqrt2$. Therefore

$$
U=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix},\quad
 \Lambda=\begin{pmatrix}3&0\\0&1\end{pmatrix},\quad
 \Sigma^{-1/2}=U\begin{pmatrix}1/\sqrt3&0\\0&1\end{pmatrix}U^\top.
$$

Direct multiplication verifies $\Sigma^{-1/2}\Sigma\Sigma^{-1/2}=I_2$. In the eigenvector directions, the original variances were $3$ and $1$; the inverse square root divides each component by its standard deviation.

<a name="section-2-5-4"></a>

### 2.5.4 From multivariate normal to chi-squared

<a name="prop-ch2-whitening"></a>

**Proposition 2.5.4 — Gaussian whitening and chi-squared quadratic form.**

If $d\sim N_q(0,\Sigma)$ with $\Sigma$ positive definite, then $\Sigma^{-1/2}d\sim N_q(0,I_q)$ and $d^\top\Sigma^{-1}d\sim\chi_q^2$.

*Proof.* 
Let $d$ be a jointly Gaussian random vector with mean zero and positive-definite covariance $\Sigma$:

$$
d\sim N_q(0,\Sigma).
$$

Set $Z=\Sigma^{-1/2}d$. The linear transformation of a Gaussian vector is Gaussian; by the covariance transformation rule,

$$
\begin{aligned}
\mathbb{E} Z&=0,\\
 \operatorname{Cov}(Z)&=\Sigma^{-1/2}\Sigma(\Sigma^{-1/2})^\top
 =\Sigma^{-1/2}\Sigma\Sigma^{-1/2}=I_q.
\end{aligned}
$$

Hence $Z\sim N_q(0,I_q)$, which means that $Z_1,\ldots,Z_q$ are independent standard normals. The *joint Gaussian* assumption matters: zero covariance alone does not generally imply independence.

By the definition of the chi-squared distribution,

$$
Z^\top Z=\sum_{j=1}^q Z_j^2\sim\chi_q^2.
$$

Using symmetry and [(2.13)](#eq-rootidentities),

<a name="eq-mahalanobis"></a>

$$
Z^\top Z=d^\top(\Sigma^{-1/2})^\top\Sigma^{-1/2}d
 =\boxed{d^\top\Sigma^{-1}d\sim\chi_q^2}.
\tag{2.14}
$$

$\square$

The scalar $d^\top\Sigma^{-1}d$ is the *squared Mahalanobis distance*: it measures squared deviation after accounting for every variance and covariance.

<a name="ex-ch2-diagonal"></a>

**Example 2.5.2 — Diagonal covariance and whitening.**

If $d\sim N_2(0,\operatorname{diag}(4,9))$, then

$$
d^\top\Sigma^{-1}d=\frac{d_1^2}{4}+\frac{d_2^2}{9}
 =\left(\frac{d_1}{2}\right)^2+\left(\frac{d_2}{3}\right)^2\sim\chi_2^2.
$$

The general formula does the same thing after first removing correlation.

<a name="sec-joint"></a>

<a name="section-2-6"></a>

## 2.6 Joint linear restrictions: exact $F$-tests

<a name="section-2-6-1"></a>

### 2.6.1 From one contrast to $q$ restrictions

A single hypothesis $c^\top\beta=r$ is described by one equation even if many coefficients appear in it. More generally, with $q$ independent restrictions,

<a name="eq-Rnull"></a>

$$
\boxed{H_0:R\beta=r},\qquad
 R\in\mathbb{R}^{q\times p},\quad r\in\mathbb{R}^q,\quad \operatorname{rank}(R)=q\le p.
\tag{2.15}
$$

For instance, when $\beta=(\beta_0,\beta_1,\beta_2)^\top$, testing $\beta_1=\beta_2=0$ corresponds to

$$
R=\begin{pmatrix}0&1&0\\0&0&1\end{pmatrix},\qquad r=\begin{pmatrix}0\\0\end{pmatrix}.
$$

The alternative is that at least one of the restrictions fails, not that every restriction is false.

Define the *deviation vector* and its design-covariance shape:

<a name="eq-dS"></a>

$$
\boxed{d=R\hat\beta-r},\qquad
 \boxed{S=R(X^\top X)^{-1}R^\top}.
\tag{2.16}
$$

Under $H_0$, unbiasedness gives

$$
\mathbb{E}[d\mid X]=R\beta-r=0,
$$

and the covariance transformation identity yields

<a name="eq-dcov"></a>

$$
\operatorname{Cov}(d\mid X)=R\operatorname{Cov}(\hat\beta\mid X)R^\top=\sigma^2 S.
\tag{2.17}
$$

Full rank of $X$ and $R$ makes $S$ symmetric positive definite, because for $v\ne0$,

$$
v^\top Sv=(R^\top v)^\top(X^\top X)^{-1}(R^\top v)>0,
$$

where $R^\top v\ne0$ since $R$ has full row rank.

<a name="section-2-6-2"></a>

### 2.6.2 Deriving the numerator's chi-squared distribution

Assume the additional *joint Gaussian* error condition $\varepsilon\mid X\sim N_n(0,\sigma^2I_n)$. Since $d$ is an affine transformation of $\hat\beta$, the preceding mean and covariance calculations give

$$
d\mid X,H_0\sim N_q(0,\sigma^2S).
\tag{2.18}
$$

As in Section [2.5](#sec-whitening), define

$$
Z=\frac{1}{\sigma}S^{-1/2}d\sim N_q(0,I_q).
$$

Consequently,

<a name="eq-chiq"></a>

$$
\boxed{Q=\frac{d^\top S^{-1}d}{\sigma^2}=Z^\top Z\sim\chi_q^2}.
\tag{2.19}
$$

This derives the quadratic form rather than merely asserting its distribution.

The Gaussian projection argument for OLS further gives

$$
V=\frac{(n-p)s^2}{\sigma^2}=\frac{\operatorname{SSE}}{\sigma^2}\sim\chi_{n-p}^2,
$$

and $V$ is independent of $Q$. The independence follows because $\hat\beta$ depends on $H\varepsilon$ and residuals depend on $(I-H)\varepsilon$, two orthogonal projections of a jointly Gaussian vector; their cross-covariance is zero, so they are independent.

<a name="def-ch2-F"></a>

**Definition 2.6.1 — $F$ distribution.**

If $Q\sim\chi^2_q$ and $V\sim\chi^2_\nu$ are independent, then $(Q/q)/(V/\nu)\sim F_{q,\nu}$.

Applying this definition,

<a name="eq-F"></a>

$$
\boxed{F=\frac{Q/q}{V/(n-p)}
 =\frac{(R\hat\beta-r)^\top\big[R(X^\top X)^{-1}R^\top\big]^{-1}(R\hat\beta-r)}{q\,s^2}
 \sim F_{q,n-p}\quad(H_0).}
\tag{2.20}
$$

Here $q$ and $n-p$ are the numerator and denominator degrees of freedom. Reject the null for sufficiently *large* $F$; the F-statistic is never negative.

<a name="section-2-6-3"></a>

### 2.6.3 Why a single-restriction $F$-test equals $T^2$

When $q=1$, put $R=c^\top$. Then $S=c^\top(X^\top X)^{-1}c$ is a positive scalar, and

$$
F=\frac{(c^\top\hat\beta-r)^2}{s^2c^\top(X^\top X)^{-1}c}=T^2.
$$

Hence $T\sim t_\nu$ implies $T^2\sim F_{1,\nu}$. Joint testing is the multivariate counterpart of squaring a standardised scalar deviation.

<a name="section-2-6-4"></a>

### 2.6.4 Independent slope estimates

<a name="ex-ch2-F-independent"></a>

**Example 2.6.1 — Independent slope estimates.**

Take $n=13$, $p=3$, $q=2$ with

$$
\hat\beta=\begin{pmatrix}0.2\\0.5\\1\end{pmatrix},\quad s^2=1,\quad
 (X^\top X)^{-1}=\begin{pmatrix}1/13&0&0\\0&1/4&0\\0&0&1/9\end{pmatrix}.
$$

Test $H_0:\beta_1=\beta_2=0$.

**Solution.** To test $H_0:\beta_1=\beta_2=0$, choose $R$ selecting the second and third coordinates and $r=0$. Then

$$
d=\begin{pmatrix}0.5\\1\end{pmatrix},\quad
 S=\begin{pmatrix}1/4&0\\0&1/9\end{pmatrix},\quad
 S^{-1}=\begin{pmatrix}4&0\\0&9\end{pmatrix}.
$$

Therefore

$$
d^\top S^{-1}d=4(0.5)^2+9(1)^2=10,\qquad
 \boxed{F=\frac{10}{2}=5}.
$$

With denominator degrees of freedom $n-p=10$, the 5% upper critical value is $F_{0.95;2,10}\approx4.103$. Since $5>4.103$, *reject* $H_0$. A larger F-statistic corresponds to greater evidence against the joint null.

<a name="section-2-6-5"></a>

### 2.6.5 Correlated slope estimates

<a name="ex-ch2-F-correlated"></a>

**Example 2.6.2 — Correlated slope estimates.**

Take $n=15$, $p=3$, $q=2$ with

$$
\hat\beta=\begin{pmatrix}0.2\\1\\1/2\end{pmatrix},\quad s^2=1,\quad
 (X^\top X)^{-1}=\begin{pmatrix}1/15&0&0\\0&1/3&-1/6\\0&-1/6&1/3\end{pmatrix}.
$$

Test $H_0:\beta_1=\beta_2=0$.

**Solution.** Again test $H_0:\beta_1=\beta_2=0$. Then

$$
d=\begin{pmatrix}1\\1/2\end{pmatrix},\quad
 S=\begin{pmatrix}1/3&-1/6\\-1/6&1/3\end{pmatrix}.
$$

Use the direct $2\times2$ inverse formula (the determinant is $1/12$):

$$
S^{-1}=\begin{pmatrix}4&2\\2&4\end{pmatrix}.
$$

The eigenvalues of $S$ are also easy to check: for a matrix of the form $\bigl(\begin{smallmatrix}a&b\\b&a\end{smallmatrix}\bigr)$, the eigenvalues are $a+b$ and $a-b$, here $1/6$ and $1/2$. Thus $S$ is positive definite, as required.

The quadratic form is

$$
S^{-1}d=\begin{pmatrix}5\\4\end{pmatrix},\qquad
 d^\top S^{-1}d=(1,1/2)\begin{pmatrix}5\\4\end{pmatrix}=7.
$$

Therefore

$$
\boxed{F=\frac7{2}=3.5}.
$$

The 5% critical value for $F_{2,12}$ is about $3.885$, so *do not reject*. Ignoring the off-diagonal covariances would produce an incorrect statistic.

<a name="section-2-6-6"></a>

### 2.6.6 Restrictions on linear combinations

<a name="ex-ch2-F-linear-combos"></a>

**Example 2.6.3 — Restrictions on linear combinations.**

Now take $n=18$, $p=3$, $q=2$ with

$$
\hat\beta=\begin{pmatrix}0.2\\1.3\\0.7\end{pmatrix},\quad
 s^2=\frac14,\quad
 (X^\top X)^{-1}=\begin{pmatrix}1/10&0&0\\0&1/4&0\\0&0&1/4\end{pmatrix}.
$$

Test

$$
H_0:\quad\beta_1+\beta_2=1,\qquad \beta_1-\beta_2=0.
$$

Compute the exact joint test statistic and decision.

**Solution.** The restriction system is

$$
R=\begin{pmatrix}0&1&1\\0&1&-1\end{pmatrix},\qquad
 r=\begin{pmatrix}1\\0\end{pmatrix}.
$$

Crucially, the coefficient vector is ordered $(\beta_0,\beta_1,\beta_2)$, so

$$
d=R\hat\beta-r=\begin{pmatrix}1.3+0.7-1\\1.3-0.7\end{pmatrix}
 =\begin{pmatrix}1\\0.6\end{pmatrix}.
$$

Meanwhile,

$$
S=R(X^\top X)^{-1}R^\top
 =\begin{pmatrix}1/2&0\\0&1/2\end{pmatrix},\qquad S^{-1}=\begin{pmatrix}2&0\\0&2\end{pmatrix}.
$$

Therefore

$$
d^\top S^{-1}d=2(1)^2+2(0.6)^2=2.72,\qquad
 \boxed{F=\frac{2.72}{2(1/4)}=5.44}.
$$

The upper 5% critical value is $F_{0.95;2,15}\approx3.682$; reject $H_0$.

<a name="section-2-6-7"></a>

### 2.6.7 An equivalent point-null formulation and a shortcut

<a name="ex-ch2-F-shortcut"></a>

**Example 2.6.4 — Equivalent point-null formulation.**

Revisit Example [2.6.3](#ex-ch2-F-linear-combos). Re-express the two restrictions as point restrictions on the slopes and calculate the joint statistic.

**Solution.** The two restrictions imply $\beta_1=\beta_2=1/2$. We may equivalently use

$$
\widetilde R=\begin{pmatrix}0&1&0\\0&0&1\end{pmatrix},\qquad
 \widetilde r=\begin{pmatrix}1/2\\1/2\end{pmatrix}.
$$

The estimated variance of each slope is $s^2(1/4)=1/16$, and the estimated covariance is zero. Thus the individual standardised deviations are

$$
T_1=\frac{1.3-1/2}{\sqrt{1/16}}=3.2,\qquad
 T_2=\frac{0.7-1/2}{\sqrt{1/16}}=0.8.
$$

Since the restrictions are uncorrelated, the joint quadratic form is the sum of their squared standardised deviations:

<a name="eq-averageT2"></a>

$$
\boxed{F=\frac{T_1^2+T_2^2}{2}=\frac{10.24+0.64}{2}=5.44.}
\tag{2.21}
$$

More generally, if the estimated covariance of $q$ restrictions is diagonal, $F=q^{-1}\sum_{j=1}^q T_j^2$. The shortcut is *not* generally valid when restrictions are correlated.

Why do equivalent restrictions give the same test? If $A$ is an invertible $q\times q$ matrix, then $(R,r)$ and $(AR,Ar)$ describe the same null. They yield $d_{\rm new}=Ad$ and $S_{\rm new}=ASA^\top$. Hence

$$
(Ad)^\top(ASA^\top)^{-1}(Ad)
 =d^\top A^\top A^{-\top}S^{-1}A^{-1}Ad
 =d^\top S^{-1}d.
$$

So any invertible re-expression of the same linear restrictions leaves $F$ unchanged.

**Diagnostic checks for hand calculations.** The matrix $S$ must be symmetric; $R\hat\beta-r$ must use the correct intercept–slope indexing; $s^2$ multiplies the coefficient covariance, not $S$ as defined in [(2.16)](#eq-dS); and the rejection region for an $F$-test is in the *upper* tail.

<a name="sec-wald"></a>

<a name="section-2-7"></a>

## 2.7 Wald statistics and nonlinear restrictions

<a name="section-2-7-1"></a>

### 2.7.1 Linear Wald statistic versus the exact $F$-test

For linear restrictions, the Wald quadratic form based on the estimated coefficient covariance is

<a name="eq-waldlinear"></a>

$$
W=(R\hat\beta-r)^\top\big[s^2R(X^\top X)^{-1}R^\top\big]^{-1}(R\hat\beta-r).
\tag{2.22}
$$

Since a scalar $s^2$ factors out of the inverse,

$$
\boxed{W=qF.}
$$

Under the classical Gaussian model, the *exact* finite-sample result is $W/q\sim F_{q,n-p}$ under $H_0$. In more general large-sample settings, the Wald statistic is compared with $\chi_q^2$ asymptotically; using $\chi_q^2$ as the exact finite-sample distribution would generally be wrong.

<a name="section-2-7-2"></a>

### 2.7.2 When the restriction is nonlinear

A fixed matrix $R$ can represent linear restrictions but cannot encode a squared-coefficient condition such as

$$
H_0:\quad \beta_1+\beta_2=0,\qquad \beta_1^2+\beta_2^2=1
$$

in the form $R\beta=r$. Instead define a differentiable vector-valued map $g:\mathbb{R}^p\to\mathbb{R}^q$ and test $g(\beta)=0$. In this example,

$$
g(\beta)=\begin{pmatrix}\beta_1+\beta_2\\\beta_1^2+\beta_2^2-1\end{pmatrix},\qquad
 J(\beta)=\frac{\partial g}{\partial\beta^\top}
 =\begin{pmatrix}0&1&1\\0&2\beta_1&2\beta_2\end{pmatrix}.
$$

The *Jacobian* $J$ plays the local role of $R$, but it is not itself a globally valid linear restriction matrix.

A first-order Taylor expansion gives

$$
g(\hat\beta)=g(\beta)+J(\beta)(\hat\beta-\beta)+\text{higher-order terms}.
$$

Under $H_0$, $g(\beta)=0$. Thus the multivariate delta method approximates the covariance by

$$
\widehat{\operatorname{Cov}}(g(\hat\beta))\approx s^2J(\hat\beta)(X^\top X)^{-1}J(\hat\beta)^\top.
$$

This leads to the *nonlinear Wald statistic*

<a name="eq-nonlinearwald"></a>

$$
\boxed{W_{\rm NL}=g(\hat\beta)^\top
 \big[s^2J(\hat\beta)(X^\top X)^{-1}J(\hat\beta)^\top\big]^{-1}g(\hat\beta).}
\tag{2.23}
$$

Under suitable regularity conditions, with $q$ locally independent restrictions and a valid asymptotic covariance estimate,

$$
W_{\rm NL}\xrightarrow{d}\chi_q^2\qquad\text{under }H_0.
$$

This is generally an *asymptotic*, not exact finite-sample, result. The Jacobian is evaluated at $\hat\beta$ for estimation, and it must have full row rank at the true null parameter for the standard result.

<a name="section-2-7-3"></a>

### 2.7.3 Geometry and an alternative test for the circle–line null

<a name="ex-ch2-circle-line"></a>

**Example 2.7.1 — A disconnected nonlinear null.**

Describe the null $\beta_1+\beta_2=0$, $\beta_1^2+\beta_2^2=1$ geometrically and construct an alternative to nonlinear Wald testing under the classical Gaussian model.

**Solution.** The restrictions $\beta_1+\beta_2=0$ and $\beta_1^2+\beta_2^2=1$ describe a line through the origin intersecting the unit circle. Solving yields exactly two possible slope vectors:

$$
(\beta_1,\beta_2)=\left(\frac1{\sqrt2},-\frac1{\sqrt2}\right)
 \quad\text{or}\quad
 \left(-\frac1{\sqrt2},\frac1{\sqrt2}\right).
$$

For the coefficient ordering $(\beta_0,\beta_1,\beta_2)$, both points can be described by the same selector matrix $R=\bigl(\begin{smallmatrix}0&1&0\\0&0&1\end{smallmatrix}\bigr)$ but two different vectors $r_+$ and $r_-$. The overall null is a *union* of two point null hypotheses, not one fixed linear restriction.

Under the classical Gaussian regression model, a valid (possibly conservative) level-$\alpha$ procedure is to conduct an exact $F$-test for each point and reject the union null only when *both* individual nulls are rejected. For any true null point, the probability of this joint rejection is at most the individual test's size $\alpha$. A nonlinear Wald test is another approach, with asymptotic calibration. The Jacobian has full row rank at both null points because its two slope-space rows $(1,1)$ and $(2\beta_1,2\beta_2)$ are linearly independent there.

**Three distinctions.** (i) $g(\beta)=0$ may describe a curved or disconnected parameter set. (ii) The Jacobian $J(\beta)$ is only a *local linearisation*. (iii) A nonlinear Wald statistic need not have the exact $F$ law, even when errors are Gaussian; asymptotic $\chi_q^2$ calibration requires regularity conditions.

<a name="sec-restricted-sse"></a>

<a name="section-2-8"></a>

## 2.8 Restricted versus unrestricted least squares

### Matrix-calculus refresher: normal equations and the constrained gradient
For any fixed symmetric matrix $G$ and fixed vectors $a,c$, elementary component differentiation gives

$$
\nabla_b\big((b-a)^\top G(b-a)\big)=2G(b-a),\qquad
 \nabla_b(c^\top b)=c.
$$

In particular, $\nabla_b\|y-Xb\|^2=-2X^\top(y-Xb)$, so $X^\top e_U=0$ at the unrestricted minimiser. For the constrained objective $\mathcal L(b,\lambda)=(b-\hat\beta)^\top G(b-\hat\beta)+2\lambda^\top(Rb-r)$, the second term contributes $2R^\top\lambda$ because $\lambda^\top Rb=(R^\top\lambda)^\top b$.

<a name="section-2-8-1"></a>

### 2.8.1 Constrained optimisation and the geometric identity

Let $G=X^\top X$ and suppose $X$ has full column rank. For $q$ linearly independent restrictions $R\beta=r$, define

$$
\hat\beta=\arg\min_b\|y-Xb\|^2,\qquad
 \tilde\beta=\arg\min_{Rb=r}\|y-Xb\|^2.
$$

Writing $e_U=y-X\hat\beta$ and using $X^\top e_U=0$, we find

$$
\begin{aligned}
\operatorname{SSE}_R&=\|e_U+X(\hat\beta-\tilde\beta)\|^2\\
 &=\operatorname{SSE}_U+(\hat\beta-\tilde\beta)^\top G(\hat\beta-\tilde\beta).
\end{aligned}
$$

This is Pythagoras in observation space: the extra fit discrepancy is orthogonal to the unrestricted residual. In particular, $\operatorname{SSE}_R\ge\operatorname{SSE}_U$.

To calculate $\tilde\beta$, minimise $(b-\hat\beta)^\top G(b-\hat\beta)$ subject to $Rb=r$. The Lagrangian is

$$
\mathcal L(b,\lambda)=(b-\hat\beta)^\top G(b-\hat\beta)+2\lambda^\top(Rb-r).
$$

Because $G=G^\top$, differentiation gives $\nabla_b\mathcal L=2G(b-\hat\beta)+2R^\top\lambda$. The stationary equation and the restriction imply

$$
\tilde\beta=\hat\beta-G^{-1}R^\top\lambda,
 \quad RG^{-1}R^\top\lambda=R\hat\beta-r.
$$

With $S=RG^{-1}R^\top$ and $d=R\hat\beta-r$, we obtain

<a name="eq-restricted-estimator"></a>

$$
\boxed{\tilde\beta=\hat\beta-G^{-1}R^\top S^{-1}d.}
\tag{2.24}
$$

Substitution into the Pythagorean identity gives

$$
\operatorname{SSE}_R-\operatorname{SSE}_U=d^\top S^{-1}RG^{-1}GG^{-1}R^\top S^{-1}d
 =\boxed{d^\top S^{-1}d}.
$$

Thus the covariance-matrix and restricted/unrestricted formulations are exactly identical:

**Equivalent exact $F$-test formulations.**

<a name="eq-ch2-sse-F"></a>

$$
F=\frac{d^\top S^{-1}d}{q\,s^2}
 =\frac{(\operatorname{SSE}_R-\operatorname{SSE}_U)/q}{\operatorname{SSE}_U/(n-p)}\sim F_{q,n-p}
\tag{2.25}
$$

under $H_0$ and the finite-sample Gaussian homoskedastic regression model, with $s^2=\operatorname{SSE}_U/(n-p)$.

<a name="section-2-8-2"></a>

### 2.8.2 Two formulas, one statistic

<a name="ex-ch2-SSE"></a>

**Example 2.8.1 — Two formulas, one statistic.**

Take $n=15$, $p=3$, $q=2$, $\hat\beta=(0.2,1.5,0.5)^\top$, $s^2=1/2$, and $H_0:\beta_1+\beta_2=1$, $\beta_1-\beta_2=0$.
Compute the $F$ statistic using both formulations (take $\operatorname{SSE}_R=10$ for the restricted fit).

**Solution.** With

$$
R=\begin{pmatrix}0&1&1\\0&1&-1\end{pmatrix},\quad
 r=\begin{pmatrix}1\\0\end{pmatrix},\quad
 (X^\top X)^{-1}=\operatorname{diag}(1/15,1/4,1/4),
$$

we get $d=(1,1)^\top$, $S=\operatorname{diag}(1/2,1/2)$, and $d^\top S^{-1}d=4$. Hence $F=4/[2(1/2)]=4$. The unrestricted $\operatorname{SSE}_U=(15-3)(1/2)=6$; if $\operatorname{SSE}_R=10$, the alternative formula gives $F=[(10-6)/2]/(6/12)=4$. As $4>F_{0.95;2,12}\approx3.885$, reject at 5%.

**Chapter synthesis — From sampling distributions to inference.** Gaussian projections give exact chi-squared and Student's $t$ distributions. Confidence intervals and tests quantify sampling uncertainty; linear contrasts and whitening extend scalar reasoning to joint $F$-tests. The constrained least-squares identity connects the covariance-based test to deterioration in model fit. Nonlinear Wald tests require asymptotic calibration rather than the exact $F$ law. Chapter 3 examines what changes when the classical covariance assumptions fail.

---

[Previous: Chapter 1](chapter-01.md) · [Unit I contents](README.md) · [Next: Chapter 3](chapter-03.md)
