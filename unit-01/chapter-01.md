<a name="chap-regression-foundations"></a>

# Chapter 1 — Regression Foundations and Least Squares

[Textbook home](../README.md) · [Unit I contents](README.md)

## Contents

- [1.1 The regression model and its assumptions](#section-1-1)
- [1.2 Probability and covariance refresher](#section-1-2)
- [1.3 Matrix algebra needed for OLS](#section-1-3)
- [1.4 Deriving ordinary least squares](#section-1-4)
- [1.5 Sampling distribution and covariance of OLS](#section-1-5)
- [1.6 Estimating noise variance: residuals and degrees of freedom](#section-1-6)

**Motivation.** Linear regression provides a starting point for understanding how mathematical models are estimated from data and how uncertainty in their estimated parameters can be quantified. This chapter develops the probability and matrix algebra needed for ordinary least squares (OLS), establishing the sampling properties that underpin the confidence intervals and hypothesis tests of Chapter 2.

**Scope.** We develop the finite-sample theory of OLS conditional on the design matrix, from the regression model and its assumptions to residual variance estimation. Gaussianity is introduced separately from the assumptions needed for unbiasedness and covariance; robust inference is deferred to Chapter 3.

| **Section** | **Topic and principal goals** |
| --- | --- |
| 1.1 | Regression model: scalar and matrix representations, errors, residuals and conditional moment assumptions. |
| 1.2 | Probability foundations: expectation, variance, covariance and the distinction between uncorrelatedness and independence. |
| 1.3 | Matrix algebra: inverses, rank, positive definiteness and covariance transformations. |
| 1.4 | Ordinary least squares: optimisation, uniqueness, normal equations and residual orthogonality. |
| 1.5 | Sampling properties: unbiasedness, coefficient covariance and Gaussian sampling distributions. |
| 1.6 | Noise variance: projection matrices, residual degrees of freedom and unbiased variance estimation. |

**Notation and conventions.** Throughout this chapter, $n$ denotes the number of observations and $p$ the total number of regression coefficients, including an intercept when present. We write $X\in\mathbb{R}^{n\times p}$ for the design matrix, $y\in\mathbb{R}^n$ for the response vector, $\beta\in\mathbb{R}^p$ for the fixed true coefficient vector, and $\varepsilon\in\mathbb{R}^n$ for the unobserved error vector. Vectors are columns unless stated otherwise; $x_i^\top$ is row $i$ of $X$. With an intercept and two slopes, the coefficient order is $(\beta_0,\beta_1,\beta_2)$.

The random estimator is $\hat\beta$, the fitted response is $\hat y=X\hat\beta$, and the residual vector is $e=y-\hat y$. Conditional finite-sample calculations treat $X$ as given. The common conditional error variance, when assumed, is $\sigma^2$; its residual-based estimate is $s^2$. The $m\times m$ identity is denoted by $I_m$. Full column rank and $n>p$ are invoked where needed; Gaussianity is an additional assumption, not a standing convention.

<a name="section-1-1"></a>

## 1.1 The regression model and its assumptions

<a name="section-1-1-1"></a>

### 1.1.1 From a scalar equation to a vector equation

A simple linear regression describes an outcome $y_i$ in terms of one predictor $x_i$:

<a name="eq-simple"></a>

$$
y_i=\beta_0+\beta_1 x_i+\varepsilon_i.
\tag{1.1}
$$

Here $\beta_0$ is an intercept, $\beta_1$ is a slope, and $\varepsilon_i$ captures deviations not explained by the linear relationship. In a multifactor financial model, $x_i$ could represent an observed factor exposure and $y_i$ an outcome such as a return or price change. A multiple regression adds more predictors:

$$
y_i=\beta_0+\beta_1x_{i1}+\cdots+\beta_{p-1}x_{i,p-1}+\varepsilon_i.
$$

Collecting observations into vectors gives

<a name="eq-model"></a>

$$
\boxed{y=X\beta+\varepsilon},\qquad
 y\in\mathbb{R}^n,\ X\in\mathbb{R}^{n\times p},\ \beta\in\mathbb{R}^p,\ \varepsilon\in\mathbb{R}^n.
\tag{1.2}
$$

For an intercept-and-slope model,

$$
\underbrace{\begin{pmatrix}y_1\\y_2\\\vdots\\y_n\end{pmatrix}}_{y}
 =\underbrace{\begin{pmatrix}1&x_1\\1&x_2\\\vdots&\vdots\\1&x_n\end{pmatrix}}_X
 \underbrace{\begin{pmatrix}\beta_0\\\beta_1\end{pmatrix}}_\beta
 +\underbrace{\begin{pmatrix}\varepsilon_1\\\varepsilon_2\\\vdots\\\varepsilon_n\end{pmatrix}}_\varepsilon.
$$

The initial column of ones represents the intercept; the $i$th row represents observation $i$.

<a name="section-1-1-2"></a>

### 1.1.2 True errors versus fitted residuals

<a name="def-ch1-errors"></a>

**Definition 1.1.1 — Errors and residuals.**

The *true errors* $\varepsilon_i=y_i-x_i^\top\beta$ cannot generally be observed, because $\beta$ is unknown. After fitting a regression, the *residuals* are observed quantities,

<a name="eq-resids"></a>

$$
e=y-X\hat\beta,\qquad e_i=y_i-\hat y_i.
\tag{1.3}
$$

Errors and residuals are not interchangeable: fitting is designed to make the observed residuals small, and it imposes linear constraints on them.

<a name="section-1-1-3"></a>

### 1.1.3 Conditional mean and covariance assumptions

**Assumptions — Classical conditional error moments.**

<a name="eq-assumptions"></a>

$$
\mathbb{E}[\varepsilon\mid X]=0,\qquad \operatorname{Cov}(\varepsilon\mid X)=\sigma^2I_n.
\tag{1.4}
$$

The notation $\mid X$ means that the predictor information in $X$ is treated as given. The first statement says that, conditional on the predictors, errors have zero mean; this makes the regression function the conditional expected outcome:

$$
\mathbb{E}[y\mid X]=\mathbb{E}[X\beta+\varepsilon\mid X]=X\beta.
$$

The second statement is a matrix version of two distinct properties:

$$
\begin{aligned}
\operatorname{Var}(\varepsilon_i\mid X)&=\sigma^2 &&\text{for every }i,\\
 \operatorname{Cov}(\varepsilon_i,\varepsilon_j\mid X)&=0 &&\text{for }i\ne j.
\end{aligned}
$$

**Definition 1.1.2 — Conditional variance and covariance terminology.**

Equal conditional variances are called *homoskedasticity*; unequal conditional variances are *heteroskedasticity*. Zero pairwise conditional covariances are called *conditional uncorrelatedness*.

Neither property by itself establishes independence.

**White-noise terminology.** A time-series sequence with constant mean zero, constant variance and zero autocovariance at nonzero lags is often called *weak white noise*. The assumptions in [(1.4)](#eq-assumptions) resemble white noise but are *conditional on the entire design matrix*; they are stronger than the usual unconditional definition. Moreover, regression observations need not be time-ordered.

<a name="section-1-2"></a>

## 1.2 Probability and covariance refresher

<a name="section-1-2-1"></a>

### 1.2.1 Expectation, variance and covariance

**Definition 1.2.1 — Expectation, variance and covariance.**

For a discrete random variable $Z$, the expectation is $\mathbb{E}[Z]=\sum_z z\Pr(Z=z)$, and its variance is

$$
\operatorname{Var}(Z)=\mathbb{E}[(Z-\mathbb{E}[Z])^2]=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2.
\tag{1.5}
$$

For two random variables $U,V$,

<a name="eq-covscalar"></a>

$$
\operatorname{Cov}(U,V)=\mathbb{E}[(U-\mathbb{E}[U])(V-\mathbb{E}[V])]
 =\mathbb{E}[UV]-\mathbb{E}[U]\mathbb{E}[V].
\tag{1.6}
$$

Since $\operatorname{Var}(Z)=\operatorname{Cov}(Z,Z)$, variance is a special case of covariance. Covariance is positive when deviations tend to have the same sign, negative when they tend to have opposite signs, and zero when there is no *linear* association.

The fundamental linear-combination identity is

<a name="eq-sumvar"></a>

$$
\boxed{\operatorname{Var}(aU+bV)=a^2\operatorname{Var}(U)+b^2\operatorname{Var}(V)+2ab\operatorname{Cov}(U,V).}
\tag{1.7}
$$

It follows directly from expanding $\operatorname{Cov}(aU+bV,aU+bV)$ using bilinearity.

<a name="section-1-2-2"></a>

### 1.2.2 Why covariance is a matrix

**Definition 1.2.2 — Covariance matrix.**

For $\varepsilon=(\varepsilon_1,\ldots,\varepsilon_n)^\top$, the covariance matrix is

$$
\operatorname{Cov}(\varepsilon)=\mathbb{E}[(\varepsilon-\mathbb{E}\varepsilon)(\varepsilon-\mathbb{E}\varepsilon)^\top].
\tag{1.8}
$$

Its $(i,j)$ element is $\operatorname{Cov}(\varepsilon_i,\varepsilon_j)$. The diagonal contains variances, and the off-diagonal entries contain pairwise covariances. 

For three uncorrelated errors with common variance $\sigma^2$,

$$
\operatorname{Cov}(\varepsilon\mid X)
 =\begin{pmatrix}\sigma^2&0&0\\0&\sigma^2&0\\0&0&\sigma^2\end{pmatrix}
 =\sigma^2 I_3.
$$

<a name="section-1-2-3"></a>

### 1.2.3 Zero covariance is not generally independence

If $U,V$ are independent and have finite second moments, then $\operatorname{Cov}(U,V)=0$. The converse is false.

<a name="ex-ch1-zero-cov"></a>

**Example 1.2.1 — Zero covariance without independence.**

Let $U\sim N(0,1)$ and $V=U^2$. By the covariance identity,

$$
\operatorname{Cov}(U,V)=\mathbb{E}[U^3]-\mathbb{E}[U]\mathbb{E}[U^2].
$$

Since $U$ is standard normal, $\mathbb{E}[U]=0$ and $\mathbb{E}[U^2]=1$. To compute the third moment, write $\phi(u)=(2\pi)^{-1/2}e^{-u^2/2}$ for its density. As $\phi(-u)=\phi(u)$,

$$
\begin{aligned}
\mathbb{E}[U^3]&=\int_{-\infty}^0 u^3\phi(u)\,du+\int_0^\infty u^3\phi(u)\,du\\
 &=-\int_0^\infty v^3\phi(v)\,dv+\int_0^\infty u^3\phi(u)\,du=0,
\end{aligned}
$$

where the first integral uses the substitution $v=-u$. The integrals are absolutely convergent because the normal distribution has finite absolute third moment. Hence $\operatorname{Cov}(U,V)=0-0\cdot1=0$.

Nevertheless, $V$ is determined by $U$. More explicitly, the event $A=\{|U|\le1\}=\{V\le1\}$ has probability strictly between zero and one. If $U$ and $V$ were independent, these two identical events would be independent, implying $\Pr(A)=\Pr(A)^2$, a contradiction. Thus zero covariance does not imply independence.

An important special case: jointly Gaussian random variables with zero covariance are independent.

<a name="section-1-3"></a>

## 1.3 Matrix algebra needed for OLS

<a name="section-1-3-1"></a>

### 1.3.1 Multiplication, transpose and inverse

If $A$ is $m\times n$ and $B$ is $n\times q$, then $AB$ is $m\times q$. Matrix multiplication need not commute. The transpose reverses the order of factors:

$$
(AB)^\top=B^\top A^\top.
$$

**Definition 1.3.1 — Matrix inverse.**

A square matrix $M$ is invertible if there exists $M^{-1}$ such that $M^{-1}M=MM^{-1}=I$. In two dimensions,

$$
\begin{pmatrix}a&b\\c&d\end{pmatrix}^{-1}
 =\frac{1}{ad-bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix},\quad ad-bc\ne0.
\tag{1.9}
$$

A diagonal matrix is inverted by taking reciprocal diagonal entries, provided none is zero.

<a name="section-1-3-2"></a>

### 1.3.2 Rank and the Gram matrix

**Definition 1.3.2 — Rank and full column rank.**

The rank of a matrix is the number of independent columns (equivalently, independent rows). An $n\times p$ design matrix $X$ has *full column rank* if $\operatorname{rank}(X)=p$. Equivalently, the equation $Xv=0$ has only the solution $v=0$.

<a name="lem-ch1-gram"></a>

**Lemma 1.3.3 — Invertibility of the Gram matrix.**

The Gram matrix $X^\top X$ is invertible if and only if $X$ has full column rank; in that case it is positive definite.

*Proof.* 
The possibly rectangular matrix $X$ need not have an ordinary inverse. If $X$ has full column rank, then $X^\top X$ is a square $p\times p$ matrix, and for any nonzero $v\in\mathbb{R}^p$,

$$
v^\top X^\top Xv=(Xv)^\top(Xv)=\|Xv\|^2>0.
$$

Thus $X^\top X$ is positive definite, so all its eigenvalues are positive and $X^\top X$ is invertible. Conversely, if $X$ is rank deficient, some nonzero $v$ satisfies $Xv=0$, so $X^\top X$ is singular.
$\square$

<a name="section-1-3-3"></a>

### 1.3.3 The covariance transformation rule

Let $Z$ be a random vector with mean $\mu$ and covariance $\Sigma$, and let $A$ be fixed. Define $W=AZ$. Then $\mathbb{E}[W]=A\mu$ and

<a name="eq-covtransform"></a>

$$
\begin{aligned}
\operatorname{Cov}(W)
 &=\mathbb{E}[(AZ-A\mu)(AZ-A\mu)^\top]\\
 &=A\mathbb{E}[(Z-\mu)(Z-\mu)^\top]A^\top\\
 &=\boxed{A\Sigma A^\top}.
\end{aligned}
\tag{1.10}
$$

This is the multivariate extension of [(1.7)](#eq-sumvar). If $A$ depends on $X$, the same identity holds *conditionally on $X$*, since $A(X)$ is fixed once $X$ is given.

<a name="section-1-4"></a>

## 1.4 Deriving ordinary least squares

<a name="section-1-4-1"></a>

### 1.4.1 The optimisation problem

OLS minimizes the squared Euclidean norm of the residual vector:

$$
L(b)=\|y-Xb\|^2=(y-Xb)^\top(y-Xb).
\tag{1.11}
$$

<a name="thm-ch1-ols"></a>

**Theorem 1.4.1 — Ordinary least squares.**

If $X$ has full column rank, the unique minimiser of $L$ is

<a name="eq-ols"></a>

$$
\hat\beta=(X^\top X)^{-1}X^\top y.
\tag{1.12}
$$

*Proof.* 
Expand the quadratic:

$$
L(b)=y^\top y-2b^\top X^\top y+b^\top X^\top Xb.
$$

Differentiate with respect to the coefficient vector $b$:

$$
\nabla_b L=-2X^\top y+2X^\top Xb.
$$

The first-order condition is $X^\top X\hat\beta=X^\top y$ (the *normal equations*). By Lemma [1.3.3](#lem-ch1-gram), solving the normal equations gives [(1.12)](#eq-ols).
Since the Hessian is $2X^\top X\succ0$, this critical point is the unique global minimiser.
$\square$

<a name="section-1-4-2"></a>

### 1.4.2 Residual orthogonality and the intercept

The normal equations imply

<a name="eq-orthogonality"></a>

$$
X^\top e=X^\top(y-X\hat\beta)=0.
\tag{1.13}
$$

Thus the residual vector is orthogonal to *each column* of $X$. If the regression includes an intercept, one column of $X$ consists of ones, so

$$
\sum_{i=1}^n e_i=0.
$$

In a simple regression with intercept, the other normal equation is $\sum_i x_ie_i=0$. These constraints are exact properties of fitted OLS residuals, not additional probabilistic assumptions on the unobservable errors.

<a name="section-1-5"></a>

## 1.5 Sampling distribution and covariance of OLS

<a name="section-1-5-1"></a>

### 1.5.1 Unbiasedness

**Proposition 1.5.1 — Conditional unbiasedness of OLS.**

If $X$ has full column rank and $\mathbb{E}[\varepsilon\mid X]=0$, then $\hat\beta$ is conditionally unbiased for $\beta$.

*Proof.* 
Substitute $y=X\beta+\varepsilon$ into [(1.12)](#eq-ols):

<a name="eq-betanoise"></a>

$$
\begin{aligned}
\hat\beta&=(X^\top X)^{-1}X^\top(X\beta+\varepsilon)\\
 &=\beta+(X^\top X)^{-1}X^\top\varepsilon.
\end{aligned}
\tag{1.14}
$$

Therefore,

$$
\hat\beta-\beta=(X^\top X)^{-1}X^\top\varepsilon.
$$

Taking expectations conditional on $X$ and using $\mathbb{E}[\varepsilon\mid X]=0$ gives

<a name="eq-ch1-unbiased"></a>

$$
\boxed{\mathbb{E}[\hat\beta\mid X]=\beta.}
\tag{1.15}
$$

$\square$

This is conditional unbiasedness: the distribution of possible estimates is centred at the fixed true parameter.

<a name="section-1-5-2"></a>

### 1.5.2 The covariance derivation

Set $A=(X^\top X)^{-1}X^\top$. The coefficient estimation error is $A\varepsilon$. Using [(1.10)](#eq-covtransform) and the homoskedastic error covariance,

$$
\begin{aligned}
\operatorname{Cov}(\hat\beta\mid X)
 &=A\operatorname{Cov}(\varepsilon\mid X)A^\top\\
 &=(X^\top X)^{-1}X^\top(\sigma^2 I_n)X(X^\top X)^{-1}\\
 &=\sigma^2(X^\top X)^{-1}(X^\top X)(X^\top X)^{-1}\\
 &=\sigma^2(X^\top X)^{-1}.
\end{aligned}
$$

**Classical OLS covariance formula.** If $X$ has full column rank and $\operatorname{Cov}(\varepsilon\mid X)=\sigma^2 I_n$, then

<a name="eq-ch1-olscov"></a>

$$
\operatorname{Cov}(\hat\beta\mid X)=\sigma^2(X^\top X)^{-1}.
\tag{1.16}
$$

The diagonal entries are coefficient sampling variances; the off-diagonal entries are covariances between coefficient estimates. **Normality is not needed** for this mean/covariance result.

<a name="section-1-5-3"></a>

### 1.5.3 What normality adds

If, in addition, the error vector is *jointly Gaussian* conditional on $X$,

$$
\varepsilon\mid X\sim N_n(0,\sigma^2 I_n),
$$

then an affine transformation of a multivariate normal vector is multivariate normal. Equation [(1.14)](#eq-betanoise) implies

<a name="eq-olsnormal"></a>

$$
\boxed{\hat\beta\mid X\sim N_p\!\left(\beta,\sigma^2(X^\top X)^{-1}\right).}
\tag{1.17}
$$

The first argument is the mean *vector*; the second is the covariance *matrix*. Here the joint normality assumption identifies the *whole distribution*, beyond the mean and covariance.

<a name="section-1-5-4"></a>

### 1.5.4 Covariance of two OLS estimates

<a name="ex-ch1-two-estimates"></a>

**Example 1.5.1 — Covariance of two OLS estimates.**

Take three observations with predictor values $-1,0,1$ and conditionally uncorrelated errors of common variance $\sigma^2=4$. Find the sampling covariance of the two OLS estimates.

**Solution.** The design and inverse Gram matrix are

$$
X=\begin{pmatrix}1&-1\\1&0\\1&1\end{pmatrix},\quad
 (X^\top X)^{-1}=\begin{pmatrix}1/3&0\\0&1/2\end{pmatrix}.
$$

The error-to-estimation-error transformation is

$$
(X^\top X)^{-1}X^\top
 =\begin{pmatrix}1/3&1/3&1/3\\-1/2&0&1/2\end{pmatrix}.
$$

Consequently,

$$
\begin{aligned}
\hat\beta_0-\beta_0&=\frac{\varepsilon_1+\varepsilon_2+\varepsilon_3}{3},\\
 \hat\beta_1-\beta_1&=\frac{-\varepsilon_1+\varepsilon_3}{2}.
\end{aligned}
$$

If the errors are conditionally uncorrelated with common variance $\sigma^2=4$,

$$
\begin{aligned}
\operatorname{Var}(\hat\beta_0\mid X)&=\frac{4+4+4}{9}=\frac43,\\
 \operatorname{Var}(\hat\beta_1\mid X)&=\frac{4+4}{4}=2.
\end{aligned}
$$

The covariance of the estimators is

$$
\begin{aligned}
\operatorname{Cov}(\hat\beta_0,\hat\beta_1\mid X)
 &=\frac16\operatorname{Cov}(\varepsilon_1+\varepsilon_2+\varepsilon_3,\,-\varepsilon_1+\varepsilon_3\mid X)\\
 &=\frac16\left[-\operatorname{Var}(\varepsilon_1\mid X)+\operatorname{Var}(\varepsilon_3\mid X)\right]\\
 &=\frac{-4+4}{6}=0.
\end{aligned}
$$

Thus

$$
\operatorname{Cov}(\hat\beta\mid X)=\begin{pmatrix}4/3&0\\0&2\end{pmatrix}
 =4(X^\top X)^{-1}.
$$

The terms involving $\varepsilon_1$ and $\varepsilon_3$ cancel because they carry opposite coefficients of equal magnitude and have equal variances. If those variances were unequal, the covariance could be nonzero. The equal-variance assumption is doing real work.

<a name="section-1-6"></a>

## 1.6 Estimating noise variance: residuals and degrees of freedom

<a name="section-1-6-1"></a>

### 1.6.1 Why we do not divide SSE by $n$

The true $\sigma^2$ in [(1.17)](#eq-olsnormal) is unknown. We approximate unobserved errors using OLS residuals $e=y-X\hat\beta$. But fitting $p$ coefficients imposes $p$ independent constraints $X^\top e=0$, leaving $n-p$ *residual degrees of freedom*.

For $n>p$, the unbiased error-variance estimate is

<a name="eq-s2"></a>

$$
\boxed{s^2=\frac{e^\top e}{n-p}=\frac{\operatorname{SSE}}{n-p}.}
\tag{1.18}
$$

The notation $\operatorname{SSE}=\sum_i e_i^2$ denotes the residual sum of squares. The familiar sample variance of $n$ scalar observations has denominator $n-1$ because estimating a mean uses one degree of freedom; a regression generalizes the same idea.

<a name="section-1-6-2"></a>

### 1.6.2 The hat matrix and residual projection

The fitted response is

$$
\hat y=X\hat\beta=X(X^\top X)^{-1}X^\top y=Hy,
$$

where the following matrices will be used throughout the residual analysis.

<a name="def-ch1-projections"></a>

**Definition 1.6.1 — Hat and residual projection matrices.**

For a full-column-rank design, define the *hat matrix*

<a name="eq-ch1-hat"></a>

$$
H=X(X^\top X)^{-1}X^\top
\tag{1.19}
$$

and the residual projection matrix $M=I_n-H$.

The matrix $H$ is symmetric ($H^\top=H$), idempotent ($H^2=H$) and projects onto the column space of $X$. The matrix $M$ projects onto the orthogonal complement of that column space. Both $H$ and $M$ are symmetric and idempotent, with ranks $p$ and $n-p$, respectively.

The residual is

$$
e=My=M(X\beta+\varepsilon)=M\varepsilon,
$$

since $MX=0$.

<a name="section-1-6-3"></a>

### 1.6.3 Unbiasedness of the residual variance estimator

<a name="prop-ch1-resvar"></a>

**Proposition 1.6.2 — Unbiased residual variance.**

Under the conditional moment assumptions [(1.4)](#eq-assumptions), full column rank and $n>p$, the residual variance estimate [(1.18)](#eq-s2) is conditionally unbiased for $\sigma^2$.

*Proof.* 
Using symmetry and idempotence,

$$
e^\top e=\varepsilon^\top M^\top M\varepsilon=\varepsilon^\top M\varepsilon.
$$

Expand the quadratic form under $\mathbb{E}[\varepsilon\mid X]=0$ and $\operatorname{Cov}(\varepsilon\mid X)=\sigma^2I_n$:

$$
\begin{aligned}
\mathbb{E}[e^\top e\mid X]
 &=\sum_{i,j}M_{ij}\mathbb{E}[\varepsilon_i\varepsilon_j\mid X]\\
 &=\sigma^2\sum_i M_{ii}
 =\sigma^2\operatorname{tr}(M).
\end{aligned}
$$

Here $\operatorname{tr}(M)$ is the sum of diagonal entries. By the cyclic property of trace,

$$
\operatorname{tr}(H)=\operatorname{tr}\big(X(X^\top X)^{-1}X^\top\big)
 =\operatorname{tr}\big((X^\top X)^{-1}X^\top X\big)=\operatorname{tr}(I_p)=p.
$$

Therefore, $\operatorname{tr}(M)=\operatorname{tr}(I_n)-\operatorname{tr}(H)=n-p$, and

$$
\mathbb{E}[e^\top e\mid X]=(n-p)\sigma^2.
$$

Divide by $n-p$:

$$
\boxed{\mathbb{E}[s^2\mid X]=\sigma^2.}
\tag{1.20}
$$

$\square$

This proof uses only the first two conditional moments, full column rank and $n>p$; it does not require normality.

<a name="section-1-6-4"></a>

### 1.6.4 Intercept and slope from four observations

<a name="ex-ch1-four-observations"></a>

**Example 1.6.1 — Intercept and slope from four observations.**

For the following four observations, estimate the intercept, slope, noise variance and coefficient covariance.

$$
\begin{array}{c|rrrr}
 x_i&-3&-1&1&3\\\hline
 y_i&0&0&2&6
 \end{array}.
$$

**Solution.** The design matrix and Gram matrix are

$$
X=\begin{pmatrix}1&-3\\1&-1\\1&1\\1&3\end{pmatrix},\qquad
 X^\top X=\begin{pmatrix}4&0\\0&20\end{pmatrix},\quad
 (X^\top X)^{-1}=\begin{pmatrix}1/4&0\\0&1/20\end{pmatrix}.
$$

Since $X^\top y=(8,20)^\top$,

$$
\hat\beta=(X^\top X)^{-1}X^\top y=\begin{pmatrix}2\\1\end{pmatrix}.
$$

The fitted values are $(-1,1,3,5)^\top$, and the residuals are

$$
e=(1,-1,-1,1)^\top.
$$

They satisfy both $\sum_i e_i=0$ and $\sum_i x_ie_i=0$. Moreover,

$$
\operatorname{SSE}=e^\top e=4,\qquad
 s^2=\frac{4}{4-2}=2.
$$

The estimated coefficient covariance matrix is

$$
\widehat{\operatorname{Cov}}(\hat\beta\mid X)=s^2(X^\top X)^{-1}
 =\begin{pmatrix}1/2&0\\0&1/10\end{pmatrix}.
$$

Hence the *estimated sampling variance* of the slope is $1/10$, and its *standard error* is

$$
\operatorname{SE}(\hat\beta_1)=\sqrt{1/10}\approx0.3162.
$$

This is not the same as the underlying *error variance* estimate $s^2=2$.

**Keep three quantities separate:** $s^2$ estimates the variance of the unobserved errors; $s^2[(X^\top X)^{-1}]_{jj}$ estimates the variance of coefficient $j$'s estimator; its square root is the estimated *standard error* of that coefficient. These objects have different meanings.

**Chapter synthesis — From least squares to inference.** Full column rank gives unique OLS; conditional error moments give its mean and covariance, and projections explain residual degrees of freedom. Joint Gaussianity gives the full sampling distribution, which Chapter 2 uses for confidence intervals and hypothesis tests.

---

[Unit I contents](README.md) · [Next: Chapter 2](chapter-02.md)
