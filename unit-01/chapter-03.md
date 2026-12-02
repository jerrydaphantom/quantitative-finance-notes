<a name="chap-regression-diagnostics"></a>

# Chapter 3 — Multicollinearity, Robust Inference and Diagnostics

[Textbook home](../README.md) · [Unit I contents](README.md)

## Contents

- [3.1 Multicollinearity, Gram matrices and variance inflation](#section-3-1)
- [3.2 Heteroskedasticity and robust covariance estimation](#section-3-2)
- [3.3 Regression diagnostics and model assessment](#section-3-3)

**Motivation.** Chapter 1 derived ordinary least squares and its sampling covariance; Chapter 2 used the classical Gaussian model to construct exact confidence intervals and hypothesis tests. We now ask what happens when predictors are strongly related, errors have unequal variances or observations are influential. These issues are central to assessing estimated factor exposures and regression-based signals in quantitative research.

**Scope.** We examine multicollinearity and partial regression, heteroskedasticity-consistent covariance estimators, and regression diagnostics. The emphasis is on distinguishing coefficient estimation from the reliability of inference, and on interpreting diagnostics rather than treating them as automatic evidence of a particular model failure. Serial dependence and HAC covariance estimation are introduced here; time-series modelling is developed in Unit IV.

| **Section** | **Topic and principal goals** |
| --- | --- |
| 3.1 | Multicollinearity: Gram matrices, conditioning, partial regression and variance inflation. |
| 3.2 | Robust covariance estimation: the sandwich formula, leverage and HC0--HC3 corrections. |
| 3.3 | Regression diagnostics: residual patterns, heteroskedasticity and serial correlation, leverage and Cook's distance. |

**Notation and conventions.** As in Chapters 1–2, $X\in\mathbb{R}^{n\times p}$ has full column rank, $n>p$, and $y=X\beta+\varepsilon$. We condition on $X$ and retain $\mathbb{E}[\varepsilon\mid X]=0$ when discussing unbiasedness. Write $\Omega=\operatorname{Cov}(\varepsilon\mid X)$, $G=X^\top X$, $H=XG^{-1}X^\top$, $M=I_n-H$, $e=y-X\hat\beta$, and $s^2=e^\top e/(n-p)$. The symbol $x_j$ in partial regression denotes a predictor column; $x_i$ in observation-wise formulas denotes the transpose of row $i$ of $X$. The diagonal entry $h_{ii}$ of $H$ is leverage. We use $Z$ for the remaining predictor columns, $P_Z$ for their orthogonal projector, and $M_Z=I_n-P_Z$. The classical covariance restriction is $\Omega=\sigma^2 I_n$; neither this restriction nor Gaussianity is assumed throughout the chapter. The exact finite-sample tests of Chapter 2 require their stated assumptions.

<a name="sec-vif"></a>

<a name="section-3-1"></a>

## 3.1 Multicollinearity, Gram matrices and variance inflation

<a name="section-3-1-1"></a>

### 3.1.1 Predictor columns, eigenvalues and conditioning

The design $X=[\mathbf 1,x_1,\ldots,x_{p-1}]$ stores one observation per row and one predictor (or intercept) per column. Its Gram matrix has entries $(X^\top X)_{jk}=x_j^\top x_k$. For centred slope columns, these are cross-products related to sample covariances.

<a name="def-ch3-multicollinearity"></a>

**Definition 3.1.1 — Multicollinearity.**

Multicollinearity refers to linear dependence or near-linear dependence among predictor columns. Exact dependence prevents full column rank; near dependence can lead to poorly identified coefficient directions even when the OLS estimator exists uniquely.

<a name="ex-ch3-gram"></a>

**Example 3.1.1 — A correlated two-predictor Gram matrix.**

Consider the two-predictor Gram block

$$
G=\begin{pmatrix}10&9\\9&10\end{pmatrix},\qquad
 G^{-1}=\frac1{19}\begin{pmatrix}10&-9\\-9&10\end{pmatrix}.
$$

The centred predictors have sample correlation $9/10=0.9$. Their slope-estimator variances, under spherical errors, are $10\sigma^2/19$, versus $\sigma^2/10$ if orthogonal with the same squared column lengths. The inflation factor is $(10/19)/(1/10)=100/19\approx5.26$.

The eigenvalues of $G$ are $19$ and $1$, along $(1,1)$ and $(1,-1)$ respectively. The sum direction is well identified, whereas the difference direction is poorly identified.

For any full-column-rank $X$, the singular values $\sigma_i(X)>0$ satisfy $\lambda_i(X^\top X)=\sigma_i(X)^2$. Thus

**Conditioning of the Gram matrix.**

<a name="eq-ch3-condition"></a>

$$
\kappa_2(X)=\frac{\sigma_{\max}(X)}{\sigma_{\min}(X)},\qquad
 \kappa_2(X^\top X)=\kappa_2(X)^2.
\tag{3.1}
$$

A high condition number indicates potential relative sensitivity of a linear-system solution to perturbations. This is why QR or SVD methods are typically preferable to explicitly forming and inverting $X^\top X$ in numerical least squares; see [Appendix B](../appendices/appendix-b.md#app-qrsvd).

<a name="section-3-1-2"></a>

### 3.1.2 Frisch–Waugh–Lovell theorem and the VIF derivation

Separate the predictor of interest from the other predictors: $X=[x_j,Z]$, with an intercept in $Z$. The orthogonal projector onto $\operatorname{Col}(Z)$ and its residual maker are

$$
P_Z=Z(Z^\top Z)^{-1}Z^\top,\qquad M_Z=I-P_Z,
$$

assuming $Z$ has full column rank. The fitted vector $P_Zv$ minimises $\|v-Za\|^2$ over $a$, and $Z^\top(v-P_Zv)=0$; thus $P_Z$ is orthogonal projection. Both $P_Z$ and $M_Z$ are symmetric and idempotent.

<a name="thm-ch3-fwl"></a>

**Theorem 3.1.2 — Frisch–Waugh–Lovell.**

For the regression $y=x_j\beta_j+Z\gamma+\varepsilon$ with $[x_j,Z]$ of full column rank, the OLS coefficient on $x_j$ equals the no-intercept regression coefficient obtained by regressing $M_Zy$ on $M_Zx_j$:

<a name="eq-fwl"></a>

$$
\hat\beta_j=\frac{x_j^\top M_Zy}{x_j^\top M_Zx_j}.
\tag{3.2}
$$

*Proof.* 
Minimise over $\gamma$ first, holding a candidate $b$ fixed. The profiled residual is $M_Z(y-bx_j)$. Full column rank implies $M_Zx_j\ne0$. The one-variable no-intercept OLS identity

$$
\arg\min_b\|v-bu\|^2=\frac{u^\top v}{u^\top u}
$$

with $u=M_Zx_j$ and $v=M_Zy$, together with $M_Z^\top M_Z=M_Z$, yields the stated formula.
$\square$

Under spherical errors, since $\hat\beta_j-\beta_j=(x_j^\top M_Z\varepsilon)/(x_j^\top M_Zx_j)$ and $M_Z^2=M_Z=M_Z^\top$,

$$
\boxed{\operatorname{Var}(\hat\beta_j\mid X)=\frac{\sigma^2}{x_j^\top M_Zx_j}}.
$$

The auxiliary regression of $x_j$ on $Z$ has residual vector $u_j=M_Zx_j$, so $\operatorname{SSE}_j=u_j^\top u_j=x_j^\top M_Zx_j$. Because $Z$ includes an intercept, its centred total sum of squares is $\operatorname{TSS}_j=\sum_i(x_{ij}-\bar x_j)^2$. The in-sample coefficient of determination is

$$
R_j^2=1-\frac{\operatorname{SSE}_j}{\operatorname{TSS}_j},\qquad
 x_j^\top M_Zx_j=\operatorname{TSS}_j(1-R_j^2).
$$

Combining the last two identities,

**Variance inflation factor.** Under spherical errors and with an intercept in the auxiliary regression,

<a name="eq-ch3-vif"></a>

$$
\operatorname{Var}(\hat\beta_j\mid X)=\frac{\sigma^2}{\operatorname{TSS}_j}\,\frac1{1-R_j^2},\qquad
 \operatorname{VIF}_j=\frac1{1-R_j^2}.
\tag{3.3}
$$

The VIF is a ratio of *variances*; the standard-error inflation is its square root. A high VIF need not imply biased coefficients or poor in-design predictions, but it signals imprecise identification of individual effects.

<a name="section-3-1-3"></a>

### 3.1.3 Variance inflation and the interpretation of $R^2$

<a name="ex-ch3-vif"></a>

**Example 3.1.2 — Variance and standard-error inflation.**

If $R_j^2=0.84$, $\operatorname{TSS}_j=100$ and $s^2=4$, then $\operatorname{VIF}_j=1/(0.16)=6.25$, estimated coefficient variance $4/[100(0.16)]=0.25$, and standard error $0.50$, *not* $0.25$.

For OLS with an intercept, $y-\bar y\mathbf1=(\hat y-\bar y\mathbf1)+e$, with the two terms orthogonal; hence $\operatorname{TSS}=\operatorname{ESS}+\operatorname{SSE}$ and

$$
\boxed{R^2=\frac{\operatorname{ESS}}{\operatorname{TSS}}=1-\frac{\operatorname{SSE}}{\operatorname{TSS}}}.
$$

**Two different coefficients of determination.** The $R_j^2$ entering VIF comes from regressing predictor $x_j$ on the *other predictors*; it is not the original response regression's $R^2$.

<a name="section-3-1-4"></a>

### 3.1.4 Numerical projection and partial regression

<a name="ex-ch3-projection"></a>

**Example 3.1.3 — Partial regression with four observations.**

Consider four observations with the intercept and another predictor collected into $Z$:

$$
z=\begin{pmatrix}-1\\-1\\1\\1\end{pmatrix},\qquad
 Z=\begin{pmatrix}1&-1\\1&-1\\1&1\\1&1\end{pmatrix},\qquad
 x_j=\begin{pmatrix}-2\\0\\0\\2\end{pmatrix},\qquad
 y=\begin{pmatrix}-1\\3\\1\\5\end{pmatrix}.
$$

Find the residualised predictor, its VIF and the partial regression coefficient.

**Solution.** Here $Z^\top Z=\operatorname{diag}(4,4)$ and $Z^\top x_j=(0,4)^\top$, so the auxiliary regression of $x_j$ on $Z$ has coefficient vector $(0,1)^\top$. Consequently,

$$
P_Zx_j=Z\begin{pmatrix}0\\1\end{pmatrix}=z,\qquad
 M_Zx_j=x_j-P_Zx_j=\begin{pmatrix}-1\\1\\-1\\1\end{pmatrix}.
$$

The residualised predictor has length squared $\operatorname{SSE}_j=(M_Zx_j)^\top(M_Zx_j)=4$. Since $\bar x_j=0$ and $\operatorname{TSS}_j=x_j^\top x_j=8$, its auxiliary coefficient of determination is

$$
R_j^2=1-\frac48=\frac12,\qquad \operatorname{VIF}_j=2.
$$

Likewise the fitted projection of $y$ on $Z$ is $P_Zy=(1,1,3,3)^\top$, giving $M_Zy=(-2,2,-2,2)^\top$. FWL now reduces the multiple-regression coefficient to a scalar OLS calculation:

$$
\hat\beta_j=\frac{(M_Zx_j)^\top(M_Zy)}{(M_Zx_j)^\top(M_Zx_j)}
 =\frac{8}{4}=\boxed{2}.
$$

This example distinguishes three different objects: $P_Zx_j$ is explained by the other predictors, $M_Zx_j$ is the remaining variation, and $\hat\beta_j$ uses only the residualised variation to identify the effect of $x_j$.

<a name="section-3-1-5"></a>

### 3.1.5 Why ``scalar OLS'' and $R^2$ have these forms

If $u,v\in\mathbb{R}^n$ and a scalar $b$ is fitted without an intercept, expansion gives

$$
\|v-bu\|^2=v^\top v-2b\,u^\top v+b^2u^\top u,
 \qquad \frac{d}{db}\|v-bu\|^2=-2u^\top v+2b\,u^\top u.
$$

Setting the derivative to zero gives $\hat b=u^\top v/(u^\top u)$ when $u\ne0$. For a regression with an intercept, $y-\bar y\mathbf1=(\hat y-\bar y\mathbf1)+e$, and the two terms are orthogonal. Pythagoras therefore yields $\operatorname{TSS}=\operatorname{ESS}+\operatorname{SSE}$ and

$$
R^2=\frac{\operatorname{ESS}}{\operatorname{TSS}}
 =1-\frac{\operatorname{SSE}}{\operatorname{TSS}}.
$$

This centred-$R^2$ interpretation requires an intercept for the standard in-sample decomposition; the auxiliary regression used in VIF includes that intercept.

<a name="sec-hc"></a>

<a name="section-3-2"></a>

## 3.2 Heteroskedasticity and robust covariance estimation

<a name="section-3-2-1"></a>

### 3.2.1 What survives when the errors have unequal variances?

Retain $\mathbb{E}[\varepsilon\mid X]=0$, but let $\Omega=\operatorname{Cov}(\varepsilon\mid X)$, potentially diagonal with unequal diagonal entries $\sigma_i^2$. The OLS estimator stays conditionally unbiased, but its covariance becomes

**General OLS sampling covariance (sandwich formula).**

<a name="eq-sandwich"></a>

$$
\operatorname{Cov}(\hat\beta\mid X)=(X^\top X)^{-1}X^\top\Omega X(X^\top X)^{-1}.
\tag{3.4}
$$

Under spherical errors $\Omega=\sigma^2I_n$, this reduces to the usual $\sigma^2(X^\top X)^{-1}$. The more general formula motivates an estimated sandwich covariance whose middle factor uses residual-based variance proxies. Standard HC estimators address unequal variances under suitable conditions, but not arbitrary serial dependence.

<a name="section-3-2-2"></a>

### 3.2.2 Hat matrix, leverage and small-sample corrections

Let $H=X(X^\top X)^{-1}X^\top$ and $M=I_n-H$. The residuals satisfy $e=M\varepsilon$. Under spherical errors,

$$
\operatorname{Cov}(e\mid X)=\sigma^2M,\qquad
 \mathbb{E}[e_i^2\mid X]=\sigma^2(1-h_{ii}),\quad h_{ii}=H_{ii}.
$$

<a name="def-ch3-leverage"></a>

**Definition 3.2.1 — Leverage.**

The leverage of observation $i$ is the diagonal element $h_{ii}=H_{ii}$ of the hat matrix. As $H$ is a rank-$p$ orthogonal projector, $0\le h_{ii}\le1$ and $\sum_i h_{ii}=\operatorname{tr} H=p$, with average leverage $p/n$.

With $x_i$ denoting the row-$i$ predictor vector written as a column, all four HC variants have the form

<a name="eq-ch3-hc"></a>

$$
\widehat V_{\mathrm{HC}}=(X^\top X)^{-1}
 \Big(\sum_i w_i x_i x_i^\top\Big)(X^\top X)^{-1}.
\tag{3.5}
$$

<a name="tab-ch3-hcweights"></a>

**Table 3.1.** Heteroskedasticity-consistent covariance weights.

| Estimator | Weight $w_i$ | Rationale |
| --- | --- | --- |
| HC0 | $e_i^2$ | Basic heteroskedasticity-consistent covariance |
| HC1 | $\frac n{n-p}e_i^2$ | Global degrees-of-freedom adjustment |
| HC2 | $\frac{e_i^2}{1-h_{ii}}$ | Observation-wise leverage correction |
| HC3 | $\frac{e_i^2}{(1-h_{ii})^2}$ | Stronger leverage/leave-one-out correction |

In ordinary full-rank OLS, the leave-one-out residual satisfies $e_{i,(-i)}=e_i/(1-h_{ii})$ when $h_{ii}<1$. HC3 uses its square. 

**Robust standard errors and reference distributions.** HC0–HC3 standard errors need not all exceed conventional standard errors. In particular, HC1 and HC2 need not be ordered in the same way for every design. Robust $t$-statistics typically invoke asymptotic reference distributions; they do not retain the exact finite-sample Student $t$ result from the Gaussian spherical-error model.

<a name="section-3-2-3"></a>

### 3.2.3 Leverage corrections and diagnostic comparisons

<a name="ex-ch3-hc3-weights"></a>

**Example 3.2.1 — HC3 weights at different leverages.**

If $e_1^2=e_2^2=1$, but $h_{11}=0.1$ and $h_{22}=0.8$, then

$$
w_1^{\mathrm{HC3}}=\frac1{0.9^2}\approx1.235,
 \qquad w_2^{\mathrm{HC3}}=\frac1{0.2^2}=25.
$$

<a name="ex-ch3-influence"></a>

**Example 3.2.2 — Residual size, leverage and influence.**

For $p=3$, $s^2=1$, an observation $A$ with $(e_A,h_{AA})=(0.5,0.75)$ and $B$ with $(e_B,h_{BB})=(1.5,0.25)$ have standardised residuals $1$ and $\sqrt3$, respectively, identical HC3 weights $4$, but Cook distances $D_A=1$ and $D_B=1/3$. These quantities measure different aspects of diagnostic sensitivity. Standardised residuals and Cook's distance are defined in Section [3.3](#sec-diagnostics).

<a name="section-3-2-4"></a>

### 3.2.4 Conventional versus HC0–HC3 slope uncertainty

<a name="ex-ch3-hc-comparison"></a>

**Example 3.2.3 — Comparing classical and HC slope standard errors.**

Consider an intercept-and-slope regression with $n=8$, $p=2$, centred predictor values

$$
x=(-3,-2,-1,0,0,1,2,3)^\top,
 \qquad e=(1,0,0,-1,-1,0,0,1)^\top,
 \qquad \hat\beta_1=0.4.
$$

Calculate the conventional and HC0–HC3 slope standard errors and corresponding test statistics for $H_0:\beta_1=0$.

**Solution.** The residuals satisfy the normal equations $\mathbf1^\top e=x^\top e=0$. Direct calculation yields $\sum_i x_i^2=28$, $\operatorname{SSE}=4$ and $s^2=4/(8-2)=2/3$. The conventional slope variance and standard error are

$$
\widehat{\operatorname{Var}}_{\rm classical}(\hat\beta_1)=\frac{s^2}{28}=\frac1{42},
 \qquad \operatorname{SE}_{\rm classical}=\sqrt{\frac1{42}}\approx0.1543.
$$

For HC0, a centred predictor and an intercept imply

$$
\widehat{\operatorname{Var}}_{\rm HC0}(\hat\beta_1)
 =\frac{\sum_i x_i^2e_i^2}{(\sum_i x_i^2)^2}
 =\frac{9+9}{28^2}=\frac9{392}.
$$

The two observations at $x=\pm3$ have leverage $h_{ii}=1/8+9/28=25/56$, so $1-h_{ii}=31/56$. They alone contribute to the slope's HC2 and HC3 numerators (the residuals at $x=0$ do not enter the slope term). Consequently,

$$
\widehat{\operatorname{Var}}_{\rm HC1}=\frac86\cdot\frac9{392}=\frac3{98},\quad
 \widehat{\operatorname{Var}}_{\rm HC2}=\frac{18}{28^2(31/56)}=\frac9{217},\quad
 \widehat{\operatorname{Var}}_{\rm HC3}=\frac{18}{28^2(31/56)^2}=\frac{72}{961}.
$$

<a name="tab-ch3-hccomparison"></a>

**Table 3.2.** Slope standard errors and corresponding test statistics.

| Method | Estimated slope SE | $\hat\beta_1/\operatorname{SE}$ for $H_0:\beta_1=0$ |
| --- | --- | --- |
| Conventional | $0.1543$ | $2.593$ |
| HC0 | $0.1515$ | $2.640$ |
| HC1 | $0.1750$ | $2.286$ |
| HC2 | $0.2037$ | $1.964$ |
| HC3 | $0.2737$ | $1.461$ |

The slope estimate is unchanged across these rows: only its estimated uncertainty changes. With $n=8$, asymptotic HC reference distributions should not be treated as automatically reliable small-sample 5% tests. The example illustrates the mechanics and sensitivity to leverage rather than a guarantee of nominal test size.

<a name="sec-diagnostics"></a>

<a name="section-3-3"></a>

## 3.3 Regression diagnostics and model assessment

<a name="section-3-3-1"></a>

### 3.3.1 Residual patterns and model assumptions

The fitted residual $e_i=y_i-\hat y_i$ is not the unobserved true error. Plots of residuals against fitted values can suggest mean misspecification (curvature) or heteroskedasticity (funnel-shaped spread). Plots against time can suggest serial dependence. Visual patterns motivate further study; they do not, by themselves, establish a statistical hypothesis. Diagnostics of coefficient precision also include multicollinearity, leverage and influence.

<a name="fig-ch3-diagnostic-patterns"></a>

![Figure 3.1: Curvature, funnel-shaped spread, serial dependence and leverage](figures/figure_3.1_regression_diagnostic_patterns.png)

**Figure 3.1.** Illustrative regression-diagnostic patterns. Panel (a) suggests mean misspecification through curvature in residuals versus fitted values. Panel (b) shows a funnel shape consistent with nonconstant variance. Panel (c) shows residuals over time with long runs of the same sign, suggesting positive serial dependence. Panel (d) contrasts leverage and influence: a point becomes especially influential when high leverage is combined with a large residual. These are schematic patterns, not empirical data.

Figure [3.1](#fig-ch3-diagnostic-patterns) provides a compact visual checklist: curvature points toward missing nonlinear structure, widening spread suggests heteroskedasticity, persistence over time suggests serial dependence, and a high-leverage point with a large standardised residual can strongly affect the fitted coefficients. None of these patterns proves a model failure on its own, but each motivates a more focused diagnostic calculation.

<a name="section-3-3-2"></a>

### 3.3.2 Breusch–Pagan, serial correlation and Durbin–Watson

A version of the Breusch–Pagan heteroskedasticity diagnostic regresses squared residuals on selected variance-predictor variables. With $k$ tested slopes, an appropriate asymptotic LM statistic is $nR_{\mathrm{aux}}^2\Rightarrow\chi_k^2$ under its null and regularity assumptions. Interpretation requires attention to conditional-mean misspecification and the exact variant used.

<a name="def-ch3-dw"></a>

**Definition 3.3.1 — Durbin–Watson statistic.**

For time-ordered observations with nonzero residual sum of squares, the Durbin–Watson descriptive statistic is

<a name="eq-ch3-dw"></a>

$$
DW=\frac{\sum_{t=2}^n(e_t-e_{t-1})^2}{\sum_{t=1}^n e_t^2}
 \approx2(1-\hat\rho_1),
\tag{3.6}
$$

with the right-hand approximation ignoring endpoint effects.

Values substantially below two suggest positive lag-one serial correlation; values above two suggest negative correlation. HAC (e.g., Newey–West) covariance estimators address certain forms of both heteroskedasticity and weak serial dependence under additional regularity conditions. Ordinary HC0–HC3 estimators do not automatically address serial correlation.

<a name="section-3-3-3"></a>

### 3.3.3 Leverage, standardised residuals and Cook's distance

For OLS with a classical reference variance $s^2=\operatorname{SSE}/(n-p)>0$ and $h_{ii}<1$, recall $h_{ii}=x_i^\top(X^\top X)^{-1}x_i$.

<a name="def-ch3-stdresid"></a>

**Definition 3.3.2 — Internally standardised residual.**

The internally standardised residual

$$
r_i=\frac{e_i}{s\sqrt{1-h_{ii}}}
$$

measures response discrepancy adjusted for model-based residual spread.

<a name="def-ch3-cook"></a>

**Definition 3.3.3 — Cook's distance.**

Cook's distance is

<a name="eq-ch3-cook"></a>

$$
D_i=\frac{e_i^2}{ps^2}\frac{h_{ii}}{(1-h_{ii})^2}.
\tag{3.7}
$$

It quantifies change in fit upon deletion, whereas leverage $h_{ii}$ measures unusual predictor geometry.

An informative rearrangement is

$$
\boxed{D_i=\frac{r_i^2}{p}\frac{h_{ii}}{1-h_{ii}}}.
$$

The leverage panel in Figure [3.1](#fig-ch3-diagnostic-patterns) is drawn in these terms: horizontal position records $h_{ii}$, vertical position records a standardised residual, and the highlighted point is influential precisely because both coordinates are large. High leverage alone need not imply a large Cook's distance if the residual is small.

**Influence is not evidence of a data error.** Large influence does not automatically imply data error, and diagnostics must be interpreted in the substantive context of the observation.

<a name="section-3-3-4"></a>

### 3.3.4 A leave-one-out explanation of Cook's distance

Write $G=X^\top X$ and denote the predictor vector for observation $i$ by $x_i\in\mathbb{R}^p$. If $h_{ii}<1$, deleting observation $i$ yields the familiar case-deletion identity

$$
\hat\beta_{(-i)}-\hat\beta
 =-\frac{G^{-1}x_i e_i}{1-h_{ii}},\qquad h_{ii}=x_i^\top G^{-1}x_i.
$$

The squared change in fitted values, scaled by $p s^2$, is

$$
\begin{aligned}
D_i&=\frac{\|X\hat\beta-X\hat\beta_{(-i)}\|^2}{p s^2}
 =\frac{(\hat\beta-\hat\beta_{(-i)})^\top G(\hat\beta-\hat\beta_{(-i)})}{p s^2}\\
 &=\frac{e_i^2 x_i^\top G^{-1}x_i}{p s^2(1-h_{ii})^2}
 =\boxed{\frac{e_i^2}{p s^2}\frac{h_{ii}}{(1-h_{ii})^2}}.
\end{aligned}
$$

Thus Cook's distance combines leverage with the residual's effect on the fitted coefficients; it is not merely a large-residual detector.

<a name="section-3-3-5"></a>

### 3.3.5 Autocorrelation and unequal variance

<a name="ex-ch3-diagnostics"></a>

**Example 3.3.1 — Autocorrelation and a funnel-shaped residual plot.**

Suppose a daily-return regression has lag-one sample residual autocorrelation $\hat\rho_1=0.60$ and a funnel-shaped residual-versus-fitted plot. The rough Durbin–Watson approximation gives $DW\approx2(1-0.60)=0.8$, suggestive of positive serial correlation; the funnel suggests heteroskedasticity. Under suitable weak-dependence assumptions, a heteroskedasticity-and-autocorrelation-consistent (HAC) covariance estimator is a more fitting starting point for inference than ordinary HC0–HC3, which do not automatically allow serial dependence. The diagnostic patterns alone do not establish a correctly specified conditional mean.

**Chapter synthesis — From inference to model assessment.** Multicollinearity concerns the geometry of the design and the precision of coefficient estimates, whereas heteroskedasticity and serial dependence concern the covariance of the errors. Partial regression isolates predictor variation; the sandwich formula shows why unchanged OLS estimates can require different standard errors. Residual, leverage and influence diagnostics guide further investigation, rather than automatically validating or invalidating a model. These results complete the regression foundations of Unit I and prepare us for statistical learning in Unit II.

---

[Previous: Chapter 2](chapter-02.md) · [Unit I contents](README.md)
