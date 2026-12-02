<a name="app-compact"></a>
# Appendix A — Functional Analysis Refresher: Compact Self-Adjoint Spectral Theorem

[Textbook home](../README.md) · [Appendix contents](README.md) · [Unit I contents](../unit-01/README.md)

This appendix records the Hilbert-space digression motivated by finite-dimensional covariance whitening. It is mathematically independent of the finite-sample OLS $F$-test, which requires only a finite-dimensional positive-definite matrix square root.

## A.1 Hilbert spaces, boundedness and compactness

Let $H$ be a real or complex Hilbert space. In the complex case we take the inner product to be linear in its first argument.

<a name="def-app-a-bounded"></a>
**Definition A.1.1 — Bounded linear operator.**

A linear operator $T:H\to H$ is *bounded* if there is $C\ge0$ such that

$$
\|Tx\|\le C\|x\|\quad(x\in H),\qquad
 \|T\|=\sup_{\|x\|=1}\|Tx\|<\infty.
$$

For linear operators between normed spaces, boundedness is equivalent to continuity.

<a name="def-app-a-compact"></a>
**Definition A.1.2 — Compact operator.**

A bounded linear operator $T$ is *compact* if the closure of the image of every bounded set is compact. Equivalently, for every bounded sequence $(x_n)$, the sequence $(Tx_n)$ has a norm-convergent subsequence.

In finite dimensions all bounded operators are compact, but in infinite dimensions boundedness is much weaker.

<a name="ex-app-a-identity"></a>
**Example A.1.1 — A bounded operator that is not compact.**

The identity on $\ell^2$ is bounded but not compact: the bounded standard-basis sequence $e_n$ satisfies $\|e_n-e_m\|=\sqrt2$ for $n\ne m$, so it has no convergent subsequence.

<a name="def-app-a-selfadjoint"></a>
**Definition A.1.3 — Self-adjointness and positivity.**

A bounded $T$ is *self-adjoint* if $\langle Tx,y\rangle=\langle x,Ty\rangle$ for all $x,y\in H$. It is *positive* if $\langle Tx,x\rangle\ge0$ for all $x$; *strictly positive* if this is $>0$ for $x\ne0$; and *uniformly positive* (coercive) if there exists $c>0$ with $\langle Tx,x\rangle\ge c\|x\|^2$ for all $x$. 

**Strict versus uniform positivity.** Strict positivity does not imply a bounded inverse in infinite dimensions.

## A.2 Full theorem and representation

<a name="thm-app-a-spectral"></a>
**Theorem A.2.1 — Spectral theorem for compact self-adjoint operators.**

Let $T:H\to H$ be a compact self-adjoint bounded linear operator. Then there exists a finite or countably infinite orthonormal family $(e_j)_{j\in J}$ of eigenvectors with nonzero real eigenvalues $(\lambda_j)_{j\in J}$, each of finite multiplicity, such that

$$
H=\ker T\oplus\overline{\operatorname{span}}\{e_j:j\in J\},\qquad
 Tx=\sum_{j\in J}\lambda_j\langle x,e_j\rangle e_j
$$

for every $x\in H$, with convergence in norm. If the nonzero spectrum is infinite, its eigenvalues tend to zero in absolute value, counting multiplicity. Eigenspaces for distinct eigenvalues are orthogonal; every nonzero spectral value is an eigenvalue; and, if $T$ is positive, all its nonzero eigenvalues are positive. Add an orthonormal basis of $\ker T$ to obtain an orthonormal eigenbasis of $H$.

## A.3 Proof of the spectral theorem

*Proof of Theorem [A.2.1](#thm-app-a-spectral).* 
We supply the main argument, retaining the essential uses of self-adjointness and compactness. If $T=0$, the assertion holds with an empty family of nonzero eigenvalues; hence assume $T\ne0$ when constructing the first eigenvector.

**1. Real eigenvalues and orthogonal eigenspaces.** If $Tx=\lambda x$ with $x\ne0$, self-adjointness gives

$$
\lambda\|x\|^2=\langle Tx,x\rangle=\langle x,Tx\rangle=\overline\lambda\|x\|^2,
$$

so $\lambda\in\mathbb{R}$. If $Tx=\lambda x$, $Ty=\mu y$ and $\lambda\ne\mu$, then

$$
\lambda\langle x,y\rangle=\langle Tx,y\rangle=\langle x,Ty\rangle=\mu\langle x,y\rangle,
$$

so $\langle x,y\rangle=0$.

**2. Existence of a norm-attaining eigenvalue.** For a bounded self-adjoint operator,

$$
\|T\|=\sup_{\|x\|=1}|\langle Tx,x\rangle|.
$$

The bound of the supremum by $\|T\|$ follows from Cauchy–Schwarz; the reverse bound follows by polarisation and the parallelogram identity. Choose unit vectors $x_n$ whose quadratic forms approach $\lambda=\|T\|$ or $-\|T\|$ after selecting a sign subsequence. Then

$$
\|(T-\lambda I)x_n\|^2
 =\|Tx_n\|^2-2\lambda\langle Tx_n,x_n\rangle+\lambda^2
 \le2\|T\|^2-2\lambda\langle Tx_n,x_n\rangle\to0.
$$

Because $T$ is compact, a subsequence of $Tx_n$ converges. Since $\lambda\ne0$ and $\lambda x_n=Tx_n-(T-\lambda I)x_n$, the same subsequence of $x_n$ converges to a unit vector $x$. Continuity gives $Tx=\lambda x$.

**3. Finite multiplicity and accumulation.** If a nonzero eigenvalue had an infinite-dimensional eigenspace, take orthonormal eigenvectors $e_n$ there; their images would be separated by the fixed distance $\sqrt2|\lambda|$, contradicting compactness. More generally, infinitely many orthonormal eigenvectors with $|\lambda_n|\ge\delta>0$ would satisfy

$$
\|Te_n-Te_m\|^2=|\lambda_n|^2+|\lambda_m|^2\ge2\delta^2,
$$

again contradicting compactness. Hence nonzero eigenvalues have finite multiplicity and may accumulate only at zero.

**4. Completeness.** Choose a unit eigenvector $e_1$ with eigenvalue of maximum absolute value, then restrict $T$ to the invariant orthogonal complement $e_1^\perp$. Continue. If the remaining restriction is zero, stop: its domain lies in $\ker T$. Otherwise, at stage $n$, the norm of the remaining restriction is $|\lambda_{n+1}|$, which tends to zero if infinitely many stages occur. Let $M$ be the closed span of the selected eigenvectors. If the construction stops after finitely many steps, $T$ vanishes on $M^\perp$. Otherwise, for $x\in M^\perp$ we have $\|Tx\|\le|\lambda_{n+1}|\|x\|$ for all $n$, so $Tx=0$; thus $M^\perp\subseteq\ker T$. Conversely, if $Tx=0$, then $\lambda_j\langle x,e_j\rangle=\langle x,Te_j\rangle=\langle Tx,e_j\rangle=0$, so $x\in M^\perp$. Thus $M^\perp=\ker T$.

**5. Expansion and spectrum.** The orthonormal expansion of $x$ in $M\oplus\ker T$ and boundedness of $T$ give

$$
Tx=\sum_j\lambda_j\langle x,e_j\rangle e_j.
$$

If $\mu\ne0$ is not one of the $\lambda_j$, the numbers $|\lambda_j-\mu|$ are bounded away from zero (as $\lambda_j\to0$); $T-\mu I$ then has a bounded inverse in the spectral basis, including the kernel component. Hence every nonzero spectral point is an eigenvalue.
$\square$

## A.4 A complete example on $\ell^2$

<a name="ex-app-a-diagonal"></a>
**Example A.4.1 — A compact diagonal operator.**

Let

$$
H=\ell^2=\left\{(x_n):\sum_{n\ge1}|x_n|^2<\infty\right\},\qquad
 T(x_1,x_2,\ldots)=(x_1,x_2/2,x_3/3,\ldots).
$$

**Linearity and boundedness.** $T(ax+by)=aTx+bTy$, and

$$
\|Tx\|_2^2=\sum_{n\ge1}\frac{|x_n|^2}{n^2}\le\|x\|_2^2,
$$

with equality for $e_1$, so $\|T\|=1$.

**Self-adjointness.** Using the complex $\ell^2$ inner product,

$$
\langle Tx,y\rangle=\sum_{n\ge1}\frac{x_n\overline{y_n}}n=\langle x,Ty\rangle.
$$

**Positivity.** $\langle Tx,x\rangle=\sum_{n\ge1}|x_n|^2/n>0$ for $x\ne0$, so $T$ is strictly positive. But $\langle Te_n,e_n\rangle=1/n\to0$, so no uniform positive lower bound exists.

**Compactness.** Define the finite-rank operators

$$
T_N(x_1,x_2,\ldots)=(x_1,x_2/2,\ldots,x_N/N,0,0,\ldots).
$$

Each $T_N$ is compact. For every $x$,

$$
\|(T-T_N)x\|^2=\sum_{n>N}\frac{|x_n|^2}{n^2}
 \le\frac{1}{(N+1)^2}\|x\|^2,
$$

so $\|T-T_N\|\le 1/(N+1)\to0$. In fact equality holds at $x=e_{N+1}$. The operator-norm limit of compact operators is compact: approximate the image of the unit ball by a finite $\varepsilon$-net for $T_N$ and use the uniform norm bound on $T-T_N$ to obtain a finite $2\varepsilon$-net for the image under $T$. Therefore $T$ is compact.

**Spectral decomposition.** $Te_n=n^{-1}e_n$; the eigenvalues are $1/n$, simple, positive, and tend to zero. The standard basis is orthonormal and complete, and $\ker T=\{0\}$, so

$$
Tx=\sum_{n=1}^{\infty}\frac1n\langle x,e_n\rangle e_n.
$$

**No bounded inverse.** solving $Tx=y$ requires $x_n=ny_n$. The vector $y=(1,1/2,1/3,\ldots)$ belongs to $\ell^2$, but the formal preimage $(1,1,1,\ldots)$ does not. Thus $T$ is injective but not surjective, and its inverse on its range is unbounded. In particular, strict positivity does not give a bounded inverse here.

## A.5 Resolvent, spectrum and continuous spectrum

<a name="def-app-a-spectrum"></a>
**Definition A.5.1 — Resolvent and spectrum.**

For a bounded operator on a complex Hilbert space, the *resolvent set* and *spectrum* are

$$
\rho(T)=\{\lambda\in\mathbb C:(T-\lambda I)^{-1}\text{ exists on all of }H\text{ and is bounded}\},
 \qquad \sigma(T)=\mathbb C\setminus\rho(T).
$$

The spectrum may contain non-eigenvalues.

<a name="ex-app-a-diagonal-spectrum"></a>
**Example A.5.1 — Spectrum of the compact diagonal operator.**

For the compact diagonal $T$ above,

$$
\sigma(T)=\{1,1/2,1/3,\ldots\}\cup\{0\},
$$

where $0$ is *not* an eigenvalue: $\ker T=\{0\}$, but no bounded inverse exists. The unit vectors $e_n$ satisfy $\|Te_n\|=1/n\to0$, exhibiting approximate eigenvectors for $\lambda=0$.

<a name="ex-app-a-multiplication"></a>
**Example A.5.2 — Continuous spectrum of a multiplication operator.**

Contrast the multiplication operator $M:L^2([0,1])\to L^2([0,1])$ defined by $(Mf)(x)=xf(x)$. This operator is bounded, positive and self-adjoint, but not compact.

If $\lambda\notin[0,1]$, multiplication by $1/(x-\lambda)$ is a bounded inverse to $M-\lambda I$. If $\lambda\in[0,1]$, choose normalised $L^2$ functions supported on progressively narrower intervals around $\lambda$; then $\|(M-\lambda I)f_n\|\to0$, so no bounded inverse exists. Therefore

$$
\boxed{\sigma(M)=[0,1]}.
$$

However, $Mf=\lambda f$ implies $(x-\lambda)f(x)=0$ almost everywhere, which forces $f=0$ in $L^2$, so $M$ has *no eigenvalues*. This is continuous spectrum. The general self-adjoint spectral theorem describes such cases through a projection-valued measure $E$ and the spectral integral $M=\int_{\sigma(M)}\lambda\,dE(\lambda)$.

---

[Appendix contents](README.md) · [Unit I contents](../unit-01/README.md)
