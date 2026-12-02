<a name="app-qrsvd"></a>
# Appendix B — Numerical Linear Algebra: QR and SVD

[Textbook home](../README.md) · [Appendix contents](README.md) · [Unit I contents](../unit-01/README.md)

This appendix records the QR and singular value decompositions used to solve least-squares problems, and explains their existence, singular-vector identities and numerical conditioning.

## B.1 QR decomposition and Gram--Schmidt

<a name="def-app-b-qr"></a>
**Definition B.1.1 — Reduced QR decomposition.**

For a full-column-rank $X\in\mathbb{R}^{n\times p}$ with $n\ge p$, its reduced QR factorisation is $X=QR$, where $Q\in\mathbb{R}^{n\times p}$ has orthonormal columns ($Q^\top Q=I_p$) and $R\in\mathbb{R}^{p\times p}$ is invertible and upper triangular. 

A QR factorisation also exists for rank-deficient matrices, although $R$ then fails to be invertible in this convention and the classical Gram–Schmidt normalisation must be modified or completed by additional basis vectors.

For columns $x_1,\ldots,x_p$ of full rank, Gram–Schmidt constructs recursively

$$
r_{ij}=q_i^\top x_j\ (i<j),\qquad
 w_j=x_j-\sum_{i<j}r_{ij}q_i,\qquad
 r_{jj}=\|w_j\|,\quad q_j=w_j/r_{jj}.
$$

These identities imply $x_j=\sum_{i\le j}r_{ij}q_i$, hence $X=QR$, with $R$ upper triangular. In floating-point arithmetic Householder QR is often preferable to classical Gram–Schmidt. Substituting $X=QR$ into the normal equations and using $Q^\top Q=I$ gives

$$
R^\top R\hat\beta=R^\top Q^\top y.
$$

**Least squares via QR.**

<a name="eq-app-b-qr-solution"></a>
$$
R\hat\beta=Q^\top y.
\tag{B.1}
$$

The final system is solved by triangular back substitution without forming $(X^\top X)^{-1}$.

## B.2 SVD existence and the singular-vector identities

<a name="thm-app-b-svd"></a>
**Theorem B.2.1 — Singular value decomposition.**

Every real $n\times p$ matrix has a full singular value decomposition $X=U\Sigma V^\top$, where $U\in\mathbb{R}^{n\times n}$ and $V\in\mathbb{R}^{p\times p}$ are orthogonal, and $\Sigma$ is a rectangular diagonal matrix containing nonnegative singular values. Exactly $\operatorname{rank}(X)$ of these are positive. For rank $r$, the compact SVD is $X=U_r\Sigma_rV_r^\top$.

*Proof.* 
The spectral theorem applied to the symmetric positive-semidefinite Gram matrix gives

$$
X^\top Xv_i=\sigma_i^2v_i,
$$

with orthonormal eigenvectors $v_i$. For $\sigma_i>0$ define $u_i=Xv_i/\sigma_i$; then

$$
u_i^\top u_j=\frac{v_i^\top X^\top Xv_j}{\sigma_i\sigma_j}=\delta_{ij},\qquad
 Xv_i=\sigma_iu_i,\quad X^\top u_i=\sigma_iv_i.
$$

Thus the $v_i$ are right singular vectors in coefficient (input) space $\mathbb{R}^p$, while the $u_i$ are left singular vectors in observation (output) space $\mathbb{R}^n$. If $\sigma_i=0$, then $\|Xv_i\|^2=v_i^\top X^\top Xv_i=0$, so $Xv_i=0$. Their respective orthonormal sets can be completed to bases, establishing the full SVD.
$\square$

The $\sigma_i^2$ are the nonzero eigenvalues of both $X^\top X$ and $XX^\top$.

## B.3 SVD solution, pseudoinverse and numerical conditioning

For full-column-rank $X$, use the reduced SVD (so $U\in\mathbb{R}^{n\times p}$ and $\Sigma\in\mathbb{R}^{p\times p}$).

**Least squares via SVD.**

<a name="eq-app-b-svd-solution"></a>
$$
\hat\beta=V\Sigma^{-1}U^\top y
 =\sum_{i=1}^p\frac{u_i^\top y}{\sigma_i}v_i.
\tag{B.2}
$$

When $X$ is rank-deficient, the Moore–Penrose solution $X^+y=V_r\Sigma_r^{-1}U_r^\top y$ is the minimum-norm least-squares solution. Small positive singular values magnify errors in their associated coefficient directions. The 2-norm condition number for full-column-rank $X$ is $\kappa_2(X)=\sigma_{\max}/\sigma_{\min}$, so $\kappa_2(X^\top X)=\kappa_2(X)^2$.

<a name="ex-app-b-rectangular"></a>
**Example B.3.1 — Singular vectors of a rectangular matrix.**

For

$$
X=\begin{pmatrix}1&2\\1&-2\\0&0\end{pmatrix},\quad
 X^\top X=\begin{pmatrix}2&0\\0&8\end{pmatrix},
$$

we have $\sigma_1=2\sqrt2$, $\sigma_2=\sqrt2$, $v_1=(0,1)^\top$, $v_2=(1,0)^\top$, $u_1=(1,-1,0)^\top/\sqrt2$, and $u_2=(1,1,0)^\top/\sqrt2$. The singular vectors explain the mapping from $\mathbb{R}^2$ into $\mathbb{R}^3$.

**Statistical versus numerical difficulty.** QR or SVD can solve a least-squares problem more reliably than explicitly inverting $X^\top X$. Neither procedure eliminates the fundamental statistical uncertainty caused by near-collinearity; better numerical arithmetic does not add information to the observations.

---

[Appendix contents](README.md) · [Unit I contents](../unit-01/README.md)
