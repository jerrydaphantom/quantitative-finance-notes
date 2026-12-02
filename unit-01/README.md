# Unit I — Linear Regression and Statistical Inference

**Motivation and scope.** This unit develops the connection between linear regression, matrix algebra and classical statistical inference. The purpose is not to memorise disconnected tests: it is to understand how an estimator is constructed, why it fluctuates from sample to sample, how its uncertainty is measured and how that uncertainty is used to evaluate a hypothesis. Regression provides a foundation for estimating financial factor exposures, interpreting empirical relationships and assessing quantitative models.

**Prerequisites.** Elementary probability, matrix algebra and multivariable differentiation. The key probability and linear algebra identities needed for least squares are reviewed in Chapter 1.

| **Chapter** | **Topic** | **Guiding question** |
| --- | --- | --- |
| [1](chapter-01.md) | Regression foundations and least squares | How are regression coefficients estimated, and how is their sampling uncertainty derived? |
| [2](chapter-02.md) | Classical inference and hypothesis tests | How do sampling distributions lead to confidence intervals and tests of individual and joint restrictions? |
| [3](chapter-03.md) | Multicollinearity, robust inference and diagnostics | What changes when classical assumptions fail, and how can a fitted model be diagnosed? |

**Learning objectives.** By the end of this unit, the reader should be able to:

- Interpret conditional error assumptions; derive OLS and its covariance; explain full column rank, projections, residuals and $n-p$ degrees of freedom.

- Distinguish normal, chi-squared and Student's $t$ distributions; construct and interpret confidence intervals and one- or two-sided $t$-tests, including p-values.

- Test linear restrictions (such as $H_0:\beta_1+\beta_2=1$), derive exact joint $F$-tests with correlated coefficient estimates, explain Gaussian whitening and formulate nonlinear Wald statistics.

- Recall the finite-dimensional and compact self-adjoint spectral theorems; explain the Frisch–Waugh–Lovell theorem, multicollinearity and variance inflation.

- Distinguish classical, HC0–HC3 and HAC covariance estimates; interpret leverage, standardised residuals and Cook's distance.

## Companion appendices

- [Appendix A — Functional Analysis Refresher: Compact Self-Adjoint Spectral Theorem](../appendices/appendix-a.md)
- [Appendix B — Numerical Linear Algebra: QR and SVD](../appendices/appendix-b.md)

End-of-unit exercises, worked solutions and the formula sheet will be added after their separate editorial review.
