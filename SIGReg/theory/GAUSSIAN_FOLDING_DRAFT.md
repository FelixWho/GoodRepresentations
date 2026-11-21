# A perfectly Gaussian representation can still erase useful information

**Status:** theoretical research draft, derived for this project. The proofs below are self-contained; their novelty has not been established. This is a constructed nonlinear counterexample, not a claim about the trained image encoders in the empirical reports.

Imagine that two views agree exactly about an object's position on a half-circle, but each sees a noisy version of a binary attribute. A nonlinear encoder can fold the two halves of the plane together. The views then agree perfectly, and the output has exactly the standard Gaussian distribution. Yet the binary attribute disappears completely.

The representation has two coordinates, identity covariance, and a full two-dimensional Gaussian density. No direction sampler, covariance test, or more accurate test of its marginal distribution can reveal the missing attribute. The problem is which information was retained, rather than whether the output distribution has the desired shape.

The construction gives four different statements:

1. Every global minimizer of an ideal population alignment-plus-Gaussianization objective loses the attribute, in an encoder class containing the fold.
2. The same conclusion holds for the **expected finite-batch** per-view penalty when the encoder class is closed under composition with the fold and a global minimum is attained. This includes the expected SIGReg estimator, without assuming that its finite-batch bias vanishes.
3. For arbitrary encoders, small alignment implies a quantitative loss of recoverability **after fixed additive Gaussian representation noise**. This last result does not assert information loss from a noiseless representation with merely small alignment.
4. Adding independent noise to the input views gives a smooth, everywhere-positive joint density with finite mutual information. The objective still strictly prefers the bit-erasing fold to the identity for a quantified range of noise levels. This comparison does not characterize every global minimizer of the noisy-view problem.

The general phenomenon of optimal contrastive representations suppressing shared features predates this draft. See [Robinson et al., NeurIPS 2021, §2.2, p. 3](https://proceedings.neurips.cc/paper/2021/file/27934a1f19d678a1377c257b9a780e80-Paper.pdf), and Proposition 1 of its [supplement](https://proceedings.neurips.cc/paper/2021/file/27934a1f19d678a1377c257b9a780e80-Supplemental.pdf). The contribution to assess here is the particular Gaussian construction, its regularity, its quantified downstream cost, and the finite-batch composition argument—not the first observation that feature suppression can occur.

## 1. A two-view model with a predictable binary attribute

Fix $0<q<1/2$. Draw independent variables

$$
R\sim\chi_2,\qquad \Theta\sim\mathrm{Unif}[0,\pi),\qquad
B\sim\mathrm{Unif}\{-1,+1\}.
$$

The variable $B$ is the downstream target. It has mean zero and variance one. Independently draw two signs $E_1,E_2$ with

$$
\Pr(E_v=-1)=q,\qquad \Pr(E_v=+1)=1-q.
$$

Define the unsigned location, observed signs, and views by

$$
U=R(\cos\Theta,\sin\Theta),\qquad
B_v=BE_v,\qquad X^{(v)}=B_vU.
$$

Each view is an exact standard Gaussian:

$$
X^{(v)}\sim\mathcal N(0,I_2).
$$

Indeed, $B_v$ is a fair sign independent of $(R,\Theta)$, so it turns the uniform half-circle angle into a uniform full-circle angle. Combining that angle with an independent $\chi_2$ radius gives a standard two-dimensional Gaussian.

**The pair of views is not jointly Gaussian.** It shares the unsigned location exactly, while the signs can differ. This is a different data model from the jointly Gaussian view pair used in the repository's linear theorem.

The observed sign $B_v$ is recoverable from $X^{(v)}$: away from a null set, it is the sign of the second coordinate. The unsigned location $U$ is also recoverable. Writing $a=1-2q$, the best squared-error predictor is

$$
\mathbb E[B\mid X^{(v)}]=aB_v.
$$

Consequently, the **Bayes mean squared error**, allowing every measurable predictor, is

$$
\mathrm{MMSE}(B\mid X^{(v)})
:=\inf_h\mathbb E[(B-h(X^{(v)}))^2]
=1-a^2=4q(1-q).
$$

The corresponding Bayes classification error is $q$. These are different metrics: all later quantities called MSE refer to the squared error of the standardized $\{-1,+1\}$ target.

## 2. The Gaussian-preserving fold

Identify the plane with the complex numbers and define

$$
F(0)=0,\qquad
F(re^{it})=re^{2it}\quad(r>0).
$$

Equivalently,

$$
F(x,y)=\frac{(x^2-y^2,\,2xy)}{\sqrt{x^2+y^2}}
\quad\text{when }(x,y)\ne(0,0).
$$

This map preserves the radius and doubles the angle. In particular,

$$
F(-x)=F(x),\qquad
F(X^{(1)})=F(X^{(2)})=R(\cos 2\Theta,\sin 2\Theta).
$$

Since $2\Theta$ is uniform on $[0,2\pi)$, the common output is exactly $\mathcal N(0,I_2)$. It depends only on $(R,\Theta)$, which is independent of $B$. Therefore

$$
\mathrm{MMSE}(B\mid F(X^{(v)}))=1,
$$

and the Bayes classification error becomes $1/2$. The MSE increase over the input is exactly $(1-2q)^2$.

### Regularity and local rank

The fold is continuous at the origin because $\|F(x)\|=\|x\|$. Away from the origin, express its derivative in orthonormal radial and angular bases at the input and output. It is represented by

$$
\begin{pmatrix}1&0\\0&2\end{pmatrix}.
$$

Thus its Jacobian has singular values $1$ and $2$, determinant $2$, and rank two at every nonzero point. It is locally invertible there, but globally two-to-one: $x$ and $-x$ have the same image.

The derivative norm is at most $2$ away from the origin. Integrating along a line segment that avoids the origin proves the $2$-Lipschitz bound. If the segment passes through the origin, the bound follows from continuity and the triangle inequality, or by splitting the segment at the origin. Hence

$$
\|F(x)-F(y)\|\le 2\|x-y\|\quad\text{for all }x,y.
$$

This is not a dimension bottleneck: both input and output lie in $\mathbb R^2$, the output covariance is $I_2$, and the map has full local rank almost everywhere. Global folding is what destroys the bit.

## 3. Every ideal population minimizer loses the bit

Use the repository's alignment normalization for two-dimensional outputs:

$$
A(f)=\frac18\mathbb E\|f(X^{(1)})-f(X^{(2)})\|^2.
$$

Let $\mathcal R(P)$ be any nonnegative distribution penalty with

$$
\mathcal R(\mathcal N(0,I_2))=0,
$$

and define, for $\beta\ge0$,

$$
J(f)=A(f)+\beta\mathcal R(\mathcal L(f(X^{(1)}))).
$$

Here $\mathcal L$ denotes a probability law. The views have equal marginals, so averaging the two population marginal penalties gives the same expression. For the usual weighted objective $(1-\lambda)A+\lambda\mathcal R$, divide by $1-\lambda>0$ and take $\beta=\lambda/(1-\lambda)$.

**Theorem 1.** In any class of measurable encoders containing $F$, the minimum of $J$ is zero. Every global minimizer is independent of $B$ and has target Bayes MSE $1$.

**Proof.** The fold has $A(F)=0$ and Gaussian output, hence $J(F)=0$. Both terms of $J$ are nonnegative, so any global minimizer $f_*$ has $A(f_*)=0$.

Set $\delta_f(U)=f(U)-f(-U)$. The two signs disagree with probability $2q(1-q)$, independently of $U$. Therefore

$$
A(f)=\frac{q(1-q)}4\mathbb E\|\delta_f(U)\|^2.
$$

Because $q(1-q)>0$, zero alignment forces $f_*(U)=f_*(-U)$ almost surely. Thus $f_*(X^{(v)})=f_*(U)$ almost surely. It is a function of $U$, independent of $B$, so its optimal predictor of $B$ is zero and its Bayes MSE is $1$. ∎

This is an objective-level statement about every global minimizer, not a claim that a particular optimizer reaches one. It also does not depend on a poor choice of marginal kernel: any nonnegative penalty vanishing at the standard Gaussian has the same failure on this model.

## 4. Extension to expected finite-batch SIGReg

Finite-batch SIGReg does not have zero expected penalty even at a Gaussian distribution. Consequently, Theorem 1 alone does not establish that $F$ minimizes the expected implementation loss. A different argument handles that issue.

Let $\Psi_N(P)$ be the expected value of any per-view batch statistic applied to $N$ independent samples from $P$, including its direction-sampling randomness. It may include quadrature error, diagonal terms, finite-batch bias, or an additive constant. Define

$$
J_N(f)=A(f)+\beta\Psi_N(\mathcal L(f(X^{(1)}))).
$$

The essential assumption is that the regularization term is a functional of the **single-view output law**. This covers the expected per-view SIGReg estimator. A statistic that uses additional cross-view information, or a history-dependent training procedure without a fixed objective, needs a separate argument.

**Theorem 2.** Suppose an encoder class $\mathcal F$ is closed under $f\mapsto f\circ F$, and a global minimum of $J_N$ is attained in that class with finite objective value. Then every global minimizer has zero alignment, is independent of $B$, and has Bayes MSE $1$ for $B$.

**Proof.** For any $f\in\mathcal F$, put $g=f\circ F$. Since $F(X^{(v)})$ and $X^{(v)}$ have exactly the same Gaussian distribution,

$$
\mathcal L(g(X^{(v)}))=\mathcal L(f(X^{(v)})).
$$

Their expected per-view penalties are identical, including all finite-batch effects. But $g(X^{(1)})=g(X^{(2)})$ almost surely, so

$$
J_N(g)=J_N(f)-A(f).
$$

Any attained global minimizer must therefore have $A(f)=0$. The last part of the proof of Theorem 1 then applies. ∎

The class of all continuous encoders is closed under this composition, as is the class of all Lipschitz encoders when there is no fixed upper bound on the Lipschitz constant. This closure is **not automatic** for a fixed neural architecture, a fixed parameter budget, or a fixed Lipschitz bound. The theorem does not establish existence of a minimizer in those classes. Nor does it claim that the fold itself is the finite-batch optimum: a finite-batch penalty may prefer a different marginal distribution, which an optimal encoder can still realize after folding.

### A direct comparison with every linear encoder

For any matrix $W\in\mathbb R^{2\times2}$, the linear encoder $x\mapsto Wx$ and the nonlinear encoder $x\mapsto WF(x)$ have identical Gaussian marginals, with covariance $WW^\top$. Since $\mathbb E[UU^\top]=I_2$,

$$
A(W)=q(1-q)\|W\|_F^2,\qquad A(W\circ F)=0.
$$

Thus, for the expected finite-batch penalty as well,

$$
J_N(W)-J_N(W\circ F)=q(1-q)\|W\|_F^2>0
\quad\text{if }W\ne0.
$$

When $W$ is invertible, its noiseless representation preserves all input information and has target Bayes MSE $4q(1-q)$; $W\circ F$ has target Bayes MSE $1$. The objective strictly prefers the latter despite the identical output law.

## 5. Smooth near-optimal encoders still erase the bit

The exact fold is not differentiable at the origin. For $\varepsilon>0$, define the smooth approximation

$$
F_\varepsilon(x,y)=
\frac{(x^2-y^2,\,2xy)}{\sqrt{x^2+y^2+\varepsilon^2}}.
$$

It remains even, so $A(F_\varepsilon)=0$ and its output is independent of $B$ exactly. Its Bayes target MSE is still $1$.

At radius $r$, its output radius is $r^2/\sqrt{r^2+\varepsilon^2}$. Consequently,

$$
\|F_\varepsilon(x)-F(x)\|
=r-\frac{r^2}{\sqrt{r^2+\varepsilon^2}}
\le\sqrt{r^2+\varepsilon^2}-r\le\varepsilon.
$$

Coupling the two outputs using the same input gives

$$
W_2\bigl(\mathcal L(F_\varepsilon(X)),\mathcal N(0,I_2)\bigr)
\le\varepsilon.
$$

Here $W_2$ is the square-root optimal mean squared transport distance. The smooth approximation is also $2$-Lipschitz: its radial derivative and its angular stretch are bounded by $2$, and its derivative at the origin is zero.

For a population characteristic-function discrepancy

$$
\mathcal R_\nu(P)=\int
|\varphi_P(\omega)-e^{-\|\omega\|^2/2}|^2\,\nu(d\omega),
\qquad C_\nu:=\int\|\omega\|^2\,\nu(d\omega)<\infty,
$$

the coupling bound and $|e^{is}-e^{it}|\le|s-t|$ imply

$$
\mathcal R_\nu(\mathcal L(F_\varepsilon(X)))
\le C_\nu\varepsilon^2,\qquad
J(F_\varepsilon)\le\beta C_\nu\varepsilon^2.
$$

This includes sliced characteristic-function penalties with finite second frequency moment, and their population finite-quadrature versions with nonnegative weights. The result concerns the population discrepancy, not the biased expected finite-batch statistic.

Thus smooth encoders can approach the ideal objective's infimum while keeping the same complete loss of the bit. If an approximation $h$ to the fold is used, the symmetrized map $(h(x)+h(-x))/2$ preserves evenness exactly. That observation does not claim that a fixed CNN represents the analytic fold exactly.

## 6. Near-alignment with a noisy readout: a quantitative bound

Small nonzero differences can carry a bit perfectly in exact arithmetic. We therefore add an explicit readout-noise assumption for this approximate result.

Let $f:\mathbb R^2\to\mathbb R^2$ be any measurable encoder with finite $A(f)$. For a fixed absolute noise standard deviation $\sigma>0$, observe

$$
Z_\sigma=f(X^{(1)})+\sigma\xi,
\qquad \xi\sim\mathcal N(0,I_2),
$$

where $\xi$ is independent of the data. No Gaussianity assumption is imposed on $f(X^{(1)})$.

**Theorem 3.** The Bayes target MSE satisfies

$$
\mathrm{MMSE}(B\mid Z_\sigma)
\ge
\max\left\{
4q(1-q),\quad
1-\frac{(1-2q)^2 A(f)}{q(1-q)\sigma^2}
\right\}.
$$

For a nonnegative population objective $J=A+\beta\mathcal R$, it follows that

$$
\mathrm{MMSE}(B\mid Z_\sigma)
\ge
\max\left\{
4q(1-q),\quad
1-\frac{(1-2q)^2 J(f)}{q(1-q)\sigma^2}
\right\}.
$$

**Proof.** Giving a predictor the unsigned location $U$ can only reduce its error. Put $a=1-2q$ and

$$
m(Z_\sigma,U)=\mathbb E[B_1\mid Z_\sigma,U].
$$

Conditional on $(B_1,U)$, the observation $Z_\sigma$ is independent of $B$. Since $\mathbb E[B\mid B_1,U]=aB_1$, the tower property gives

$$
\mathbb E[B\mid Z_\sigma,U]=a\,m(Z_\sigma,U).
$$

The prior distribution of $B_1$ conditional on $U$ is fair. Pinsker's inequality for its posterior, using natural logarithms, gives

$$
\mathbb E[m(Z_\sigma,U)^2]
\le 2I(B_1;Z_\sigma\mid U).
$$

For completeness, the posterior has probabilities $(1+m)/2$ and $(1-m)/2$. Its total variation distance from the fair prior is $|m|/2$, so its relative entropy from that prior is at least $m^2/2$. Averaging gives the displayed inequality.

Conditional on $U=u$, the two observation laws are Gaussians with means $f(u)$ and $f(-u)$ and common covariance $\sigma^2I_2$. Compare both with the Gaussian whose mean is their midpoint and whose covariance is the same. The mean relative entropy to this reference upper-bounds their mutual information, giving

$$
I(B_1;Z_\sigma\mid U)
\le\frac{\mathbb E\|f(U)-f(-U)\|^2}{8\sigma^2}.
$$

This follows also from the identity that the mean relative entropy to an arbitrary reference equals mutual information plus the mixture's relative entropy to that reference. A mean displaced by half the separation has Gaussian relative entropy $\|f(u)-f(-u)\|^2/(8\sigma^2)$.

Combining these inequalities with the alignment identity from Theorem 1 yields

$$
\begin{aligned}
\mathrm{MMSE}(B\mid Z_\sigma)
&\ge\mathrm{MMSE}(B\mid Z_\sigma,U)\\
&=1-a^2\mathbb E[m(Z_\sigma,U)^2]\\
&\ge1-\frac{a^2\mathbb E\|f(U)-f(-U)\|^2}{4\sigma^2}\\
&=1-\frac{a^2 A(f)}{q(1-q)\sigma^2}.
\end{aligned}
$$

Finally, $Z_\sigma$ is generated from $X^{(1)}$ using independent noise, so it cannot improve on the input's Bayes MSE $4q(1-q)$. Taking the maximum proves the first bound. The second follows from $A(f)\le J(f)$. ∎

The normalization matters. For the unrescaled objective $L=(1-\lambda)A+\lambda\mathcal R$, replace $J(f)$ in the bound by $L(f)/(1-\lambda)$. The step $A\le J$ is not automatically valid for a biased or signed estimator after subtracting constants.

This theorem is about robustness to a specified noise level. Its bound becomes uninformative as $\sigma\to0$ at fixed nonzero alignment. It therefore does not convert an empirically small covariance eigenvalue, or a weak finite probe, into proof of noiseless information loss.

## 7. The comparison survives independent noise in the input views

The original model shares a continuous unsigned location exactly. The following modification removes that property. This section adds noise to the **input views**, rather than the representation noise used in Theorem 3.

Fix $0<\eta<1$, put $a=\sqrt{1-\eta^2}$, and replace the views by

$$
X_\eta^{(v)}=aB_vU+\eta\varepsilon_v,
\qquad \varepsilon_1,\varepsilon_2\sim\mathcal N(0,I_2),
$$

with independent noises, independent also of all previous variables. Write $c=1-2q$ and $r=c^2$. For this pair define

$$
A_\eta(f)=\frac18\mathbb E
\|f(X_\eta^{(1)})-f(X_\eta^{(2)})\|^2.
$$

**Corollary 4.** Both noisy views remain standard Gaussian. Their joint law has a smooth, everywhere-positive density and finite mutual information. The fold still has standard Gaussian output and loses $B$ completely. Moreover,

$$
A_\eta(F)\le2\eta^2,
\qquad
A_\eta(\mathrm{id})=\frac12(1-a^2r).
$$

Thus any alignment-plus-per-view-marginal objective strictly prefers $F$ to the identity whenever

$$
\eta^2<\frac{1-r}{4-r}.
$$

The statement holds for the expected finite-batch per-view penalty as well, since the two encoders have exactly the same output marginal. Their target Bayes MSEs are

$$
\mathrm{MMSE}(B\mid X_\eta^{(v)})
=1-r\frac2\pi\arcsin(a^2)<1,
\qquad
\mathrm{MMSE}(B\mid F(X_\eta^{(v)}))=1.
$$

**Proof of the distributional claims.** The clean vector $V=B_1U$ is standard Gaussian. The sign $D=B_1B_2=E_1E_2$ is independent of $V$, with probabilities $(1+r)/2$ and $(1-r)/2$ for its two values. The noisy pair therefore has a mixture-of-Gaussians law with component covariance matrices

$$
\Sigma_\pm=
\begin{pmatrix}
I_2&\pm a^2I_2\\
\pm a^2I_2&I_2
\end{pmatrix}.
$$

Their eigenvalues $1-a^2$ and $1+a^2$ are positive. Each component, and hence the mixture, has a smooth positive density. The marginals are $\mathcal N(0,I_2)$. Convexity of relative entropy, comparing the mixture to the product of its marginals, gives the explicit bound

$$
I(X_\eta^{(1)};X_\eta^{(2)})
\le-\log(1-a^4)<\infty.
$$

Indeed, each component has relative entropy $-\tfrac12\log\det\Sigma_\pm=-\log(1-a^4)$ from that product Gaussian.

The transformed noises $\varepsilon'_v=B_v\varepsilon_v$ are still independent standard Gaussians, independent of $(B,B_1,B_2,U)$. Evenness of the fold gives

$$
F(X_\eta^{(v)})=F(aU+\eta\varepsilon'_v).
$$

Both folded outputs are therefore independent of $B$. Each is standard Gaussian because its unfurled input is standard Gaussian and $F$ preserves that marginal law.

**Proof of the objective comparison.** The Lipschitz bound gives

$$
\begin{aligned}
A_\eta(F)
&\le\frac{4\eta^2}{8}\mathbb E
\|\varepsilon'_1-\varepsilon'_2\|^2\\
&=2\eta^2.
\end{aligned}
$$

The views have identity covariance and cross-covariance $a^2rI_2$, so the displayed identity alignment follows. Solving $2\eta^2<\tfrac12[1-(1-\eta^2)r]$ gives the claimed threshold. Their per-view output laws are identical, so their marginal penalties cancel exactly.

**Proof of the input Bayes MSE.** For one view, $B_v$ is the sign of the second coordinate $V_2$ of its clean Gaussian vector $V=B_vU$. Gaussian conditioning gives

$$
V_2\mid X_\eta=x\sim\mathcal N(ax_2,\eta^2),
\qquad
\mathbb E[B\mid X_\eta=x]
=c\left[2\Phi\left(\frac{ax_2}{\eta}\right)-1\right],
$$

where $\Phi$ is the standard Gaussian cumulative distribution function. To evaluate the mean square of the bracket, draw $V_2$ and $V'_2$ independently conditional on $X_\eta$. Their unconditional law is a standard bivariate Gaussian with correlation $a^2$, and

$$
\mathbb E\left[\left(\mathbb E[\mathrm{sign}(V_2)\mid X_\eta]\right)^2\right]
=\mathbb E[\mathrm{sign}(V_2)\mathrm{sign}(V'_2)]
=\frac2\pi\arcsin(a^2).
$$

For the last equality, express two correlated standard Gaussians as projections of an isotropic two-dimensional Gaussian onto unit directions separated by angle $\arccos(a^2)$. Their signs disagree on a fraction $\arccos(a^2)/\pi$ of the uniform angle. The expected sign product is therefore $1-2\arccos(a^2)/\pi=2\arcsin(a^2)/\pi$. Subtracting the squared conditional mean from the target variance one proves the MSE formula. ∎

For the ideal nonnegative population objective, $J_\eta(F)\le2\eta^2$ because the fold's Gaussian discrepancy is zero. Since the infimum is nonnegative, its suboptimality is at most $2\eta^2$. Hence these smooth positive-density view laws admit bit-erasing representations arbitrarily close to the ideal objective's optimum as $\eta\to0$.

The smooth even encoder $F_\varepsilon$ from Section 5 also loses $B$ exactly here and obeys $A_\eta(F_\varepsilon)\le2\eta^2$. For the characteristic-function discrepancy defined there,

$$
J_\eta(F_\varepsilon)\le2\eta^2+\beta C_\nu\varepsilon^2.
$$

This follows from the same evenness and Lipschitz arguments and the unchanged Gaussian input marginal.

**Scope:** these noisy-view statements compare the fold with the identity and bound its population suboptimality. They do not prove that every global minimizer loses $B$. Independent input noise removes exact equality of the folded pair, so the zero-alignment and composition arguments from Theorems 1–2 cannot be reused unchanged.

## 8. Relation to the local papers and the existing linear theorem

[KerJEPA](../../papers/KerJEPA.pdf), §4, Theorem 1 (pp. 4–5), identifies ideal direction-averaged SIGReg with a particular multivariate MMD. Theorem 2 (p. 5) changes how that discrepancy is estimated. The fold leaves the entire output marginal unchanged, so replacing the kernel, integrating directions exactly, or removing estimator bias does not resolve this constructed failure if the objective still consists only of alignment and a per-view marginal penalty.

[Shared Gaussianization](../../papers/SharedGaussianization.pdf), Proposition 1 (p. 3), says that its zero set consists of aligned, uniform **normalized** representations. Proposition 2 (p. 4) relates that target to idealized LeJEPA. The normalized folded code $F(X)/\|F(X)\|$ has exactly that aligned-uniform law and is independent of $B$. More generally, on this model any zero-loss SG solution loses $B$ in its normalized code, because agreement forces that code to be even. **Its raw, pre-normalization radius may still store the observed bit.** We therefore make no claim that every raw SG representation loses the bit. This example does not contradict SG's population InfoNCE certificate, which concerns an objective value, not sufficiency for every predictable attribute. SG's separate nuisance-retention result is Theorem 3 and Proposition 6 (p. 7); that is a different mechanism.

The [existing linear theorem](main.tex) concerns unrestricted linear encoders on a jointly Gaussian view pair and a dimension-dependent preference for rank collapse. The present result concerns nonlinear encoders on a different pair distribution, with exact Gaussian marginals and full-rank folded output. Together they identify distinct failures; neither theorem should be described as the other's extension to the same data model.

There is also an information-theoretic technical point: the original noiseless-input views share the continuous variable $U$ exactly, so their mutual information is infinite. A sufficiency defect should therefore not be written for that original model as the difference of two mutual informations that may both be infinite. Conditional mutual information or a conditional prediction-risk difference avoids that subtraction. Corollary 4 separately provides a finite-mutual-information model with a strict objective preference comparison.

The practical implication is limited but sharp: a marginal-distribution certificate cannot by itself certify that all predictable cross-view information survived. A remedy for this failure needs additional information about which input distinctions remain useful across views, or an explicit restriction preventing the relevant non-injective maps. The mathematical analysis here does not establish a new training method or a publication-level novelty claim.
