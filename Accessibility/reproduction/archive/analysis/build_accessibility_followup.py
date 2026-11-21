"""Build the next-stage research note from proved statements and saved runs."""
from pathlib import Path
import json
import numpy as np
from three_directions_report_helpers import *

ROOT=Path(__file__).resolve().parents[1]
A=json.loads((ROOT/'analysis/alignment_global_boundary/objective_comparison_results.json').read_text())
B=json.loads((ROOT/'analysis/interaction_label_efficiency/results.json').read_text())
C=json.loads((ROOT/'analysis/robust_moment_recovery/comparison_results.json').read_text())
D=json.loads((ROOT/'analysis/interaction_diagnostics/results.json').read_text())
PLOTS=ROOT/'analysis/accessibility_followup'
PLOTS.mkdir(exist_ok=True)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7.3,2.6),constrained_layout=True)
methods=['raw_single','raw_joint','residual_single','residual_joint']
labels=['Raw, one matrix','Raw, joint','Residual, one','Residual, joint']
palette=['#ad5a43','#c49253','#477da2','#28755d']
for ax,model in zip(axes,['cubic','nonpolynomial']):
    rows=[next(s for s in C['summaries'] if s['model']==model and s['d']==8 and s['n']==10000 and s['method']==m) for m in methods]
    mean=np.array([r['mean_product_mse'] for r in rows]); se=np.array([r['standard_error'] for r in rows])
    ax.bar(np.arange(4),mean,color=palette,yerr=se,capsize=3)
    ax.set_xticks(np.arange(4),labels,rotation=22,ha='right',fontsize=7)
    ax.set(yscale='log',ylim=(.003,1.8),ylabel='Mean product MSE',
           title='Cubic mechanisms' if model=='cubic' else 'Nonpolynomial mechanisms')
    for i,y in enumerate(mean):ax.text(i,y*1.3,f'{y:.3f}',ha='center',fontsize=8)
fig.savefig(PLOTS/'recovery_comparison.png',dpi=240)
plt.close(fig)

def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#c3cdd7'));c.setLineWidth(.5)
    c.line(MARGIN,HEIGHT-33,WIDTH-MARGIN,HEIGHT-33)
    c.setFont('Sans',7.5);c.setFillColor(GRAY)
    c.drawString(MARGIN,HEIGHT-25,'GUARANTEES OF ML  /  OBJECTIVES, AXES, AND INTERACTIONS')
    c.drawString(MARGIN,27,'21 November 2026  |  Working derivations and controlled experiments')
    c.drawRightString(WIDTH-MARGIN,27,str(doc.page))

# 1
p('Objectives, axes,<br/>and learnable interactions','title')
p('Progress on all three directions, with a fourth branch for structural validation','subtitle')
p('<b>Research objective.</b> Find a feasible contribution to what makes a representation useful. The current operational question is whether optimized self-supervised objectives preserve simple factor functions, and whether recovering factor coordinates reduces the labels needed to learn interactions.')
p('The strongest emerging project is a chain: prevent nonlinear distortion of factors; identify their remaining rotation using observations; test the resulting savings for sparse interaction readouts. Each link now has a conditional mathematical statement.','callout')
table([
 ['Direction','New result','What remains'],
 ['A. Objective choice','A log-determinant cross-view score has only linear global optimizers in the full-rank Gaussian channel model. Ordinary alignment and even optimal nonlinear prediction can prefer a nonlinear warp.','Quantitative stability near the optimum; finite Gaussian penalties; learned encoders.'],
 ['B. Interaction learning','Explicit logarithmic-versus-linear label separation; 3,300 fitted settings and an exact dense-learner rotation control.','Combine learned axis recovery with held-out interaction tasks.'],
 ['C. Axis recovery','Quadratic residualization plus joint diagonalization substantially improves the same-budget moment estimator.','Test frozen learned JEPA codes and realistic observation anchors.'],
 ['D. Validation','A held-out moment residual bounds mixed interaction energy at a specified Hermite order.','Reliable uncertainty and an adaptive choice of moment orders.'],
],[CW*.18,CW*.51,CW*.31])
h2('Evidence and scope')
p('The proofs concern stated Gaussian models. A uses deterministic quadrature, B fits supervised readouts on constructed frozen features, and C estimates axes from constructed rotated features plus an observed scalar. No JEPA encoder was trained in this round. Static observations and augmented views suffice; factor labels are used only for evaluation.')
p('The log-determinant objective, sparse prediction principle, tensor decomposition, joint diagonalization, and control variates all have substantial prior work. The candidate contribution is the objective distinction, its accessibility consequences, and a tested recovery-to-readout connection. Novelty of that complete contribution remains to be established.','small')

# 2
page();h('A. A global objective guarantee')
p('Let X,Y be jointly Gaussian d-vectors with standard Gaussian marginals and cross-covariance D=diag(rho<sub>1</sub>,...,rho<sub>d</sub>), where every correlation lies strictly between zero and one. Use the same deterministic d-dimensional encoder f on both views, and impose f(X)~N(0,I). Define:')
eq(r'C_f=\mathbb E[f(X)f(Y)^\top],\qquad J(f)=-\frac{1}{2}\log\det(I-C_fC_f^\top)',size=13)
p('<b>Claim, proved under these assumptions.</b> Every global maximizer is f(x)=Qx almost surely for an orthogonal Q. This holds for arbitrary anisotropy among the view correlations. Thus the objective preserves the entire linear factor span; it does not identify individual axes.','callout')
h2('Proof')
p('<b>1. Bound and attainment.</b> Gaussian marginals fix the two marginal entropies. A jointly Gaussian pair maximizes joint entropy at fixed joint covariance, while data processing bounds the mutual information after encoding:')
eq(r'J(f)\leq I(f(X);f(Y))\leq I(X;Y)=-\frac{1}{2}\sum_i\log(1-\rho_i^2)',size=12.8)
p('Every orthogonal linear encoder attains both equalities. Therefore every global optimizer also attains both.')
p('<b>2. No lost input information.</b> Equality in data processing gives Y independent of X conditional on f(X). Hence E[Y|X]=DX is measurable from f(X). Since D is invertible, X is recoverable from f(X) almost surely.')
p('<b>3. Joint Gaussianity.</b> Equality in the entropy bound forces (f(X),f(Y)) to be jointly Gaussian. Its conditional expectation is linear. If T is the Gaussian conditional-expectation operator, then Tf=C<sub>f</sub>f, using symmetry of the same-encoder channel.')
p('<b>4. Polynomial rigidity.</b> T has the normalized Hermite polynomials as eigenfunctions, with strictly positive eigenvalues rho<sup>alpha</sup>. C<sub>f</sub> is symmetric positive definite. After rotating its coordinates, each output is a Gaussian-valued eigenfunction of T. Every positive-eigenvalue eigenspace is finite-dimensional and consists of polynomials: the degree is bounded because rho<sub>max</sub>&lt;1.')
p('<b>5. Linearity.</b> A nonconstant polynomial of a Gaussian vector can have an exactly Gaussian distribution only when its degree is one. One way to see this is that a higher-degree leading term on an open cone produces tails too heavy for a Gaussian. Thus all output coordinates are linear; their standard covariance makes Q orthogonal.')
h2('Meaning and limits')
p('This is an optimized-objective result, without assuming f is invertible beforehand. It excludes the earlier nonlinear Gaussian-preserving bypass, while retaining rotations. It does not cover zero-correlation factors, deterministic views, mismatched dimensions, or arbitrary non-Gaussian channels. It applies to the constrained output, not automatically to an upstream backbone. The complete derivation also extends to separate encoders.')

# 3
page();h('A. The predictor changes the objective')
p('Retain the exact Gaussian-preserving invertible flow generated by v(x)=(-x<sub>1</sub>x<sub>2</sub>, x<sub>1</sub><super>2</super>-1). Let tau be its deformation parameter, and let the view correlations be (0.9,0.1). The table gives the coefficient of tau squared in each maximized score.')
table([
 ['Maximized score','Coefficient','Prefers this warp?'],
 ['Direct alignment: tr(C)','+0.6100','Yes'],
 ['Optimal linear predictor: ||C||<sub>F</sub><super>2</super>','-1.1740','No, at this channel'],
 ['Optimal unrestricted predictor: E||E[f(Y)|f(X)]||<super>2</super>','+0.4903','Yes'],
 ['Full log-determinant cross-view score','-3.6934','No'],
],[CW*.65,CW*.17,CW*.18])
eq(r'R_{\rm primitive,linear}=3\tau^2+o(\tau^2),\qquad R_{\rm product,quadratic}=8\tau^2+o(\tau^2)',size=12.6)
p('All information and exact marginal Gaussianity are preserved. Yet primitive linear readouts and a product quadratic readout become worse. The unrestricted predictor can decode the warped input; at its Bayes optimum its score is sum<sub>i</sub>||Tf<sub>i</sub>||<super>2</super>=sum<sub>i</sub>&lt;f<sub>i</sub>,T<super>2</super>f<sub>i</sub>&gt;. This is the trace problem with correlations squared.')
p('A linear predictor is not a universal remedy either: for correlations (0.99,0.70), the same warp improves its score by 0.19622 tau squared. The reproduction checks both channels. At tau=0.01, the first channel gives coefficients 0.609885, -1.173479, 0.490199, and -3.690871, respectively, close to the analytic limits.')
h2('A quantitative cost of improving alignment')
p('For any centered whitened d-dimensional code, let G be its trace-score gain over the linear baseline, and R<sub>lin</sub> the sum of optimal linear reconstruction errors for the view factors. Hermite expansion gives:')
eq(r'G\leq(\rho_{\max}^2-\rho_{\min})R_{\rm lin}')
p('The nonlinear Hermite components have eigenvalues at most rho<sub>max</sub><super>2</super>. Replacing linear components costs at least rho<sub>min</sub> per unit energy. Therefore any positive gain, when rho<sub>max</sub><super>2</super>&gt;rho<sub>min</sub>, forces a positive linear-access error. This bound needs whitening, not full Gaussianity.')
h2('Closest prior and the precise distinction')
p('Painsky and Tishby [1] study Gaussian-output mutual-information lower bounds. CorInfoMax [2] starts from log-determinant mutual information, but its implemented approximation replaces it with alignment plus marginal covariance log-determinants. With exact standard Gaussian marginals, the latter terms are constant. Our guarantee therefore concerns the full cross-view score, not that approximation.')
p('The Gaussian-constrained trace and log-determinant objectives cannot in general be interchanged: the exact feasible warp above increases one and decreases the other. This distinction deserves attention when using canonical-correlation arguments. The original trace objective\'s unresolved global boundary remains unresolved; changing the objective is a separate branch.','small')

# 4
page();h('A. What a near-optimal guarantee must address')
p('For an invertible Gaussian-preserving f, the log-determinant deficit has an exact interpretation:')
eq(r'I(X;Y)-J(f)=D_{\rm KL}(P_{f(X),f(Y)}\Vert G_{\Sigma_f})',size=13.5)
p('Here G<sub>Sigma</sub> is the Gaussian distribution with the same joint covariance. Mutual information is unchanged by invertible encoding; the difference measures dependence that is no longer expressed by the Gaussian covariance model. Thus the new score penalizes a specific hidden nonlinearity between views.')
h2('A finite penalty that works mathematically')
p('For centered whitened outputs U,V that need not be Gaussian, the entropy identity becomes:')
eq(r'I(U;V)=J(C)+D_{\rm KL}(P_{UV}\Vert G_\Sigma)-D_{\rm KL}(P_U\Vert\gamma)-D_{\rm KL}(P_V\Vert\gamma)',size=11.8)
p('Consequently, maximizing J(C) minus beta times the sum of the two marginal KL divergences, with beta at least one, still has only orthogonal linear optima in the stated Gaussian-channel model. Its value is bounded by I(X;Y); reaching the bound forces zero joint Gaussian divergence and equality in data processing.')
p('This is a population theorem about a KL penalty. A characteristic-function discrepancy such as SIGReg has not been shown here to upper-bound that KL. Small numerical Gaussianity loss therefore does not inherit this result automatically. Nor is KL estimation supplied as a ready practical replacement.','callout')
h2('The most useful next theorem')
eq(r'I(X;Y)-J(f)\leq\epsilon\quad\Longrightarrow\quad\inf_{Q\in O(d)}\mathbb E\Vert f(X)-QX\Vert^2\leq F(\epsilon,\rho,d)',size=12)
p('This implication is the target, not a result of this note. The equality theorem does not supply a rate F. A useful bound must describe what happens as the weakest view correlation approaches zero and distinguish Gaussian marginal error from joint dependence error.')
h2('A clean learned-encoder test')
p('Train matched encoders on static synthetic observations with known independent Gaussian factors and factor-dependent view corruption. Compare direct alignment, optimal or well-fitted predictors, and the full cross-view score under the same marginal constraint. Vary the correlation spectrum. Evaluate primitive linear risk, pair-product quadratic risk, and the gap between low-degree and flexible probes.')
p('The decisive claim is that optimization of the objective itself selects different representations. A result based only on poor predictor training or finite-slice Gaussian tests would not resolve it. To connect cleanly to C, first use an injective observation map with an explicitly controlled additive-plus-quadratic structure.')

# 5
page();h('B. A finite label-complexity separation')
p('Let G~N(0,1), V~N(0,I<sub>p</sub>), and Y=G b<sup>T</sup>V+epsilon, with independent unit Gaussian label noise and p=d-1. Both learners know the first factor G. Aligned axes make b an unknown signed coordinate; an unknown rotation makes b an arbitrary unit vector. Every target has signal variance one.')
eq(r'R(\hat b,b)=\mathbb E[\{G(\hat b-b)^\top V\}^2]=\Vert\hat b-b\Vert^2')
h2('Aligned: an explicit upper bound')
p('Maximum likelihood over the 2p signed unit coordinates obeys:')
eq(r'\mathbb E R\leq\min\{4,\ 4(p-1)q^n+4q_{\rm sign}^n\}',size=13)
eq(r'q=\mathbb E(1+H^2/2)^{-1/2}=0.85988664,\quad q_{\rm sign}=\mathbb E(1+H^2)^{-1/2}=0.78963996',size=11.5)
p('Here H is standard Gaussian. Conditional on the design, a wrong candidate at difference Delta wins with probability at most exp(-||X Delta||<super>2</super>/8). Gaussian integration yields q<sup>n</sup> for a different coordinate and q<sub>sign</sub><sup>n</sup> for the opposite sign. There are 2(p-1) candidates at squared distance two and one at distance four. Summing the weighted probabilities proves the bound. Fixed-error label complexity is O(log d).')
h2('Unknown rotation: an algorithm-independent lower bound')
eq(r'\inf_{\hat f}\sup_{\Vert b\Vert=1}\mathbb E R(\hat f,b)\geq(1-n/p)_+')
p('Give the learner noiseless labels and a uniform-sphere prior on b. For n&lt;p, the design reveals only the projection of b onto its n-dimensional row space. The average unrevealed squared norm is 1-n/p. This is a Bayes lower bound and hence a minimax lower bound; adding noise cannot help. Allowing nonlinear readouts cannot help either, because projection onto the orthonormal feature span {GV<sub>j</sub>} only reduces target error.')
table([
 ['Dimension / labels','Aligned risk at most','Unknown-rotation risk at least'],
 ['64 / 48','0.17691','0.23810'],
 ['128 / 52','0.19652','0.59055'],
 ['1024 / 66','0.19259','0.93548'],
],[CW*.32,CW*.31,CW*.37])
p('These are proved bound evaluations, not fitted curves. The upper bound assumes known unit coefficient magnitude. The lower bound is meaningful for n&lt;p; it is not a claim that the implemented ridge learner is optimal. The logarithmic benefit reflects an available sparsity prior, a well-established principle [3,4].')
p('Unlimited unlabeled Gaussian embeddings do not reveal the missing rotation: their marginal distribution is identical for every Q. Observation-based recovery in C can supply information that these embeddings alone lack. This impossibility changes for non-Gaussian factors, where ICA may identify a basis.','small')

# 6
page();h('B. Fitted readouts and an exact control')
p('We fitted sparse and dense interaction learners at d=16,32,64 and eleven sample sizes from 16 to 512, with 100 independent repetitions per dimension. Each comparison uses exactly the same labels and samples before and after a Haar rotation. Population excess risk is calculated exactly from the fitted coefficient; it excludes irreducible label-noise variance one.')
plot('interaction_label_efficiency/learning_curves.png','Figure 1. Actual fitted predictors; 3,300 settings. Shading is mean +/-1.96 Monte Carlo standard errors over repetitions. The dotted lower bound concerns the unknown-rotation class, not the particular ridge implementation.')
rows=next(r for r in B['rows'] if r['d']==64 and r['n']==48)
tab=[['d=64, n=48','Mean excess MSE','Approx. 95% MC interval']]
for key,label in [('aligned_one_term_ls','Aligned, one-term least squares'),('rotated_one_term_ls','Rotated, same one-term learner'),('dense_cv_ridge','Dense CV ridge, either basis')]:
    r=rows[key];lo,hi=r['mean_95pct_mc_interval'];tab.append([label,f"{r['mean']:.5f}",f'{lo:.5f} to {hi:.5f}'])
table(tab,[CW*.49,CW*.22,CW*.29])
p('One-term least squares selects a coordinate and estimates its amplitude; it is distinct from the known-unit-amplitude estimator in the theorem. Ridge chooses its isotropic penalty through five-fold cross-validation over a fixed grid. No fitting or tuning step uses the true factor coefficient.')
h2('Dense prediction must be unchanged by rotation')
eq(r'\hat b_\lambda(XQ^\top,Y)=Q\hat b_\lambda(X,Y)')
p('Identical folds and a shared isotropic grid also preserve every validation score and the selected penalty. We independently checked both fits in 99 settings: all penalty choices matched, and the largest prediction difference was 1.25e-13. Alignment helps the sparse learner because its prior now fits the target; it does not improve this unchanged dense learner.')
h2('Imperfect recovery still has a quantitative interpretation')
eq(r'R_{\rm one\ term}\leq\eta+\varepsilon^2')
p('If one normalized quadratic coefficient carries at least 1-eta of the target energy, and robust coefficient estimation identifies it with error at most epsilon, this bounds its readout risk. The proof and explicit median-of-means sample counts are in the reproduction notes. A residual rotation of 5, 10, or 15 degrees within the interacting pair gives a one-product approximation floor sin<super>2</super>(2 theta): 0.0302, 0.1170, or 0.2500, respectively.')

# 7
page();h('C. A more reliable observation-moment estimator')
p('Assume a frozen code U=QZ with standard Gaussian factors, and an observed scalar anchor:')
eq(r't=\sum_i g_i(Z_i)+p_2(Z)+\xi,\qquad\deg p_2\leq2,\quad\mathbb E[\xi\mid Z]=0')
p('The anchor can be a projection of a larger observation vector. It is not a factor label. Put lambda<sub>i</sub>=E[g<sub>i</sub>(Z<sub>i</sub>)H<sub>3</sub>(Z<sub>i</sub>)]. Hermite orthogonality gives the tensor and its contractions:')
eq(r'T_3=\mathbb E[t\mathcal H_3(U)]=\sum_i\lambda_iq_i^{\otimes3},\qquad M_v=Q\operatorname{diag}(\lambda_iq_i^\top v)Q^\top',size=12.3)
p('The cubic moment removes every quadratic observation interaction. A single M<sub>v</sub> identifies the axes when its eigenvalues are distinct, but a random contraction can accidentally give a very small eigengap.')
h2('Improvement 1: remove variance from lower-degree terms')
p('Fit a degree-at-most-two regression q(U) to t on one data fold, then estimate the cubic moment with t-q(U) on another. Conditional on the fitted q, E[q(U)H<sub>3</sub>(U)]=0 exactly. Thus subtraction does not change the population tensor. Swap folds and average to reuse the sample budget.')
p('This variant fits a small polynomial observation regression as a control variate. It does not train a neural generative decoder, but it is still an observation-regression step and should be described that way. Polynomial control variates are established [7].')
h2('Improvement 2: use the common eigenvectors of several matrices')
p('For all coordinate contractions M<sub>k</sub>, the joint diagonal profile of factor i is d<sub>i</sub>=lambda<sub>i</sub>q<sub>i</sub>. Its separation from another factor is:')
eq(r'\Vert d_i-d_j\Vert^2=\lambda_i^2+\lambda_j^2')
p('This removes the accidental scalar eigengap of one random projection. Fit an orthogonal basis by minimizing the sum of squared off-diagonal entries of all contractions. Our implementation uses established Jacobi joint diagonalization [6], three data-dependent initializations, and selection by the unlabeled diagonalization objective.')
h2('A conditional perturbation guarantee')
eq(r'\min_\Pi\Vert\hat Q-Q\Pi\Vert_F^2\leq\frac{4(\rho+\eta)^2}{\Delta_J^2}',size=14)
p('Pi is a signed permutation, eta is the stacked Frobenius error of the moment matrices, rho is the attained empirical off-diagonal residual, and Delta<sub>J</sub> is the minimum population profile distance. If a global empirical minimizer is attained, rho&lt;=eta and the bound becomes 16 eta<super>2</super>/Delta<sub>J</sub><super>2</super>. We do not assume the numerical Jacobi solver always finds that global minimum.')

# 8
page();h('C. Why the joint guarantee gives interaction access')
p('Write R=Q<sup>T</sup>Qhat and let F be the population squared off-diagonal residual. With joint profile separation Delta<sub>J</sub>, symmetry and squared orthogonal entries give:')
eq(r'F\geq\frac{\Delta_J^2}{2}\left(d-\sum_{ij}R_{ij}^4\right)')
p('The matrix of squared entries R<sub>ij</sub><super>2</super> is doubly stochastic. Birkhoff decomposition supplies a permutation whose overlap is large enough that:')
eq(r'\min_\Pi\Vert R-\Pi\Vert_F^2\leq2\left(d-\sum_{ij}R_{ij}^4\right)\leq\frac{4F}{\Delta_J^2}')
p('The triangle inequality bounds the population residual by rho+eta. Combining these statements proves the previous page\'s bound. For orthogonal Gaussian codes, Wick\'s formula also gives:')
eq(r'\mathbb E[(\hat Z_i\hat Z_j-Z_iZ_j)^2]\leq2\{\mathbb E(\hat Z_i-Z_i)^2+\mathbb E(\hat Z_j-Z_j)^2\}')
eq(r'\text{mean pair-product MSE}\leq\frac{4}{d}\min_\Pi\Vert\hat Q-Q\Pi\Vert_F^2',size=13)
p('Thus axis error controls one-product readout error, and B then separates the resulting approximation floor from the labels required to find a useful term. Signs and permutation are aligned only for evaluation.')
h2('Scaling beyond all d contractions')
p('If r independent contraction vectors are drawn as N(0,I/r), the profiles are random projections of lambda<sub>i</sub>q<sub>i</sub>. A Johnson-Lindenstrauss bound preserves all d(d-1)/2 profile distances with r=O(epsilon<sub>JL</sub><sup>-2</sup> log(d/delta)). The same deterministic perturbation bound then applies with the projected separation.')
p('This permits storing r matrices instead of a full d-cubed tensor. It is a proved population geometry statement and an implementation direction; the present small-d experiment used all coordinate contractions. Finite-sample errors of those projected moments still need measurement.')
h2('What the assumptions rule out')
p('The code must already be a faithful rotation of Z. Exact marginal Gaussianity alone does not provide that premise, as A demonstrates. The observation anchor must contain enough univariate cubic signal. All lambda<sub>i</sub> nonzero is a sufficient condition; joint profiles actually allow one zero coefficient, because its axis is the remaining orthogonal complement. Two zero coefficients leave an unidentified subspace.')
p('Even a globally invertible monotone mechanism can be cubic-blind. For f(z)=z+beta H<sub>5</sub>(z), 0&lt;beta&lt;1/30, f\'(z)&gt;0 everywhere but Hermite coefficients at orders two through four vanish. Fifth order can recover that signal. No fixed finite stack of orders identifies every smooth monotone mechanism.','callout')

# 9
page();h('C. Same-budget estimator experiments')
p('The completed test directly constructs U=QZ and the observed anchor t. It does not train a JEPA from a scalar observation. The anchor can be embedded in an injective larger observation X=(AZ,t), with dense invertible A. Every factor then affects every linear observation coordinate, while t supplies the nonlinear identifying information.')
eq(r't=\sum_i w_i f_i(Z_i)+\frac{3}{\sqrt{d}}\sum_i Z_iZ_{i+1}',size=14)
p('The cyclic index wraps at d. We use d=4 or 8, N=2,000, 10,000, or 50,000, and 12 random-rotation/data repetitions per setting. Cubic mechanisms are z+beta<sub>i</sub>H<sub>3</sub>(z), beta in [0.12,0.24]. Nonpolynomial mechanisms are z+a<sub>i</sub>sin(2z), a in [0.2,0.4]. Both are strictly increasing. Methods share the exact same samples and use no factor labels for estimation or selection.')
plot('accessibility_followup/recovery_comparison.png','Figure 2. d=8, N=10,000; mean pair-product error after evaluation-only signed-permutation matching. Error bars are one Monte Carlo standard error over 12 repetitions. Both residualization and joint diagonalization contribute.')
table([
 ['Method','Cubic: mean (SE)','Nonpolynomial: mean (SE)'],
 ['Raw, one contraction','0.75396 (0.04834)','1.13971 (0.03455)'],
 ['Raw, joint contractions','0.10317 (0.01669)','0.76447 (0.05411)'],
 ['Residual, one contraction','0.37287 (0.04304)','0.36347 (0.07269)'],
 ['Residual, joint contractions','0.01445 (0.00162)','0.00666 (0.00062)'],
],[CW*.43,CW*.27,CW*.30])
p('A weighted regression control variate was also tested. It was not uniformly better than ordinary residualization, so the simpler ordinary variant remains the default. These are favorable but controlled estimator results; they do not establish the presence of useful anchors or faithful rotations in learned image embeddings.')
p('The closest prior includes score-function tensor methods [5], Interaction Asymmetry [8], and the Jacobian joint-diagonalization baseline already discussed by DSReg [9]. The contribution to investigate is the observation-moment route and its downstream accessibility benefit, not a new tensor-decomposition primitive.','small')

# 10
page();h('C. Robustness helps in a specific regime')
p('A second prespecified ablation asks whether rare extreme anchor errors undermine the otherwise improved estimator. It uses d=8, N=10,000, the nonpolynomial mechanisms, and 12 repetitions with the same data for both methods. Both methods use the same cross-fitted quadratic controls. One estimates residual moments by sample means; the other uses coordinatewise median-of-means with 11 blocks per evaluation fold.')
table([
 ['Additional scalar-anchor noise','Ordinary residual joint','Median-of-means residual joint'],
 ['None','0.00750','0.01283'],
 ['Student t with 3 degrees of freedom','0.05823','0.08620'],
 ['Gaussian spikes: probability 0.0002, scale 250','0.22740','0.02050'],
 ['Gaussian spikes: probability 0.001, scale 100','0.17050','0.02845'],
],[CW*.48,CW*.25,CW*.27])
p('Entries are mean recovered pair-product MSE. The archived results include repetition-level metrics and dispersion. These rows use a separate random seed from the main experiment, so the clean baseline is not numerically identical to Figure 2.')
p('The robust estimator strongly helps under rare large errors and is worse in the clean and Student-t settings at this budget. This is a reason to keep it as a tested option, not to replace sample means universally.','callout')
h2('The guarantee and the implementation are different')
p('For a coordinate of the residual moment with bounded variance, Chebyshev controls a block mean. A majority vote across independent blocks then gives an exponential-confidence bound for the median. A union bound handles all tensor coordinates, and Frobenius aggregation converts this into the eta in the axis theorem.')
p('The conservative simultaneous confidence guarantee may require more than the 11 blocks used in this practical ablation. The implementation is not presented as satisfying that numerical guarantee at every confidence level. It also needs appropriate finite mixed moments; finite variance of the anchor alone is insufficient because the estimator multiplies it by cubic features.')
h2('Do not confuse robustness with unbiasedness')
p('A sample mean of an independently controlled moment is unbiased. A median-of-means estimator is generally biased at finite sample size. The next section\'s independent-block inner-product identity therefore uses unbiased sample means and independent preprocessing. Substituting a robust nonlinear estimator into that identity would require a separate analysis.')
p('This branch provides a concrete robustness question for future learned-code tests: whether the useful observation anchor has rare errors severe enough to justify a robust estimator, and whether a label-free selection rule can make that choice reliably.')

# 11
page();h('D. Test structure without claiming too much')
p('Fit a candidate orthogonal basis R on training data. On held-out observations, measure whether its cubic moment contractions are jointly diagonal. This becomes an interpretable diagnostic even without assuming an underlying additive factor model.')
eq(r'D_3(R)=\mathbb E_v\Vert\operatorname{offdiag}(R^\top M_vR)\Vert_F^2,\qquad v\sim\mathcal N(0,I)',size=12.5)
p('For any standard Gaussian U, let E<sub>3</sub>(R) be the squared L2 energy in mixed cubic terms of E[t|U], expressed in basis R. The tensor Hermite isometry and symmetry give:')
eq(r'D_3(R)/6\leq E_3(R)\leq D_3(R)/4')
p('To verify this, write the rotated tensor as S. Its full mixed energy is (||S||<sub>F</sub><super>2</super>-sum S<sub>iii</sub><super>2</super>)/6. D<sub>3</sub> sums entries with the first two indices unequal. Two thirds of the permutations of a two-equal-index term contribute; every permutation of a three-distinct-index term contributes.')
h2('Remove noise bias with independent evaluation blocks')
p('The squared residual of one estimated moment is positively biased by estimation noise. Instead take the inner product of unbiased sample-mean residuals from two independent blocks, using the same frozen basis and contractions. Fit preprocessing and controls independently of these blocks. Its expectation is the population squared residual. A finite estimate can be negative; report uncertainty rather than treating it as negative interaction energy.')
table([
 ['d=3, 300 repetitions','True cubic score','Independent-product mean (SE)','One-block squared mean'],
 ['Additive + quadratic','0','-0.00025 (0.00086)','0.04052'],
 ['Added mixed cubic','2.16','2.19232 (0.01714)','2.27415'],
 ['Added quartic interaction','0','0.00649 (0.03068)','0.87704'],
],[CW*.34,CW*.16,CW*.30,CW*.20])
p('Each independent block contains 4,000 examples. These are diagnostic simulations, not evidence that any learned representation satisfies the model.')
h2('The deliberate failure case')
eq(r't(U)=\sum_i\lambda_iH_3(U_i)/6+\gamma U_1U_2+\epsilon H_2(U_1)H_2(U_2)/2',size=12.4)
p('For any epsilon, the identity basis has zero mixed cubic energy, while its mixed quartic energy is epsilon squared. A cubic test cannot certify the whole observation model. For general order k, independent Gaussian contractions of the last k-2 slots give D<sub>k</sub>/k! &lt;= E<sub>k</sub> &lt;= D<sub>k</sub>/(2(k-1)!). The independent contractions and fixed evaluation basis matter.')
p('Use this as a frozen-code diagnostic, not an encoder objective: a learnable encoder could remove the measured moment or move structure to higher orders. Algebraic conditions for orthogonal tensor decompositions are established [10]; the useful extension is an explicit interpretation and an honest finite-order validation procedure.','small')

# 12
page();h('A feasible research path and prior boundaries')
h2('One connected experiment')
p('<b>Start with controlled static observations.</b> Generate independent Gaussian factors and an injective renderer g(z)=(Az,t(z)) with the required additive-plus-quadratic anchor and no anchor noise. Apply Gaussian corruption in latent coordinates before rendering. Clean and augmented latents share the Gaussian marginal. Learn a representation with matched dimension. This makes A, B, and C compatible; ordinary image-space augmentations are not automatically covered.')
p('<b>Compare objective and recovery separately.</b> Fit alignment-plus-Gaussianity and the full cross-view score; freeze each encoder. Then compare no recovery, DSReg where applicable, raw moment recovery, and residualized joint moment recovery. A pure rotation must leave the dense-control predictor unchanged.')
p('<b>Draw fresh interaction labels after pretraining.</b> Evaluate primitive linear error, quadratic interaction error, coefficient concentration, and labels-to-error for sparse versus dense probes. For unknown interaction pairs, use the full quadratic-dictionary extension of B; its sharp finite constants assumed a known first factor. Use held-out observations for diagnostics. Unseen factor combinations require a separate extrapolation test.')
h2('Three concrete claims to try to falsify')
p('1. Under anisotropic views, a better-optimized alignment/predictor objective can have worse low-degree factor access; the full score avoids it in the controlled model.<br/>2. Observation-based axis recovery improves the labels needed for sparse interaction readouts, with dense rotation controls behaving as predicted.<br/>3. Held-out moment diagnostics predict the regime in which the recovery method succeeds, and expose deliberate higher-order failures.')
p('If the full score does not improve access after fair optimization, or C only helps oracle rotations and fails learned embeddings, that materially weakens the proposed project. These failures would still locate the missing assumption instead of being dismissed as generic optimization difficulty.')
h2('Selected primary references')
refs=[
 ('1. Painsky and Tishby (2017). Gaussian Lower Bound for the Information Bottleneck Limit.','https://arxiv.org/abs/1711.02421'),
 ('2. Ozsoy et al. (NeurIPS 2022). Self-Supervised Learning with an Information Maximization Criterion.','https://arxiv.org/abs/2209.07999'),
 ('3. Lachapelle et al. (ICML 2023). Synergies between Disentanglement and Sparsity.','https://proceedings.mlr.press/v202/lachapelle23a.html'),
 ('4. Yang, Shen and Sanghavi (NeurIPS 2019). Interaction Hard Thresholding.','https://proceedings.neurips.cc/paper/2019/hash/3c7417b8df0daf23f39f445e740c7a43-Abstract.html'),
 ('5. Janzamin, Sedghi and Anandkumar (2015). Beating the Perils of Non-Convexity: Guaranteed Training of Neural Networks using Tensor Methods.','https://arxiv.org/abs/1506.08473'),
 ('6. Cardoso and Souloumiac (1996). Jacobi Angles for Simultaneous Diagonalization.','https://doi.org/10.1137/S0895479893259546'),
 ('7. Fox and Okten (2021). Polynomial Chaos as a Control Variate Method.','https://doi.org/10.1137/20M1336515'),
 ('8. Interaction Asymmetry: A General Principle for Learning Composable Abstractions.','https://arxiv.org/abs/2411.07784'),
 ('9. Zheng et al. (2026). DSReg: Provably Recovering Individual World Latents without Reconstruction.','https://arxiv.org/abs/2610.09457'),
 ('10. Robeva (2016). Orthogonal Decomposition of Symmetric Tensors.','https://arxiv.org/abs/1409.6685'),
 ('11. When Does LeJEPA Learn a World Model?','https://arxiv.org/abs/2605.26379'),
]
for label,url in refs:p(label+' <link href="'+url+'" color="#2d6ca2">Source</link>.','small')
p('The companion archive contains the full derivation notes, exact settings, scripts, saved results, and figure-building code. Numerical evidence is labeled by experiment type throughout. The proposals are research candidates; the literature audit does not certify novelty.','small')

out=ROOT/'output/pdf/jepa_objectives_axes_and_interactions.pdf'
doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=MARGIN,leftMargin=MARGIN,
    topMargin=49,bottomMargin=47,title='Objectives, axes, and learnable interactions',
    author='Guarantees of ML - working research note')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
