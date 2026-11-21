"""Finite-sample interaction readout experiment with an exact rotation null.

No JEPA or representation recovery is trained here.  U1 is a known first
factor; the other p=d-1 factors are either aligned or orthogonally rotated.
All learners see the same labels and paired rotated design matrices.
Ground truth coefficients are used only to generate labels and evaluate the
EXACT population excess MSE, ||b_hat-b||^2.  Regularization is chosen by CV.
"""
from pathlib import Path
import json
import math
import platform
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent


def one_term_ls(x, y):
    xx = np.sum(x*x, axis=0)
    xy = x.T @ y
    j = int(np.argmax(xy*xy / xx))
    coef = np.zeros(x.shape[1])
    coef[j] = xy[j] / xx[j]
    return coef, j


def signed_dictionary_ml(x, y):
    xy = x.T @ y
    score = np.sum(x*x, axis=0) - 2*np.abs(xy)
    j = int(np.argmin(score))
    coef = np.zeros(x.shape[1])
    coef[j] = 1 if xy[j] >= 0 else -1
    return coef, j


def ridge_many(x, y, lambdas):
    n = len(y)
    gram = x.T @ x / n
    vals, vecs = eigh(gram, check_finite=False)
    vals = np.maximum(vals, 0)
    rotated_xy = vecs.T @ (x.T @ y / n)
    return vecs @ (rotated_xy[:, None] / (vals[:, None] + lambdas[None, :]))


def cv_ridge(x, y, fold_assignment):
    # Entire grid is specified before seeing data.  It uses neither b nor Q.
    n, p = x.shape
    lambdas = (p/n) * np.array([.01, .03, .1, .3, 1., 3., 10., 30.])
    squared_error = np.zeros(len(lambdas))
    for fold in range(5):
        valid = fold_assignment == fold
        train = ~valid
        coefs = ridge_many(x[train], y[train], lambdas)
        residuals = x[valid] @ coefs - y[valid, None]
        squared_error += np.sum(residuals*residuals, axis=0)
    selected = int(np.argmin(squared_error))
    coef = ridge_many(x, y, lambdas[selected:selected+1])[:, 0]
    return coef, float(lambdas[selected])


def summary(x):
    x = np.asarray(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / np.sqrt(len(x))
    return {'mean':mean, 'standard_error':float(se),
            'standard_deviation':sd,
            'mean_95pct_mc_interval':[float(mean-1.96*se),float(mean+1.96*se)],
            'median':float(np.median(x)), 'p90':float(np.quantile(x,.9))}


def theoretical_bounds():
    # Unit Gaussian observation noise, b in the signed coordinate dictionary.
    # q is the integrated pairwise testing bound for different coordinates;
    # q_sign is the corresponding bound for the opposite sign on one axis.
    def integrate(a):
        return quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)/np.sqrt(1+a*z*z),
                    -np.inf, np.inf, epsabs=1e-12)
    qvalue, qerror = integrate(.5)
    qsign, qsign_error = integrate(1.)
    return {'ml_bound_q':float(qvalue),
            'ml_bound_q_sign':float(qsign),
            'quadrature_error_estimate':float(qerror),
            'q_sign_quadrature_error_estimate':float(qsign_error),
            'ml_bound_examples':[{'d':d,'delta':.1,
               'sufficient_n_for_selection_probability':int(np.ceil(np.log((2*d-3)/.1)/(-np.log(qvalue))))}
                for d in [16,32,64,128,1024]],
            'finite_risk_separations':[{
                'd':d, 'n':n,
                'aligned_signed_dictionary_expected_risk_upper':float(4*(d-2)*qvalue**n+4*qsign**n),
                'unknown_rotation_bayes_and_minimax_risk_lower':float(max(0.,1-n/(d-1)))}
                for d,n in [(64,48),(128,52),(1024,66)]],
            'approximate_axis_bridge':{
                'description':'Evaluation-only exact residual rotation inside the interacting pair; not trained axis recovery',
                'rows':[{'residual_angle_degrees':theta,
                         'best_one_product_risk':float(np.sin(2*np.deg2rad(theta))**2),
                         'each_recovered_axis_mse':float(2*(1-np.cos(np.deg2rad(theta)))),
                         'dense_quadratic_approximation_risk':0.}
                        for theta in [5,10,15]]}}


def main():
    rng = np.random.default_rng(2026112102)
    dimensions = [16, 32, 64]
    sample_sizes = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    repetitions = 100
    metric_names = ['aligned_one_term_ls','rotated_one_term_ls',
                    'aligned_signed_dictionary_ml','rotated_signed_dictionary_ml',
                    'dense_cv_ridge', 'rotated_oracle_one_term_floor',
                    'aligned_ls_selected_correct_coordinate',
                    'aligned_ml_selected_correct_signed_coordinate']
    records = {(d,n):{name:[] for name in metric_names} for d in dimensions for n in sample_sizes}
    null_checks = []
    for d in dimensions:
        p = d-1
        for rep in range(repetitions):
            q, r = np.linalg.qr(rng.standard_normal((p,p)))
            q = q * np.sign(np.diag(r))[None, :]
            jtrue = int(rng.integers(p)); sign = int(rng.choice([-1,1]))
            b = np.zeros(p); b[jtrue] = sign
            b_rot = q @ b
            u1 = rng.standard_normal(max(sample_sizes))
            v = rng.standard_normal((max(sample_sizes),p))
            x_all = u1[:,None] * v
            x_rot_all = x_all @ q.T
            y_all = x_all @ b + rng.standard_normal(max(sample_sizes))
            for n in sample_sizes:
                x=x_all[:n]; xr=x_rot_all[:n]; y=y_all[:n]
                fold_assignment=np.empty(n,dtype=int)
                fold_assignment[rng.permutation(n)] = np.arange(n)%5
                sparse,j = one_term_ls(x,y)
                sparse_rot,_ = one_term_ls(xr,y)
                ml,_ = signed_dictionary_ml(x,y)
                ml_rot,_ = signed_dictionary_ml(xr,y)
                dense, chosen_lambda = cv_ridge(x,y,fold_assignment)
                rec=records[(d,n)]
                rec['aligned_one_term_ls'].append(float(np.sum((sparse-b)**2)))
                rec['rotated_one_term_ls'].append(float(np.sum((sparse_rot-b_rot)**2)))
                rec['aligned_signed_dictionary_ml'].append(float(np.sum((ml-b)**2)))
                rec['rotated_signed_dictionary_ml'].append(float(np.sum((ml_rot-b_rot)**2)))
                rec['dense_cv_ridge'].append(float(np.sum((dense-b)**2)))
                rec['rotated_oracle_one_term_floor'].append(float(1-np.max(b_rot*b_rot)))
                rec['aligned_ls_selected_correct_coordinate'].append(float(j==jtrue))
                rec['aligned_ml_selected_correct_signed_coordinate'].append(float(np.array_equal(ml,b)))
                # Fit the rotated dense learner independently on selected trials.
                # It must give Q b_hat with identical selected lambda/predictions.
                if rep < 3:
                    dense_rot, rotated_lambda = cv_ridge(xr,y,fold_assignment)
                    null_checks.append({'d':d,'n':n,'rep':rep,
                        'coefficient_equivariance_error':float(np.linalg.norm(dense_rot-q@dense)),
                        'training_prediction_max_difference':float(np.max(np.abs(xr@dense_rot-x@dense))),
                        'risk_difference':float(abs(np.sum((dense_rot-b_rot)**2)-np.sum((dense-b)**2))),
                        'same_lambda':bool(rotated_lambda==chosen_lambda)})
        print('completed dimension',d,flush=True)

    rows=[]
    for d in dimensions:
        for n in sample_sizes:
            rows.append({'d':d,'n':n,'minimax_lower_bound':max(0.,1-n/(d-1)),
                         **{name:summary(values) for name,values in records[(d,n)].items()}})
    bounds = theoretical_bounds()
    result={'description':'Fitted sparse and ridge interaction readouts; no JEPA training.',
            'seed':2026112102,'dimensions':dimensions,'sample_sizes':sample_sizes,
            'repetitions':repetitions,'label_noise_variance':1.,
            'risk':'exact population excess prediction MSE, excluding irreducible label noise',
            'known_first_factor':True,
            'ridge':'five-fold CV, fixed isotropic lambda grid; same folds after rotation',
            'environment':{'python':platform.python_version(),'numpy':np.__version__,
                           'scipy':scipy.__version__,'matplotlib':matplotlib.__version__},
            'dispersion':'100 independent repetitions per curve point; mean ± 1.96 Monte Carlo SE is approximate; sample sizes are nested within a repetition',
            **bounds,
            'rows':rows,
            'equivariance_check':{
              'fits_compared':len(null_checks),
              'max_coefficient_error':max(v['coefficient_equivariance_error'] for v in null_checks),
              'max_prediction_difference':max(v['training_prediction_max_difference'] for v in null_checks),
              'max_risk_difference':max(v['risk_difference'] for v in null_checks),
              'all_lambda_choices_equal':all(v['same_lambda'] for v in null_checks)}}
    assert result['equivariance_check']['max_prediction_difference'] < 1e-8
    assert result['equivariance_check']['all_lambda_choices_equal']
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(11,3.3),constrained_layout=True)
    specs=[('aligned_one_term_ls','Aligned: one-term LS','#216c59'),
           ('rotated_one_term_ls','Rotated: one-term LS','#b4533d'),
           ('dense_cv_ridge','Dense CV ridge (both)','#3d65a3')]
    for ax,d in zip(axes,dimensions):
        dr=[r for r in rows if r['d']==d]
        nn=np.array([r['n'] for r in dr])
        for name,label,color in specs:
            mm=np.array([r[name]['mean'] for r in dr])
            se=np.array([r[name]['standard_error'] for r in dr])
            ax.plot(nn,mm,'o-',ms=3,label=label,color=color)
            ax.fill_between(nn,np.maximum(1e-5,mm-1.96*se),mm+1.96*se,color=color,alpha=.13)
        ax.plot(nn,[r['minimax_lower_bound'] for r in dr],':',color='#777777',label='Rotated-class lower bound')
        ax.set(xscale='log',yscale='log',xlabel='Labeled examples',ylabel='Excess prediction MSE',
               title=f'd={d}; known first factor',ylim=(.001,3))
    axes[0].legend(fontsize=7,frameon=False)
    fig.savefig(OUT/'learning_curves.png',dpi=200)
    plt.close(fig)
    selected=[r for r in rows if r['d']==64 and r['n'] in [16,32,64,128,256,512]]
    print(json.dumps({'q':bounds['ml_bound_q'],'bound_examples':result['ml_bound_examples'],
                     'null':result['equivariance_check'],
                     'd64_summary':[{k:v for k,v in r.items() if k in ['n','aligned_one_term_ls','rotated_one_term_ls','dense_cv_ridge','aligned_signed_dictionary_ml','aligned_ml_selected_correct_signed_coordinate']} for r in selected]},indent=2))


if __name__=='__main__':
    # Small matrix eigendecompositions run faster without BLAS oversubscription.
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1): main()
    except ImportError:
        main()
