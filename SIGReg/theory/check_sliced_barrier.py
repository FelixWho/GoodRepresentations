"""Check the sliced-logdet identities; this does not train any encoder."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma


def check_case(d, rank, width, count=8192, seed=20261102):
    rng = np.random.default_rng(seed)
    gaussian = rng.normal(size=(count, d, width))
    frames, _ = np.linalg.qr(gaussian, mode="reduced")
    h = np.einsum("nri,nrj->nij", frames[:, :rank], frames[:, :rank])
    eigenvalues = np.linalg.eigvalsh(h)
    logdet = np.log(eigenvalues).sum(axis=1)
    inverse_trace = (1 / eigenvalues - 1).sum(axis=1)
    index = np.arange(1, width + 1)
    exact_logdet = float(np.sum(digamma((rank-index+1)/2)
                               - digamma((d-index+1)/2)))
    exact_inverse = width * (d-rank) / (rank-width-1)

    def comparison(samples, exact):
        mean = float(samples.mean())
        se = float(samples.std(ddof=1) / count**.5)
        standardized = (mean-exact) / se
        assert abs(standardized) < 6, (mean, exact, se)
        return dict(exact=exact, monte_carlo_mean=mean,
                    monte_carlo_standard_error=se,
                    difference_in_standard_errors=standardized)

    alpha, cg, cb, beta = rank/d, .2, .4, 1/19
    strong_boundary = beta / (alpha*(2*cg+beta))

    def loss_and_gradient(scales):
        sg, sb = scales
        projected = sg*eigenvalues + sb*(1-eigenvalues)
        if np.any(projected <= 0):
            return np.inf, np.asarray([0., 0.])
        loss = (alpha*(cg+beta/2)*sg
                + (1-alpha)*(cb+beta/2)*sb - beta/2
                - beta/2*np.log(projected).mean())
        gradient = np.asarray([
            alpha*(cg+beta/2) - beta/2*np.mean(eigenvalues/projected),
            (1-alpha)*(cb+beta/2) - beta/2*np.mean((1-eigenvalues)/projected),
        ])
        return loss, gradient

    optimized = minimize(loss_and_gradient, [.2, .1], jac=True,
                         method="L-BFGS-B", bounds=[(1e-12, None), (0, None)],
                         options=dict(ftol=1e-14, gtol=1e-10, maxiter=1000))
    assert optimized.success, optimized.message
    predicted_collapse = rank*(cb-cg) >= (width+1)*(cb+beta/2)
    if predicted_collapse:
        assert optimized.x[1] < 1e-9, optimized.x
        assert abs(optimized.x[0]-strong_boundary) < 1e-6, optimized.x
    else:
        assert optimized.x[1] > 1e-5, optimized.x
    return dict(d=d, rank=rank, width=width, frames=count, seed=seed,
                logdet=comparison(logdet, exact_logdet),
                inverse_trace=comparison(inverse_trace, exact_inverse),
                population_collapse_condition=predicted_collapse,
                monte_carlo_two_scale_optimizer=optimized.x.tolist(),
                boundary_strong_scale=strong_boundary,
                optimizer_message=str(optimized.message))


def main():
    cases = [check_case(32, 16, 3), check_case(32, 16, 8)]
    exact_examples = []
    for d, rank, width, cg, cb in [(4096, 2048, 128, .2, .4),
                                 (384, 192, 128, .05, .45)]:
        beta = 1/19
        index = np.arange(1, width+1)
        correction = np.sum(digamma((rank-index+1)/2)
                            - digamma((d-index+1)/2))
        penalty = -.5*(np.log(d/rank) + correction/width)
        exact_examples.append(dict(
            d=d, rank=rank, width=width, cg=cg, cb=cb, beta=beta,
            condition_left=rank*(cb-cg),
            condition_right=(width+1)*(cb+beta/2),
            strong_variance=beta/((rank/d)*(2*cg+beta)),
            trace_preserving_collapsed_penalty=float(penalty)))
    result = dict(
        purpose="Independent Monte Carlo checks of analytic identities; no encoder training",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases, exact_examples=exact_examples,
        note="The global theorem is proved analytically; numerical optimizer uses sampled frames only.")
    destination = Path(__file__).with_name("sliced_barrier_check.json")
    destination.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
