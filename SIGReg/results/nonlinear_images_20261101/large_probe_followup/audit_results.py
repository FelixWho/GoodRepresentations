"""Read-only audit of saved follow-up provenance, metrics and model selection."""

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_text())


def check_metrics(metrics):
    values = np.asarray(metrics['mse_per_factor'])
    assert values.shape == (32,) and np.isfinite(values).all()
    assert (values >= 0).all()
    for key, subset in [('mse_all', values), ('mse_strong', values[:16]),
                        ('mse_weak', values[16:])]:
        np.testing.assert_allclose(metrics[key], subset.mean(), rtol=1e-13, atol=1e-13)


def main():
    original = read('plan.json')
    extension = read('extension_plan.json')
    transfer = read('transfer_plan.json')
    for plan in [extension, transfer]:
        assert plan['original_plan_sha256'] == digest(HERE / 'plan.json')
    assert transfer['extension_plan_sha256'] == digest(HERE / 'extension_plan.json')
    for filename, expected in original['source_hashes'].items():
        assert digest(ROOT / 'SIGReg' / filename) == expected, filename
        assert digest(HERE / 'sources' / filename) == expected, filename
    for name, plan in [('run_warm_extension.py', extension),
                       ('transfer_view_decoder.py', transfer)]:
        assert digest(HERE / name) == plan['source_sha256'], name
        assert digest(HERE / 'sources' / name) == plan['source_sha256'], name
    checked_inputs = {}
    for mapping in [original['checkpoints'], extension['checkpoints'], transfer['inputs']]:
        for path, expected in mapping.items():
            assert digest(ROOT / path) == expected, path
            checked_inputs[path] = expected
    assert read('transfer_results.json') == read('transfer_results_before_report_fix.json')
    config_fields = ['d', 'rho_strong', 'rho_weak', 'layout_seed', 'swap_layout']
    shared_config = None
    count = 0
    selections = []
    for method in transfer['methods']:
        for seed in original['seeds']:
            run = read(f'{method}_seed{seed}/result.json')
            assert run['method'] == method and run['seed'] == seed
            current_config = {key: run['config'][key] for key in config_fields}
            if shared_config is None:
                shared_config = current_config
            assert current_config == shared_config
            for target in original['targets']:
                for probe in ['ridge_raw', 'ridge_whitened', 'mlp_whitened']:
                    result = run['probes'][target][probe]
                    for split in ['validation', 'test']:
                        check_metrics(result[split])
                    if probe == 'mlp_whitened':
                        best = min(result['history'], key=lambda row: row['validation_mse'])
                        assert result['selected_epoch'] == best['epoch']
                        assert result['best_validation_mse'] == best['validation_mse']
                        selections.append(dict(method=method, seed=seed, target=target,
                                               epoch=best['epoch']))
                    else:
                        assert set(result['selected_alpha']) <= set(original['ridge_alphas'])
                    count += 1
    transferred = read('transfer_results.json')['runs']
    assert len(transferred) == 12
    for row in transferred:
        for key in ['test', 'x_decoder_test', 'direct_shared_decoder_test']:
            check_metrics(row[key])
        saved = read(f"{row['method']}_seed{row['seed']}/result.json")
        assert row['x_decoder_test'] == saved['probes']['view']['mlp_whitened']['test']
    audit = dict(status='passed', script_sha256=digest(Path(__file__)),
        inputs_verified=len(checked_inputs), frozen_encoders=12,
        probe_fits_verified=count, transferred_decoders_verified=len(transferred),
        shared_data_generating_config=shared_config,
        main_and_extension_plan_hashes_unchanged=True,
        frozen_source_and_snapshot_hashes_match=True,
        saved_mlp_selection_uses_minimum_validation_mse=True,
        all_group_mse_values_reconstruct_from_per_factor_mse=True,
        transferred_x_mse_reconstructs_original_saved_mse=True,
        report_only_escaping_fix_exactly_preserved_numerical_results=True,
        mlp_selected_epochs=selections)
    (HERE / 'validation_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Passed: {len(checked_inputs)} input hashes, 12 CNNs, {count} probes, 12 transfers.')


if __name__ == '__main__':
    main()
