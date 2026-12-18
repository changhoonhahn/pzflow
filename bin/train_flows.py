#!/usr/bin/env python3
'''Train notebook-consistent broadband and bootstrapped flows with Optuna.'''
import argparse
import copy
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext, redirect_stdout
import hashlib
import json
import sqlite3
from pathlib import Path
import sys
import time

import numpy as np
import torch
from nflows.flows.base import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms.base import CompositeTransform
from nflows.transforms.autoregressive import MaskedPiecewiseRationalQuadraticAutoregressiveTransform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from pzflow.utils import PDFSampler, coverage


DEFAULT_PARAMS = dict(
    n_transforms=2, hidden_features=64, num_bins=16, num_blocks=2,
    lr=8e-4, weight_decay=1e-5, batch_size=512,
)


def make_flow(context_features=12, n_transforms=2, hidden_features=64, num_bins=16, num_blocks=2):
    # Two conditional spline transforms map redshift to a standard normal.
    # The context comprises six broadband flux features and six error features.
    transforms = [
        MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
            features=1,
            hidden_features=hidden_features,
            context_features=context_features,
            num_bins=num_bins,
            tails='linear',
            tail_bound=5.0,
            num_blocks=num_blocks,
            dropout_probability=0.0,
            use_batch_norm=False,
        )
        for _ in range(n_transforms)
    ]
    return Flow(CompositeTransform(transforms), StandardNormal([1]))


def z_to_t(z):
    # Map the finite COSMOS support (0, 10) to the real line with a scaled logit.
    # Clipping avoids divergent logits at the grid endpoints.
    z = torch.clamp(z, 1e-5, 10 - 1e-5)
    return (torch.log(z / (10 - z)) + 2.2) / 1.1


def t_to_z(t):
    # Invert the redshift logit to return predictions in physical redshift units.
    return 10 * torch.sigmoid(t * 1.1 - 2.2)


def raw_features(flux, err, bands='ugrizy'):
    # Asinh magnitudes remain defined for negative fluxes and nondetections.
    # Log errors let the flow distinguish measurements with different precision.
    band_index = ['ugrizy'.index(b) for b in bands]
    flux, err = flux[:, band_index], err[:, band_index]
    soft = 0.02  # microJy; fixed and independent of labels
    lupt = 23.9 - (2.5 / np.log(10)) * (np.arcsinh(flux / (2 * soft)) + np.log(soft))
    return np.c_[lupt, np.log(np.maximum(err, 1e-7) / soft)].astype(np.float32)


def context(flux, err, mean, scale, bands='ugrizy'):
    # Apply training-only feature scaling; clipping limits extreme input values.
    return torch.from_numpy(
        np.clip((raw_features(flux, err, bands) - mean) / scale, -12, 12).astype(np.float32)
    )


@torch.no_grad()
def log_prob_z(model, z, ctx):
    z = torch.as_tensor(z, dtype=torch.float32).reshape(-1, 1)
    w = z_to_t(z)
    # The flow density is in transformed t; add log|dt/dz| to obtain p(z | x).
    jac = np.log(10) - torch.log(z) - torch.log(10 - z) - np.log(1.1)
    return model.log_prob(w, context=ctx) + jac[:, 0]


@torch.no_grad()
def posterior_summary(model, ctx, zspec):
    # Invert standard-normal quantiles rather than estimate intervals from samples.
    probs = torch.tensor([0.025, 0.16, 0.5, 0.84, 0.975])
    noise = torch.distributions.Normal(0.0, 1.0).icdf(probs)
    quant = []
    pit = []
    nll = []
    for start in range(0, len(ctx), 512):
        x = ctx[start : start + 512]
        n = len(x)
        q, _ = model._transform.inverse(
            noise.repeat(n).reshape(-1, 1), context=x.repeat_interleave(5, dim=0)
        )
        quant.append(t_to_z(q).reshape(n, 5).numpy())
        z = torch.tensor(zspec[start : start + 512], dtype=torch.float32).reshape(-1, 1)
        # The base-normal CDF gives the posterior rank (PIT) of the true spec-z.
        u, _ = model._transform(z_to_t(z), context=x)
        pit.append((0.5 * (1 + torch.erf(u[:, 0] / np.sqrt(2)))).numpy())
        nll.append((-log_prob_z(model, z, x)).numpy())
    return np.concatenate(quant), np.concatenate(pit), np.concatenate(nll)


def train_cosmos_pdf(data, sampler, mean, scale, args):
    '''Train on all training galaxies, averaging over their COSMOS posterior labels.

    The sampler draws from the full PDFs during optimization. Four cached draws
    per validation galaxy fix the validation objective without using any spec-z.
    Returns the best-checkpoint flow and its training summary.
    '''
    train = np.flatnonzero(data['split'] == 0)
    valid = np.flatnonzero(data['split'] == 1)
    if not len(train) or not len(valid):
        raise ValueError('Empty COSMOS-PDF training or validation sample')

    rng = np.random.default_rng(getattr(args, 'validation_seed', args.seed))
    vi = rng.choice(valid, min(len(valid), 4096), replace=False)
    # Match four labels per galaxy to four copies of its fixed validation context.
    vy = data['z_draws'][vi, :4].reshape(-1)
    vi = np.repeat(vi, 4)
    if hasattr(args, 'validation_seed'):
        rng = np.random.default_rng(args.seed)
    return _fit_flow(
        'bootstrapped', data, train, valid, vi, vy, sampler.draw, rng, mean, scale, args
    )


def train_specz(data, mean, scale, args):
    '''Train on the secure-spec subset using one observed redshift per galaxy.

    Uses the same spatial partitions and broadband preprocessing as the COSMOS
    model. No PDF sampler or cached posterior draws are required by this function.
    Returns the best-checkpoint flow and its training summary.
    '''
    has_specz = np.isfinite(data['zspec'])
    train = np.flatnonzero((data['split'] == 0) & has_specz)
    valid = np.flatnonzero((data['split'] == 1) & has_specz)
    if not len(train) or not len(valid):
        raise ValueError('Empty spec-z training or validation sample')

    rng = np.random.default_rng(getattr(args, 'validation_seed', args.seed))
    vi = rng.choice(valid, min(len(valid), 4096), replace=False)
    vy = data['zspec'][vi].astype(np.float32)
    if hasattr(args, 'validation_seed'):
        rng = np.random.default_rng(args.seed)

    def specz_labels(indices, rng):
        # Match the sampler's interface, but keep observed redshifts fixed.
        # Do not consume random draws here: only the photometry is augmented.
        return data['zspec'][indices].astype(np.float32)

    return _fit_flow('specz', data, train, valid, vi, vy, specz_labels, rng, mean, scale, args)


def _fit_flow(name, data, train, valid, vi, vy, draw_labels, rng, mean, scale, args):
    '''Optimize either label source with identical flow and early-stopping settings.'''
    flux, err, extra = data['native_flux'], data['fluxerr'], data['sigma_added']
    epochs, max_steps = args.epochs, args.max_steps
    bands = getattr(args, 'bands', 'ugrizy')
    params = getattr(args, 'flow_params', {})
    architecture = {
        key: params[key]
        for key in ['n_transforms', 'hidden_features', 'num_bins', 'num_blocks'] if key in params
    }
    batch_size = params.get('batch_size', 512)
    train_order = train.copy()

    # initialize the conditional flow
    torch.manual_seed(args.seed)
    model = make_flow(context_features=2 * len(bands), **architecture)
    opt = torch.optim.AdamW(
        model.parameters(), lr=params.get('lr', 8e-4), weight_decay=params.get('weight_decay', 1e-5)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)

    # Each public trainer supplies fixed validation labels and their row indices.
    # Neither validation objective uses the held-out test set.
    vf = data['flux'][vi]
    vx = context(vf, err[vi], mean, scale, bands)
    vt = z_to_t(torch.from_numpy(vy[:, None]))

    # Train with fresh photometric noise and the selected trainer's label source.
    best = float('inf')
    stopping_best = float('inf')
    best_state = None
    bad = 0
    step = 0
    history = []
    start = time.monotonic()
    for epoch in range(epochs):
        model.train()
        rng.shuffle(train_order)
        losses = []
        for pos in range(0, len(train), batch_size):
            idx = train_order[pos : pos + batch_size]
            # Start from native fluxes, adding only the missing LSST-like variance.
            # The COSMOS trainer resamples PDFs; the spec-z trainer keeps labels fixed.
            xflux = flux[idx] + rng.normal(size=(len(idx), 6)).astype(np.float32) * extra[idx]
            x = context(xflux, err[idx], mean, scale, bands)
            z = draw_labels(idx, rng)
            target = z_to_t(torch.from_numpy(z[:, None]))
            opt.zero_grad(set_to_none=True)
            # COSMOS labels give a Monte Carlo posterior average; spec-z labels
            # give the usual supervised maximum-likelihood objective.
            # The z-to-t Jacobian is parameter-independent, so it is omitted here.
            loss = -model.log_prob(target, context=x).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in {name}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
            if max_steps is not None and step >= max_steps:
                break
        # Fixed validation labels and photometry make epoch losses comparable.
        # Neither model uses the held-out test set for checkpoint selection.
        model.eval()
        with torch.no_grad():
            vals = [
                -model.log_prob(vt[p : p + 1024], context=vx[p : p + 1024]).sum().item()
                for p in range(0, len(vt), 1024)
            ]
            val = sum(vals) / len(vt)
        if not np.isfinite(val):
            raise FloatingPointError(f'Nonfinite validation loss in {name}')
        scheduler.step(val)
        history.append(
            dict(epoch=epoch + 1, step=step, train_loss=float(np.mean(losses)), validation_loss=val)
        )
        print(
            f'{name} epoch={epoch + 1} step={step} train={np.mean(losses):.4f} val={val:.4f}',
            flush=True,
        )
        # Reduce the learning rate on a plateau and stop after eight stale epochs.
        if val < best:
            best = val
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            best_step = step
        if val < stopping_best - 1e-4:
            stopping_best = val
            bad = 0
        else:
            bad += 1
        callback = getattr(args, 'epoch_callback', None)
        if callback is not None:
            callback(epoch + 1, step, val, history)
        if bad >= 8 or (max_steps is not None and step >= max_steps):
            break

    stop_reason = 'early_stopping' if bad >= 8 else 'epochs'
    if bad < 8 and max_steps is not None and step >= max_steps:
        stop_reason = 'max_steps'
    # save the best validation checkpoint
    model.load_state_dict(best_state)
    model.eval()
    torch.save(
        dict(
            state_dict=best_state,
            feature_mean=mean,
            feature_scale=scale,
            model='conditional rational-quadratic autoregressive spline flow',
            flow_params=dict(DEFAULT_PARAMS, **params),
            bands=bands,
            context_features=2 * len(bands),
            validation_seed=getattr(args, 'validation_seed', args.seed),
            best_epoch=best_epoch,
            best_step=best_step,
            stop_reason=stop_reason,
            epochs=len(history),
            steps=step,
            best_validation_loss=best,
            n_train=len(train),
            n_validation=len(valid),
            seed=args.seed,
        ),
        args.output / f'{name}.pt',
    )
    (args.output / f'{name}_history.json').write_text(json.dumps(history, indent=2) + '\n')
    return model, dict(
        n_train=len(train),
        n_validation=len(valid),
        steps=step,
        epochs=len(history),
        best_validation_loss=best,
        best_epoch=best_epoch,
        best_step=best_step,
        stop_reason=stop_reason,
        seconds=time.monotonic() - start,
    )


def metrics(z, q, pit, nll):
    # Point estimates use posterior medians; residuals scale as delta-z/(1+z).
    # PIT-based coverage measures equal-tailed intervals, not highest-density sets.
    c68, c95 = coverage(pit)
    r = (q[:, 2] - z) / (1 + z)
    return dict(
        n=len(z),
        bias=float(np.median(r)),
        sigma_nmad=float(1.4826 * np.median(abs(r - np.median(r)))),
        outlier_fraction=float(np.mean(abs(r) > 0.15)),
        rmse_normalized=float(np.sqrt(np.mean(r * r))),
        coverage68=float(c68),
        coverage95=float(c95),
        mean_negative_log_density=float(np.mean(nll)),
        median_width68=float(np.median(q[:, 3] - q[:, 1])),
    )


def predict_quantiles(model, flux, err, mean, scale, bands='ugrizy'):
    '''Predict all photometric test rows without requiring redshift labels.'''
    prediction = []
    probs = torch.tensor([0.025, 0.16, 0.5, 0.84, 0.975])
    normal_q = torch.distributions.Normal(0.0, 1.0).icdf(probs)
    with torch.no_grad():
        for start in range(0, len(flux), 512):
            x = context(flux[start:start + 512], err[start:start + 512], mean, scale, bands)
            t, _ = model._transform.inverse(
                normal_q.repeat(len(x)).reshape(-1, 1), context=x.repeat_interleave(5, dim=0)
            )
            prediction.append(t_to_z(t).reshape(len(x), 5).numpy())
    return np.concatenate(prediction)


def load_flow(path):
    '''Reconstruct a selected CPU flow and its preprocessing from a checkpoint.'''
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    params = checkpoint['flow_params']
    model = make_flow(
        context_features=checkpoint['context_features'],
        **{key: params[key] for key in ['n_transforms', 'hidden_features', 'num_bins', 'num_blocks']},
    )
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


def fit_model(mode, data, sampler, mean, scale, args):
    '''Keep the two scientific label paths explicit.'''
    if mode == 'broadband':
        return train_specz(data, mean, scale, args)
    return train_cosmos_pdf(data, sampler, mean, scale, args)


def suggest_flow_params(trial):
    '''Sample the same architecture and optimizer ranges in serial or parallel.'''
    return dict(
        n_transforms=trial.suggest_int('n_transforms', 1, 4),
        hidden_features=trial.suggest_categorical('hidden_features', [32, 64, 128, 256]),
        num_bins=trial.suggest_categorical('num_bins', [8, 16, 32]),
        num_blocks=trial.suggest_int('num_blocks', 1, 3),
        lr=trial.suggest_float('lr', 1e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float('weight_decay', 1e-7, 1e-3, log=True),
        batch_size=trial.suggest_categorical('batch_size', [256, 512, 1024]),
    )


def make_pruner():
    '''Use identical validation pruning in the parent and training workers.'''
    import optuna
    return optuna.pruners.MedianPruner(
        n_startup_trials=10, n_warmup_steps=10, n_min_trials=3,
    )


def init_training_worker(mode, args):
    '''Load one independent parent/PDF cache per training process.'''
    global _worker_training
    torch.set_num_threads(args.threads)
    keys = ['native_flux', 'flux', 'fluxerr', 'sigma_added', 'split', 'zspec']
    if mode == 'bootstrapped':
        keys += ['grid', 'pdf', 'z_draws']
    with np.load(args.data) as f:
        data = {key: f[key] for key in keys}
    features = raw_features(
        data['native_flux'][data['split'] == 0], data['fluxerr'][data['split'] == 0], args.bands,
    )
    mean, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 0.1)
    sampler = PDFSampler(data['grid'], data.pop('pdf')) if mode == 'bootstrapped' else None
    _worker_training = (data, sampler, mean, scale, args)


def fit_in_worker(mode, params, seed, output, trial_ref=None):
    '''Fit one seeded model; only the parent completes Optuna trials.'''
    import optuna
    data, sampler, mean, scale, base_args = _worker_training
    args = copy.copy(base_args)
    args.seed, args.output, args.flow_params = seed, output, params
    output.mkdir(parents=True, exist_ok=True)
    if trial_ref is not None:
        url, study_name, trial_id = trial_ref
        storage = optuna.storages.RDBStorage(
            url, engine_kwargs={'connect_args': {'timeout': 60}},
        )
        study = optuna.load_study(study_name=study_name, storage=storage, pruner=make_pruner())
        trial = optuna.Trial(study, trial_id)

        def report(epoch, step, val, history):
            (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            trial.report(val, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        args.epoch_callback = report
    with (output / 'progress.log').open('w') as log, redirect_stdout(log):
        _, info = fit_model(mode, data, sampler, mean, scale, args)
    (output / 'training.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def search_in_workers(study, pool, mode, args, out, url, n_trials):
    '''Dispatch a fixed trial budget with isolated PyTorch random state.'''
    import optuna
    launched = 0
    pending = {}
    while launched < n_trials or pending:
        while launched < n_trials and len(pending) < args.workers:
            trial = study.ask()
            params = suggest_flow_params(trial)
            trial.set_user_attr('seed', args.seed)
            future = pool.submit(
                fit_in_worker, mode, params, args.seed, out / 'trials' / f'{trial.number:03d}',
                (url, study.study_name, trial._trial_id),
            )
            pending[future] = trial
            launched += 1
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in sorted(done, key=lambda f: pending[f].number):
            trial = pending.pop(future)
            try:
                info = future.result()
            except optuna.TrialPruned:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                print(f'{mode} trial={trial.number} pruned', flush=True)
            except FloatingPointError as error:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                print(f'{mode} trial={trial.number} failed: {error}', flush=True)
            except Exception:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                raise
            else:
                trial.set_user_attr('training', info)
                study.tell(trial, info['best_validation_loss'])
                print(f'{mode} trial={trial.number} validation={info["best_validation_loss"]:.5f} '
                      f'epochs={info["epochs"]} stop={info["stop_reason"]}', flush=True)


def search_flows(mode, data, sampler, mean, scale, args, parent_hash):
    '''Search fixed validation data, confirm top configurations, then export.'''
    import optuna

    out = args.output / mode
    out.mkdir(parents=True, exist_ok=True)
    warm_start = None
    if args.warm_start is not None:
        reference = json.loads(args.warm_start.read_text())
        if (reference['mode'], reference['bands'], reference['parent_sha256']) != (mode, args.bands, parent_hash):
            raise ValueError('Warm-start run must use the same method, bands and parent')
        warm_start = reference['flow_params']
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings = dict(
        mode=mode, bands=args.bands, parent_sha256=parent_hash, source_sha256=source_hash,
        seed=args.seed, validation_seed=args.validation_seed, epochs=args.epochs,
        max_steps=args.max_steps, threads=args.threads, workers=args.workers, top_k=args.top_k,
        confirm_seeds=args.confirm_seeds, optuna_version=optuna.__version__,
        warm_start_params=warm_start,
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        pruning='MedianPruner: 10 completed startup trials, 10 epoch warmup, 3 minimum trials',
        objective='fixed validation mean negative log density in transformed redshift',
    )
    manifest_path = out / 'settings.json'
    if manifest_path.exists():
        if not args.resume:
            raise ValueError(f'{out} already exists; use --resume or a new --output')
        if json.loads(manifest_path.read_text()) != settings:
            raise ValueError('Resume settings/data/source differ; use a new output directory')
    else:
        manifest_path.write_text(json.dumps(settings, indent=2) + '\n')

    url = f'sqlite:///{out.resolve() / "study.sqlite3"}'
    storage = optuna.storages.RDBStorage(url, engine_kwargs={'connect_args': {'timeout': 60}})
    study = optuna.create_study(
        study_name=f'{mode}_{args.bands}', storage=storage,
        direction='minimize', load_if_exists=args.resume,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=make_pruner(),
    )
    # Only one coordinator may own a study. Interrupted trials are recorded as failed;
    # completed trials and seed-confirmation checkpoints are reused on resume.
    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial(DEFAULT_PARAMS)
        if warm_start is not None and warm_start != DEFAULT_PARAMS:
            study.enqueue_trial(warm_start)

    name = 'specz' if mode == 'broadband' else 'bootstrapped'

    def objective(trial):
        params = suggest_flow_params(trial)
        fit_args = copy.copy(args)
        fit_args.output = out / 'trials' / f'{trial.number:03d}'
        fit_args.output.mkdir(parents=True, exist_ok=True)
        fit_args.flow_params = params
        # All search trials share the same initialization/noise seed. The top
        # configurations are subsequently compared across five common seeds.
        trial.set_user_attr('seed', args.seed)

        def report(epoch, step, val, history):
            (fit_args.output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            trial.report(val, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        fit_args.epoch_callback = report
        _, info = fit_model(mode, data, sampler, mean, scale, fit_args)
        trial.set_user_attr('training', info)
        return info['best_validation_loss']

    executor = ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_training_worker, initargs=(mode, args),
    ) if args.workers > 1 else nullcontext(None)
    with executor as pool:
        finished = sum(t.state.is_finished() for t in study.trials)
        if pool is None:
            study.optimize(objective, n_trials=max(0, args.n_trials - finished), catch=(FloatingPointError,))
        else:
            search_in_workers(study, pool, mode, args, out, url, max(0, args.n_trials - finished))
        complete = sorted(
            study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)), key=lambda t: t.value,
        )
        if len(complete) < args.top_k:
            raise RuntimeError(f'Need {args.top_k} completed trials; only {len(complete)} succeeded')

        # Confirmation uses the final search shortlist, with no pruning and five
        # common seeds. Workers save complete caches before selection reads them.
        if pool is not None:
            futures = []
            for trial in complete[:args.top_k]:
                for seed in range(args.seed, args.seed + args.confirm_seeds):
                    dest = out / 'confirmation' / f'trial_{trial.number:03d}' / f'seed_{seed}'
                    if (dest / 'training.json').exists() and (dest / f'{name}.pt').exists():
                        continue
                    futures.append(pool.submit(fit_in_worker, mode, trial.params, seed, dest))
            for future in futures:
                future.result()

        confirmations = []
        for trial in complete[:args.top_k]:
            runs = []
            for seed in range(args.seed, args.seed + args.confirm_seeds):
                fit_args = copy.copy(args)
                fit_args.seed = seed
                fit_args.flow_params = trial.params
                fit_args.output = out / 'confirmation' / f'trial_{trial.number:03d}' / f'seed_{seed}'
                fit_args.output.mkdir(parents=True, exist_ok=True)
                info_path = fit_args.output / 'training.json'
                if info_path.exists() and (fit_args.output / f'{name}.pt').exists():
                    info = json.loads(info_path.read_text())
                else:
                    _, info = fit_model(mode, data, sampler, mean, scale, fit_args)
                    info_path.write_text(json.dumps(info, indent=2) + '\n')
                runs.append(dict(seed=seed, checkpoint=str(fit_args.output / f'{name}.pt'), **info))
            confirmations.append(dict(
                trial=trial.number, params=trial.params, search_loss=trial.value, runs=runs,
                mean_validation_loss=float(np.mean([r['best_validation_loss'] for r in runs])),
                std_validation_loss=float(np.std([r['best_validation_loss'] for r in runs])),
            ))
            (out / 'confirmation.json').write_text(json.dumps(confirmations, indent=2) + '\n')

    selected = min(confirmations, key=lambda row: row['mean_validation_loss'])
    best_run = min(selected['runs'], key=lambda row: row['best_validation_loss'])
    model, checkpoint = load_flow(best_run['checkpoint'])
    checkpoint.update(settings)
    checkpoint.update(
        flow_params=selected['params'], seed=best_run['seed'],
        selected_trial=selected['trial'], confirmation=confirmations,
        selection='minimum mean validation loss across confirmation seeds, then best seed',
    )
    stem = f'{mode}_flow' + (f'_{args.bands}' if args.bands != 'ugrizy' else '')
    torch.save(checkpoint, out / f'{stem}.pt')

    # Model selection is now complete. Test redshifts are used only for scoring.
    phot_test = np.flatnonzero(data['split'] == 2)
    q_all = predict_quantiles(
        model, data['flux'][phot_test], data['fluxerr'][phot_test], mean, scale, args.bands,
    )
    test = phot_test[data['has_specz'][phot_test]]
    ctx = context(data['flux'][test], data['fluxerr'][test], mean, scale, args.bands)
    q, pit, nll = posterior_summary(model, ctx, data['zspec'][test])
    np.testing.assert_allclose(q, q_all[data['has_specz'][phot_test]], rtol=1e-5, atol=1e-6)
    if not np.isfinite(q_all).all() or np.any(np.diff(q_all, axis=1) < 0):
        raise ValueError('Invalid posterior quantiles')
    if not np.isfinite(pit).all() or not np.isfinite(nll).all():
        raise ValueError('Nonfinite test scores')
    prediction = {key: data[key][test] for key in ['id', 'zspec', 'imag', 'flux', 'fluxerr']}
    np.savez_compressed(out / f'{stem}_test_predictions.npz', **prediction, quantiles=q, pit=pit, nll=nll)
    np.savez_compressed(
        out / f'{stem}_photometric_test_predictions.npz', id=data['id'][phot_test],
        flux=data['flux'][phot_test], fluxerr=data['fluxerr'][phot_test], quantiles=q_all,
    )
    result = dict(
        **settings, n_trials=len(study.trials),
        trial_states={state.name: sum(t.state == state for t in study.trials)
                      for state in optuna.trial.TrialState},
        selected_trial=selected['trial'], selected_seed=best_run['seed'],
        flow_params=selected['params'], best_validation_loss=best_run['best_validation_loss'],
        mean_validation_loss=selected['mean_validation_loss'],
        std_validation_loss=selected['std_validation_loss'],
        n_photometric_test=len(phot_test), metrics=metrics(data['zspec'][test], q, pit, nll),
    )
    (out / 'run.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)



def select_ensemble_members(study_dir, n_members=5):
    '''Rank distinct fitted configuration/seed pairs by held-out validation loss.'''
    settings = json.loads((study_dir / 'settings.json').read_text())
    database = study_dir / 'study.sqlite3'
    with sqlite3.connect(f'{database.resolve().as_uri()}?mode=ro', uri=True) as connection:
        complete = {row[0] for row in connection.execute(
            'SELECT number FROM trials WHERE state = ?', ('COMPLETE',),
        )}
    name = 'specz' if settings['mode'] == 'broadband' else 'bootstrapped'
    candidates = {}
    # Prefer the confirmation copy when a search fit has an identical repeat.
    paths = sorted((study_dir / 'confirmation').glob(f'trial_*/seed_*/{name}.pt'))
    paths += sorted((study_dir / 'trials').glob(f'*/{name}.pt'))
    for path in paths:
        confirmation = path.parent.parent.name.startswith('trial_')
        number = int(path.parent.parent.name[6:] if confirmation else path.parent.name)
        if number not in complete:
            continue
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if ck['bands'] != settings['bands'] or ck['validation_seed'] != settings['validation_seed']:
            raise ValueError(f'Inconsistent validation setup in {path}')
        key = json.dumps([ck['flow_params'], ck['seed']], sort_keys=True)
        loss = float(ck['best_validation_loss'])
        if not np.isfinite(loss):
            raise ValueError(f'Nonfinite validation loss in {path}')
        if key in candidates:
            if abs(candidates[key]['validation_loss'] - loss) > 1e-6:
                raise ValueError('Repeated configuration/seed has inconsistent validation loss')
            continue
        with path.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        candidates[key] = dict(
            trial=number, seed=ck['seed'], validation_loss=loss,
            path=str(path.resolve()), sha256=sha, flow_params=ck['flow_params'],
        )
    ranked = sorted(candidates.values(), key=lambda row: (row['validation_loss'], row['trial'], row['seed']))
    if len(ranked) < n_members:
        raise ValueError(f'Only {len(ranked)} distinct completed models; requested {n_members}')
    return ranked[:n_members], settings, len(ranked)


def load_ensemble(path):
    '''Load a self-contained equal-weight mixture and its preprocessing.'''
    bundle = torch.load(path, map_location='cpu', weights_only=False)
    models = []
    for ck in bundle['members']:
        params = ck['flow_params']
        model = make_flow(context_features=ck['context_features'], **{
            key: params[key] for key in ['n_transforms', 'hidden_features', 'num_bins', 'num_blocks']
        })
        model.load_state_dict(ck['state_dict'])
        model.eval()
        models.append(model.double())
    if not np.allclose(bundle['weights'], 1 / len(models)):
        raise ValueError('Only equal-weight ensembles are supported')
    return models, bundle


def _cached_splines(model, ctx):
    '''Cache conditioner outputs: a one-dimensional MADE cannot depend on z.'''
    zero = torch.zeros(len(ctx), 1, dtype=ctx.dtype)
    cache = []
    for transform in model._transform._transforms:
        if not isinstance(transform, MaskedPiecewiseRationalQuadraticAutoregressiveTransform):
            raise ValueError('Expected one-dimensional conditional RQS transforms')
        params = transform.autoregressive_net(zero, context=ctx)
        check = transform.autoregressive_net(torch.ones_like(zero), context=ctx)
        if not torch.equal(params, check):
            raise ValueError('Spline conditioning depends on z; this cache is not valid')
        cache.append((transform, params))
    return cache


def _cached_forward(t, cache):
    log_det = torch.zeros(len(t), dtype=t.dtype)
    for transform, params in cache:
        # nflows rescales spline parameter views in place; keep the cache immutable.
        t, ld = transform._elementwise_forward(t, params.clone())
        log_det += ld
    return t, log_det


def _mixture_cdf(t, caches):
    cdf = torch.zeros(len(t), dtype=t.dtype)
    for cache in caches:
        u, _ = _cached_forward(t, cache)
        cdf += 0.5 * (1 + torch.erf(u[:, 0] / np.sqrt(2)))
    return cdf / len(caches)


@torch.no_grad()
def ensemble_summary(models, members, flux, err, zspec=None, batch_size=256, n_iter=40, progress=False):
    '''Invert the mean CDF; average PDFs for density and CDFs for PIT.

    Return quantiles (N,5), PIT (N,), and NLL (N,). Missing spectroscopy gives
    NaN scores while every photometric row still receives mixture quantiles.
    Double precision resolves sharp component CDFs without quantile roundoff.
    '''
    if not models or len(models) != len(members):
        raise ValueError('Models and member preprocessing must have matching nonzero length')
    for model in models:
        model.double()
        model.eval()
    if zspec is None:
        zspec = np.full(len(flux), np.nan)
    zspec = np.asarray(zspec)
    if len(zspec) != len(flux) or flux.shape != err.shape:
        raise ValueError('Mismatched photometry and label shapes')
    finite = np.isfinite(zspec)
    if np.any((zspec[finite] <= 0) | (zspec[finite] >= 10)):
        raise ValueError('Finite spectroscopy must lie inside (0,10)')
    probs = torch.tensor([0.025, 0.16, 0.5, 0.84, 0.975], dtype=torch.float64)
    normal_q = torch.distributions.Normal(0.0, 1.0).icdf(probs)
    quantiles = np.empty((len(flux), 5), dtype=np.float64)
    pit, nll = np.full(len(flux), np.nan), np.full(len(flux), np.nan)
    for start in range(0, len(flux), batch_size):
        stop = min(start + batch_size, len(flux))
        n = stop - start
        caches, expanded, component_q = [], [], []
        for model, ck in zip(models, members):
            ctx = context(flux[start:stop], err[start:stop], ck['feature_mean'], ck['feature_scale'], ck['bands'])
            ctx = ctx.double()
            cache = _cached_splines(model, ctx)
            repeated = [(tr, params.repeat_interleave(5, dim=0)) for tr, params in cache]
            t = normal_q.repeat(n).reshape(-1, 1)
            for transform, params in reversed(repeated):
                t, _ = transform._elementwise_inverse(t, params.clone())
            caches.append(cache)
            expanded.append(repeated)
            component_q.append(t)
        # Every mixture quantile lies between the component quantiles at that p.
        lo = torch.stack(component_q).amin(dim=0)
        hi = torch.stack(component_q).amax(dim=0)
        target = probs.repeat(n)
        for _ in range(n_iter):
            mid = (lo + hi) / 2
            below = _mixture_cdf(mid, expanded) < target
            lo = torch.where(below[:, None], mid, lo)
            hi = torch.where(below[:, None], hi, mid)
        t = (lo + hi) / 2
        if torch.max(torch.abs(_mixture_cdf(t, expanded) - target)) > 1e-6:
            raise ValueError('Mixture quantile inversion did not converge')
        quantiles[start:stop] = t_to_z(t).reshape(n, 5).numpy()
        scored = finite[start:stop]
        if scored.any():
            z = torch.tensor(zspec[start:stop][scored], dtype=torch.float64).reshape(-1, 1)
            t = z_to_t(z)
            component_logp = []
            for cache in caches:
                subset = [(tr, params[scored]) for tr, params in cache]
                u, ld = _cached_forward(t, subset)
                component_logp.append(-0.5 * (u[:, 0]**2 + np.log(2 * np.pi)) + ld)
            jac = np.log(10) - torch.log(z[:, 0]) - torch.log(10 - z[:, 0]) - np.log(1.1)
            log_pdf = torch.logsumexp(torch.stack(component_logp), dim=0) - np.log(len(models)) + jac
            subsets = [[(tr, params[scored]) for tr, params in cache] for cache in caches]
            rows = start + np.flatnonzero(scored)
            pit[rows] = _mixture_cdf(t, subsets).numpy()
            nll[rows] = (-log_pdf).numpy()
        if progress and (start == 0 or stop == len(flux) or start % (10 * batch_size) == 0):
            print(f'Ensemble predictions: {stop}/{len(flux)}', flush=True)
    if not np.isfinite(quantiles).all() or np.any(np.diff(quantiles, axis=1) < 0):
        raise ValueError('Invalid mixture quantiles')
    return quantiles, pit, nll


def export_ensemble(study_dir, mode, data, args, parent_hash):
    '''Export the best distinct saved models as an equal-weight PDF mixture.'''
    selected, settings, n_available = select_ensemble_members(study_dir, args.ensemble_size)
    if (settings['mode'], settings['bands'], settings['parent_sha256']) != (mode, args.bands, parent_hash):
        raise ValueError('Ensemble study must match the requested method, bands and parent')
    out = args.output / mode
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists():
        raise ValueError('Ensemble output exists; choose a new output directory')
    members = [torch.load(row['path'], map_location='cpu', weights_only=False) for row in selected]
    stem = f'{mode}_flow_ensemble' + (f'_{args.bands}' if args.bands != 'ugrizy' else '')
    bundle = dict(
        members=members, weights=[1 / len(members)] * len(members), mode=mode, bands=args.bands,
        parent_sha256=parent_hash, selected=selected, n_available=n_available,
        training_source_sha256=settings['source_sha256'],
        inference_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selection=f'{len(members)} lowest validation losses among distinct configuration/seed pairs; no test selection',
        distribution='equal-weight component PDF mixture; quantiles invert the mean CDF',
        inference_dtype='float64', quantile_bisection_iterations=40,
    )
    torch.save(bundle, out / f'{stem}.pt')
    models, bundle = load_ensemble(out / f'{stem}.pt')
    phot_test = np.flatnonzero(data['split'] == 2)
    q_all, pit_all, nll_all = ensemble_summary(
        models, bundle['members'], data['flux'][phot_test], data['fluxerr'][phot_test],
        data['zspec'][phot_test], progress=True,
    )
    scored = data['has_specz'][phot_test]
    test = phot_test[scored]
    q, pit, nll = q_all[scored], pit_all[scored], nll_all[scored]
    if not np.isfinite(pit).all() or not np.isfinite(nll).all():
        raise ValueError('Invalid ensemble test scores')
    prediction = {key: data[key][test] for key in ['id', 'zspec', 'imag', 'flux', 'fluxerr']}
    np.savez_compressed(out / f'{stem}_test_predictions.npz', **prediction, quantiles=q, pit=pit, nll=nll)
    np.savez_compressed(out / f'{stem}_photometric_test_predictions.npz',
                        id=data['id'][phot_test], flux=data['flux'][phot_test],
                        fluxerr=data['fluxerr'][phot_test], quantiles=q_all)
    report = {key: value for key, value in bundle.items() if key != 'members'}
    report.update(n_members=len(members), n_photometric_test=len(phot_test),
                  metrics=metrics(data['zspec'][test], q, pit, nll))
    (out / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/parent.npz'))
    p.add_argument('--output', type=Path, default=Path('results/optuna_flows'))
    p.add_argument('--mode', choices=['broadband', 'bootstrapped', 'both'], default='both')
    p.add_argument('--bands', choices=['ugrizy', 'grizy', 'rizy'], default='ugrizy')
    p.add_argument('--seed', type=int, default=20261024)
    p.add_argument('--validation-seed', type=int, default=20261024)
    p.add_argument('--n-trials', type=int, default=100)
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--confirm-seeds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--max-steps', type=int, default=None,
                   help='Optional update limit for short checks; no step cap by default')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--workers', type=int, default=1,
                   help='Independent CPU training processes; one thread each by default')
    p.add_argument('--warm-start', type=Path,
                   help='Previous run.json whose selected parameters are also enqueued')
    p.add_argument('--ensemble-from', type=Path, help='Existing method study directory; export without training')
    p.add_argument('--ensemble-size', type=int, default=5)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if min(args.epochs, args.threads, args.workers, args.n_trials, args.top_k, args.confirm_seeds) < 1:
        p.error('training budgets, threads and confirmation counts must be positive')
    if args.max_steps is not None and args.max_steps < 1:
        p.error('max-steps must be positive when supplied')
    if args.ensemble_size < 1:
        p.error('ensemble-size must be positive')
    if args.ensemble_from is not None and args.mode == 'both':
        p.error('ensemble-from requires an explicit broadband or bootstrapped mode')
    if args.top_k > args.n_trials:
        p.error('top-k cannot exceed n-trials')
    torch.set_num_threads(args.threads)
    modes = ['broadband', 'bootstrapped'] if args.mode == 'both' else [args.mode]
    keys = ['id', 'native_flux', 'flux', 'fluxerr', 'sigma_added', 'zspec',
            'has_specz', 'split', 'imag', 'cell', 'metadata']
    if 'bootstrapped' in modes and args.ensemble_from is None:
        keys += ['grid', 'pdf', 'z_draws']
    with np.load(args.data) as f:
        data = {key: f[key] for key in keys}
    if not json.loads(str(data['metadata'])).get('canonical_parent'):
        raise ValueError('Use the canonical parent from match_cosmos.py')
    if len(np.unique(data['id'])) != len(data['id']):
        raise ValueError('Duplicate parent IDs')
    for key in ['native_flux', 'flux', 'fluxerr', 'sigma_added']:
        if data[key].shape != (len(data['id']), 6) or not np.isfinite(data[key]).all():
            raise ValueError(f'Invalid {key} shape/values')
    if (data['fluxerr'] <= 0).any() or (data['sigma_added'] < 0).any():
        raise ValueError('Invalid photometric uncertainties')
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        if np.intersect1d(data['cell'][data['split'] == a], data['cell'][data['split'] == b]).size:
            raise ValueError('Spatial cells overlap between splits')
    spec = data['has_specz']
    if not np.array_equal(spec, np.isfinite(data['zspec'])):
        raise ValueError('Secure-spec flag differs from finite redshift selection')
    if np.any((data['zspec'][spec] <= 0) | (data['zspec'][spec] >= 10)):
        raise ValueError('Secure labels must lie inside (0,10)')
    if not np.any((data['split'] == 2) & spec):
        raise ValueError('No held-out secure spectroscopy')
    if args.ensemble_from is not None:
        with args.data.open('rb') as f:
            parent_hash = hashlib.file_digest(f, 'sha256').hexdigest()
        export_ensemble(args.ensemble_from, args.mode, data, args, parent_hash)
        return
    features = raw_features(
        data['native_flux'][data['split'] == 0], data['fluxerr'][data['split'] == 0], args.bands,
    )
    mean, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 0.1)
    sampler = None
    if 'bootstrapped' in modes:
        if data['grid'][0] != 0 or data['grid'][-1] != 10:
            raise ValueError('Flow transform requires the COSMOS 0 <= z <= 10 grid')
        if not np.isfinite(data['z_draws']).all() or np.any((data['z_draws'] < 0) | (data['z_draws'] > 10)):
            raise ValueError('Invalid cached posterior draws')
        pdf = data.pop('pdf')
        if args.workers == 1:
            sampler = PDFSampler(data['grid'], pdf)
        del pdf
    with args.data.open('rb') as f:
        parent_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    for mode in modes:
        search_flows(mode, data, sampler, mean, scale, args, parent_hash)


if __name__ == '__main__':
    main()
