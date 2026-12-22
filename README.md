# pzflow
Probabilistically transfer COSMOS2020 LePhare redshift posteriors to LSST-like broadband photometry using normalizing flows.

## Install
```bash
python -m pip install -e .
python -m pip check
```

## Train flows
Use a Conda environment (`conda env create -f environment.yml`, then
`conda activate pzflow`) and the canonical `data/parent.npz`.

```bash
python bin/train_flows.py --mode both --n-trials 100 --output results/optuna_flows
```

Each method searches flow architecture and optimizer settings on fixed validation
data, then compares the top three configurations across five seeds. The selected
single flow, test predictions, histories and resumable Optuna study are saved in
separate `broadband/` and `bootstrapped/` directories. Predictions use the notebook
field names; point `nb/comparison.ipynb` at these files to compare results.
Training allows 200 epochs with validation early stopping and no optimizer-step
cap. `--max-steps` is an optional limit for short checks. Use `--workers 4` for
isolated training processes; proposal order can depend on completion order.
Use `--warm-start path/to/run.json` to include a previous validation winner in a
fresh study. Changed training budgets require a new output directory.
Use `--mode broadband` or `--mode bootstrapped` to train separately, `--bands grizy`
for the no-u variant or `--bands rizy` to omit u and g. Use `--resume` with the
original settings after an interrupted run. Run only one coordinator per study.
`--n-trials` is the total trial budget,
including pruned/failed trials. Resume preserves completed fits; the seeded TPE
sampler restarts its random sequence. Test labels never enter model selection.

Export equal-weight mixtures of the five best distinct saved configuration/seed
pairs, without retraining:

```bash
python bin/train_flows.py --mode broadband --ensemble-from results/optuna_flows/broadband --output results/flow_ensembles
python bin/train_flows.py --mode bootstrapped --ensemble-from results/optuna_flows_uncapped/bootstrapped --output results/flow_ensembles
```

Repeated copies of the same fit count once. Ensemble quantiles invert the mean
component CDF; PIT and density average the component CDFs and PDFs. Each ensemble
checkpoint contains all five models and their preprocessing. Reload with
`load_ensemble()` and apply `ensemble_summary()` in `bin/train_flows.py`.

Use `nb/magnitude_distribution.ipynb` to compare photometric and spectroscopic
magnitude distributions and export the manuscript selection figure from `data/parent.npz`.
