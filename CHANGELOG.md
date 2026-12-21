# Changelog

## Unreleased (phase2)

Fixes that make the package reproduce the reported Phase I result (test F1 0.8000, AUC 0.7333,
MAE 0.9188) from the `04_fusion_model/model_a_winner` checkpoints. Before this, the package gave
F1 0.75 / AUC 0.87 on the same checkpoints.

- `Code/Manifest/GasNorm/gas_norm_stats.json` restored to the training-split statistics of
  27 Aug 2026, which the reported models were trained with. The file committed on 18 Sep 2026
  had mean 0, std 1 and n = 0 everywhere, so it left the gas readings unnormalised.
- `trimodal.data` now normalises each gas reading per produce and session with those statistics,
  as notebook 04 did (`Paths.gas_norm`, environment variable `TR6_GAS_NORM`). v1.0.0 fed raw ppm.
- `CrossModalFusion(pooling=...)`: `"all"` (default) averages all three modality tokens, as the
  reported models were trained; `"available"` averages only the observed ones (the 24 Sep 2026
  notebook edit, never used to train a reported model). `TrimodalModel(fusion_pooling=...)`.
- Tests: fusion matches notebook 04's original code; gas normalisation; repository stats are real.

## v1.0.0 — 2026-10-26

Release accompanying the M.Tech thesis (Phase I).

- `src/trimodal/`: one package for the data pipeline, the model and all six ablation variants,
  training, ensemble evaluation, the robustness sweep and the statistics. Loads checkpoints saved
  by the notebooks unchanged.
- `scripts/`: command-line training, evaluation, robustness and comparison, plus
  `reproduce_all.sh`; the robustness sweep is now seeded deterministically.
- `tests/`: smoke tests on a generated stand-in for TR-6, so the code can be checked without the
  dataset.
- The master manifest and split record are back in `Code/Manifest/manifests/`.
- README with the final results, `INSTALL.md`, guides in `docs/guide/`, and the project website in
  `docs/`.
- Trimmed `requirements.txt` to the packages the code imports; notebook extras in
  `requirements-notebooks.txt`.
- MIT licence and `CITATION.cff`.

## Research history (before v1.0)

Notebooks 01–14 were developed between August and October 2026; the commit history up to this
release records that work: the data pipeline and manifest, encoder checks, the fusion model, the
ablation and significance tests, the backbone benchmark, the missing-modality sweep, leave-one-fruit-out,
explainability, uncertainty, the regression diagnosis and the capacity sweep.
