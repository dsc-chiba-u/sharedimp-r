# sharedimp-r — work log and TODO

Last updated: 2026-12-08 (sharedimp 0.1.0 published on CRAN; Python repo
observed read-only at `9359f1c`: 0.1.0 released on PyPI, Zenodo DOIs added,
reconciliation closed in `bacc5d8`; its state is not re-verified here). This file records what has
been done, what was verified and how, and what remains, across the three
sibling repositories. The algorithm itself is specified in
`docs/specification.md`; this file is about project state.

## 1. Done (R package, this repository)

### Package

- `shared_importance()` implementing UMFI-LR with fold-internal OLS
  residualization, paired full/reduced out-of-sample evaluation, scores
  oriented greater-is-better, `importance = score_full − score_reduced`, no
  truncation of negatives, per-split results, local `seed`, explicit
  `resamples` (rset or fold labels), `features` subset, `on_error`.
- Regression, binary and multiclass classification. Built-in learners
  `"rand_forest"` (ranger, 500 trees, `min_n = 5`) and `"linear"`
  (`lm.fit` / `glm.fit` / `nnet::multinom`, aliased coefficients → 0); any
  parsnip spec; `sharedimp_learner()`.
- Metrics via yardstick with common names `mse`, `rmse`, `mae`, `r2`
  (`rsq_trad`), `rsq`, `log_loss` (`mn_log_loss`), `accuracy`, `roc_auc`;
  defaults `mse` / `log_loss`.
- Low-level exports `residualize_fit()`, `residualize_apply()`,
  `build_representations()`.
- Common R/Python output schema (`feature, importance, importance_std,
  score_full, score_reduced, n_splits`; per split `feature, split, n_train,
  n_test, score_full, score_reduced, importance` + R-only `id, id2, error`).
- Degenerate rules: constant anchor / constant feature by exact `max == min`;
  exactly collinear features (`SS_res ≤ 1e-10 SS_tot`) get residual exactly 0
  and are kept; `p = 1` uses the null model.
- Direction diagnostic removed from the public API (kept internal,
  unexported, experimental).

### Verification (all actually run)

- `devtools::test()`: 567 tests pass, 0 failures, 0 warnings.
- `R CMD check --as-cran --no-manual`: 0 errors, 0 warnings, 2 NOTEs ("New
  submission"; "unable to verify current time" — environmental).
- GitHub Actions on `main`: R-CMD-check (macOS / Windows / Ubuntu devel,
  release, oldrel-1), test-coverage, pkgdown, DockerHub/GHCR all green on the
  latest commits.
- Rank-deficiency study (`docs/parity/rank_deficiency.md`): the older
  scikit-learn/NumPy discrepancy is a downstream solver rank decision at
  machine epsilon, not a residualization difference.
- Cross-language parity (2026-11-13, `docs/parity/`): deterministic fixture
  (OLS + mse, explicit splits, including an exactly collinear column) agrees
  with `sharedimp-py` to ≤ 7e-14 on every column of both tables; all common
  metrics agree between yardstick 1.4.0 and scikit-learn 1.9.1 to ≤ 3e-15.
- Comparison with the official UMFI code (`docs/umfi_comparison.md`):
  residuals identical where the official p-value gate fires; rankings agree on
  the paper's synthetic designs.
- Docker image built in CI on `rocker/r-ver:4.5.3`; the build runs the full
  test suite and `docker/smoke-test.R`; published to
  `ghcr.io/dsc-chiba-u/sharedimp-r` (public) and `koki/sharedimp-r` with tags
  `latest` + short SHA, identical digest on both; the pushed image was pulled
  and `library(sharedimp)` run in CI.
- pkgdown site live at https://dsc-chiba-u.github.io/sharedimp-r/ (Pages
  enabled from `gh-pages` on 2026-11-13).

### Documentation and infrastructure

- `docs/specification.md` v0.1 (common spec, reconciled with the Python side;
  Sections 15–17: verification record, Python change list, Docker policy).
  §8.2 reworded 2026-11-14: `min_n = 5` is ranger `min.node.size = 5`
  (closest scikit-learn definition `min_samples_split=6, min_samples_leaf=1`),
  forests across languages are not equivalent; evidence in
  `sharedimp-experiments/docs/random_forest_comparison.md` (two synthetic
  data sets, n = 300, p = 5). Documentation only; roxygen of
  `sharedimp_learner()`, the vignette and `CLAUDE.md` say the same.
- `docs/python_changes.md`, `docs/parity/`, `docs/umfi_comparison.md`.
- `CLAUDE.md`, `README.md` (badges, Docker usage), vignette, `NEWS.md`,
  `CITATION.cff` (author from DESCRIPTION; UMFI paper as preferred citation;
  no affiliation/ORCID, no paper DOI — none verified).
- Workflows: `R-CMD-check.yaml`, `test-coverage.yaml`, `pkgdown.yaml`
  (`dest_dir = "pkgdown_site"`), `build_test_push.yml` (PR = build/test
  only; `main` = publish `latest` + SHA; `vX.Y.Z` = semver tags, no `latest`;
  manual `publish=false` = build only; missing Docker Hub secrets fail early).
- Repository secrets `DOCKER_USERNAME` / `DOCKER_PASSWORD` registered by the
  owner on 2026-11-13.

## 2. TODO — R package

- [ ] Decide the default learner: `"rand_forest"` (current) vs `"linear"`
      (fast, deterministic). One-line change in `shared_importance()`.
- [ ] Optional: `CODECOV_TOKEN` secret so coverage uploads (currently
      skipped, non-fatal). Then add a coverage badge.
- [ ] Decide whether `vX.Y.Z` tags should also build an R release (GitHub
      Release + tarball); the Docker workflow already handles version tags.
- [x] CRAN submission tarball `../sharedimp_0.1.0.tar.gz` built on
      2026-11-14 from `26a0252` (`R CMD build`; `R CMD check --as-cran`
      0 errors / 0 warnings / 1 NOTE "New submission"; all exported Rd files
      have `\value`; `urlchecker` clean; `cran-comments.md` added, Rbuildignored;
      CI green on macOS / Windows / Ubuntu devel, release, oldrel-1).
- [x] First submission rejected (relative file URIs in README.md, fixed in
      `0fddcba`); resubmitted; **accepted and published on CRAN 2026-12-08**
      (https://CRAN.R-project.org/package=sharedimp, version 0.1.0; CRAN
      check results OK on the first flavours reported). Tag `v0.1.0` set on
      `0fddcba` on 2026-12-08; `DESCRIPTION` bumped to `0.1.0.9000`; README
      CRAN badge and `install.packages("sharedimp")`; `CITATION.cff`
      `repository-artifact` and `date-released`.
- [x] Docker: the `v0.1.0` tag run (2026-12-08) published `0.1.0`, `0.1`,
      `0fddcba` **and `latest`** to both registries, against the documented
      policy (`latest` only from `main`). Cause: metadata-action's default
      flavor `latest=auto` adds `latest` to semver tags, and
      `{{is_default_branch}}` is true for a tag at the tip of `main`. Harmless
      here (`latest` already pointed at the same commit), fixed in the
      workflow with `flavor: latest=false` and an explicit
      `github.ref == 'refs/heads/main'` test. The fix is verified only for the
      `main` path (next run); the tag path is verified at the next `vX.Y.Z`
      tag. The Python workflow (checked read-only at `9359f1c`) already has
      `latest=false` but still uses `{{is_default_branch}}`, so a tag at the
      tip of its `main` would also publish `latest`; for its maintainers.
- [ ] Watch https://cran.r-project.org/web/checks/check_results_sharedimp.html
      for the remaining flavours (Windows, macOS, Solaris-like) over the next
      days.
- [ ] Add the SoftwareX DOI to `CITATION.cff`, `DESCRIPTION` (`Description`
      / `URL`) and README **only after** publication.
- [x] GitHub Release `v0.1.0` created 2026-12-09 (UTC 2026-12-08 23:46) with
      the CRAN tarball attached; Zenodo (GitHub integration switched on by the
      owner) archived it: version DOI 10.5281/zenodo.24989316, concept DOI
      10.5281/zenodo.24989315 (creator Tsuyuzaki, Koki; MIT; title from
      CITATION.cff). Recorded in `CITATION.cff` and README, same layout as
      the Python repository (10.5281/zenodo.24220839 / .24220840).
- [ ] Keep `docs/specification.md` as the single source of truth; any change
      must be mirrored in `sharedimp-py` (never edit that repo from here).

## 3. TODO — Python side (`sharedimp-py`, for its maintainers; see `docs/python_changes.md`)

State observed at commit `c082026`:

- [x] Direction removed; `p = 1` with null model (`febd7ea`); default metrics
      and `on_error` (`399bb20`); spec pointer (`dd0bef0`); `common_scorer()`;
      parity fixture test (`d612a06`); Docker workflow with the same tag
      policy (`692c3fe`).
- [x] R reference regenerated from R `92f9ecb` and compared directly
      (`2a34a02`); non-finite predictions recorded as failures (`98de522`);
      rank-deficient designs tested with the test-only `AliasingOLS`.
- [ ] Whenever the R package changes numbers or result tables: regenerate
      `tests/fixtures/cross_language/r_reference.json` (Python `CLAUDE.md`,
      "Regenerating the R reference"). Its generator relies on
      `residualize_fit()$collinear` and the `sharedimp_constant_anchor`
      warning class.
- [ ] Optional: an R test reading the same `inputs.json` to close the loop in
      the other direction (none exists yet).

## 4. TODO — `sharedimp-experiments` (do not touch until asked)

State observed on 2026-11-14 (`849187b`): Phases 2 and 3 exist
(`docs/random_forest_comparison.md`, `docs/package_change_proposal.md`,
`docs/runtime_benchmark.md`, ...). The §8.2 proposal was applied on the R side;
the proposal says `python/sharedimp_exp/learners.py` should then follow in a
separate commit there (not done from here).

- [ ] Benchmarks for the SoftwareX paper: comparison with the official UMFI
      implementations (R and Python) on the paper's synthetic designs;
      R-vs-Python agreement on a real data set with explicit splits and the
      `"linear"` learner; runtime scaling in `n`, `p`, folds; effect of the
      learner (linear vs random forest) on rankings.
- [ ] Reproducible environment (Docker images above, pinned versions).

## 5. TODO — SoftwareX manuscript

- [ ] Positioning text shared with the Python repo: software contribution
      (leakage-free fold-internal residualization, paired evaluation,
      cross-language parity, reproducibility), explicitly *not* a new
      importance method, no causal/conditional claims, no inference.
- [ ] Figures/tables from `sharedimp-experiments`; the parity numbers from
      `docs/specification.md` Section 15.
- [x] Zenodo DOIs for both packages at 0.1.0 (R: 10.5281/zenodo.24989316;
      Python: 10.5281/zenodo.24220840), recorded in both CITATION files.
      Mint a new version DOI if the paper ends up using a later release.

## 6. Decisions taken (with dates)

| date | decision |
|---|---|
| 2026-11-12 | Always residualize (no p-value / R² gate); keep negatives; fold-internal fit; paired per-split metrics. |
| 2026-11-13 | Full keeps the anchor in its original column position; Reduced = Full without it. |
| 2026-11-13 | Exactly collinear features: residual fixed at 0, column kept (learner study in spec §15.3). |
| 2026-11-13 | Constant detection by exact `max == min`, not a computed mean. |
| 2026-11-13 | Scores oriented greater-is-better; common column names; split-major row order. |
| 2026-11-13 | Direction diagnostic out of v0.1 (R Pearson-on-difference vs Python Spearman-on-prediction differ). |
| 2026-11-13 | Default metrics MSE / multinomial log loss; `on_error` default `"warn"`; both normative. |
| 2026-11-13 | Docker: `rocker/r-ver` base (no Bioconductor); `latest` only from `main`; semver tags from `vX.Y.Z`; manual runs publish only from `main` or a tag. |
| 2026-12-08 | sharedimp 0.1.0 on CRAN; `v0.1.0` tag on `0fddcba`; main continues as `0.1.0.9000`. |
| 2026-11-14 | Spec §8.2: R `min_n = 5` = ranger `min.node.size = 5` (split nodes with > 5 rows, leaves may hold 1 row); closest scikit-learn definition `min_samples_split=6, min_samples_leaf=1`, not `min_samples_leaf=5`; R/Python forests declared non-equivalent (in-bag draws vs distinct rows, tie-breaking). Documentation only; R default learner unchanged (experiments proposal, option 1). |
| 2026-11-13 | Rank-deficient OLS designs: no identity claim for arbitrary learners; coefficients are not unique and predictions off the training dependency depend on the solver; parity tests reproduce `lm.fit`'s column-order aliasing (Python test-only `AliasingOLS`), not merely a rank decision (`docs/parity/rank_deficiency.md`). |

## 7. Environment notes

- R is not on PATH; use `/home/koki/anaconda3/envs/sharedimp-dev/bin/Rscript`
  (R 4.4.3). `devtools::check()` fails there ("compile tools"); use
  `R CMD build` + `R CMD check` with the env's `bin` on PATH instead.
- Docker on this machine is the snap package with a root-owned socket and no
  passwordless sudo, so images are verified through GitHub Actions
  (`gh workflow run build_test_push.yml -f publish=false` for a build-only
  run).
- The Python package is installed editable in `../sharedimp-py/.venv`; running
  it uses that repository's working tree.
