# Project checklist

Status of the course requirements, with where the evidence lives. The course's
own requirement documents are in [`docs/course/`](docs/course/README.md).
Every item is complete as of the `v1.0.0` release.

## Required replacements

- [x] Replace the template title and description with the product identity.
      (`README.md`)
- [x] Identify intended users, supported decisions, and prohibited uses.
      (`docs/PRODUCT_CONTRACT.md`, `docs/MODEL_CARD.md`)
- [x] Complete the dataset card and product contract. (`docs/DATASET_CARD.md`,
      `docs/DATASET_CARD_CALIFORNIA.md`, `docs/PRODUCT_CONTRACT.md`)
- [x] Replace the example dataset configuration with project data adapters.
      (`configs/waze.toml`, `configs/california.toml`, `data/waze.py`,
      `data/california.py`)
- [x] Define at least one regression, one classification, and one unsupervised
      or representation-learning task when the domain supports them.
      (Waze churn classification, Waze segments and unusual users, California
      housing regression)
- [x] Explain every algorithm exclusion or incompatibility. (task-algorithm
      matrix in `docs/PRODUCT_CONTRACT.md`, ADR 0002)
- [x] Define leakage-resistant development and final-evaluation boundaries.
      (`split_supervised_task`, evaluation contract in `docs/PRODUCT_CONTRACT.md`)
- [x] Record individual and shared team ownership. (`docs/TEAM_OWNERSHIP.md`)

## Required implementation

- [x] Course algorithms are student-authored under
      `src/dsm_project/algorithms/student/` and entered through the registry.
- [x] Each student algorithm is compared against an analytic result, a trusted
      reference implementation, or both; agreement is tested, not assumed.
- [x] Reusable data, feature, experiment, evaluation, and service code is in
      `src/dsm_project/`.
- [x] Every applicable course algorithm runs through a documented interface.
      (`create_student_algorithm`, scikit-learn estimator API)
- [x] Trusted-library references are visibly distinguished from student code
      in source, results, notebooks, and the final presentation. (labeled
      "reference" or "trusted" in every notebook table; there is no oral
      presentation this term, and the README carries the story)
- [x] Training emits a versioned artifact with configuration and provenance.
      (`scripts/train_churn_model.py`, `docs/MODEL_CARD.md`)
- [x] The API validates inputs and reports model identity. (`service/churn.py`)
- [x] The user-facing interface answers a defined user need. (the API, and
      the Waze Retention Console for the PM: `app/`, `src/dsm_project/console/`,
      every page rendered in `tests/test_console.py`; README, "The Waze
      Retention Console")
- [x] Structured logs and operational metrics support failure diagnosis.
      (`docs/OPERATIONS.md`, `scripts/incident_drill.py`)

## Required evidence

- [x] Every project notebook tells one coherent, self-contained story about an
      algorithm or justified mixture of algorithms on the chosen data.
      (notebooks 01–10, each with its own data section, split, metric
      definitions and commented code; `notebooks/README.md`)
- [x] Every **STUDENT WORK** prompt from the guided template has been replaced
      with domain-specific reasoning, code, evidence, and conclusions. (no
      prompts remain, checked by `tests/test_repository_contract.py`; the
      unused template notebook and the course's reference notebooks were
      removed)
- [x] Student notebooks under `notebooks/` follow the case-study standard and
      call reusable project-package code on the configured dataset.
- [x] Each method report includes purposeful exploration, mathematical
      exposition, a baseline or trusted comparison, diagnostics, and limits.
- [x] Unit, property, differential, integration, API, and system tests cover
      relevant risks.
- [x] Project notebooks restart and run from top to bottom, from the
      repository root or from `notebooks/`. (executed by
      `tests/test_notebooks.py`)
- [x] CI passes from a clean clone. (`.github/workflows/quality.yml` on every
      push; re-checked from a fresh clone before the release)
- [x] Model-selection evidence retains losing candidates and baselines.
      (notebook 08)
- [x] Final-test evidence is produced only after selection is frozen.
      (notebook 08, one sealed-test evaluation)
- [x] Limitations, responsible use, rollback, and incident response are written.
      (`docs/MODEL_CARD.md`, `docs/OPERATIONS.md`)
- [x] The final release identifies source, data, configuration, and model versions.
      (the `v1.0.0` tag and GitHub release; `docs/RELEASE_NOTES.md`, "Identity
      of this release"; the tag is checked against the package version in
      `.github/workflows/release.yml` and `tests/test_repository_contract.py`)
