# AGENTS.md

This file records the project rules that AI agents must follow.

## Project Background

- Read `README.md` for the project's scientific background, repository layout, and data naming conventions (notably the three-character block ID that encodes monkey/session/block).

## Project Language

- The default language for this project is English. Use English for documentation, code comments, and commit messages unless instructed otherwise.
- Chat interaction with the user defaults to the user's language (e.g., Chinese), while project files themselves remain in English.

## Git Commit

- Use single-line commit messages, e.g., `docs: polish README introduction in English`.

## Neuroscience Data Analysis Requirements

### Data Organization & Integrity
- Keep raw data read-only and never overwrite it; write all processed outputs to derived directories.
- Use consistent naming conventions for session metadata: subject, date, session, brain region, sampling rate, etc.
- Record and preserve acquisition parameters (sampling rate, electrode/channel info, filter settings, etc.).

### Preprocessing
- Specify filter parameters: band-pass frequency ranges for LFP/spike signals, and notch filtering for line noise.
- Remove motion artifacts and line noise, and document the methods used.
- For spike data, record the spike sorting/detection methods and parameters.

### Temporal Alignment & Synchronization
- Strictly align multimodal data (neural signals and behavior/motion capture) in time, and document the synchronization method.
- When sampling rates differ across modalities, define resampling/interpolation rules explicitly.

### Statistical Analysis
- Apply corrections for multiple comparisons (e.g., FDR, Bonferroni) and state the method used.
- Specify the statistical test, significance level, and sample size.

### Modeling & Validation
- Strictly separate training and test sets to avoid data leakage.
- Use cross-validation to evaluate model performance and document the split scheme.
- Fix random seeds to ensure reproducibility.

### Reproducibility
- Record software versions, dependencies, and key analysis parameters.
- Preserve preprocessing and analysis scripts to ensure results are reproducible.

## Naming Conventions

- Do not use uppercase for variable names; use `snake_case` for variables and functions. Reserve `UPPER_CASE` only for module-level constants.
- Notebook directories: use a zero-padded numeric prefix + underscore + lowercase `snake_case` name, with no spaces or dots (e.g., `02_ecog_preprocessing/`). Put human-readable titles only in the notebook markdown, not in folder names.
- Notebook files: use lowercase `snake_case.ipynb` (e.g., `ecog_prep_A0.ipynb`).

## Import Conventions

- When importing from `bmi_free`, always use the explicit `from bmi_free.<module> import <func>` form. Do not use `from bmi_free import *` or rely on re-exporting all names at the package level, because of name conflicts (e.g., `close_matlab_engine`) and optional dependencies (e.g., `viz.skeleton` requires MATLAB).

## Cortex Layout Assets

- `viz.cortex` reads only `viz/assets/cortex/layout_<version>.npz` and `montage_<version>.fif` at runtime; it never imports PyMuPDF.
- PyMuPDF is an optional dependency, used only by `python -m bmi_free.viz.cortex` to rebuild those assets from the source drawings (`pip install bmi_free[cortex-assets]`).
- Treat the `.npz` and `.fif` as generated artifacts: change them by editing the drawings and re-running the builder, never by hand.

## Interaction Style

- When the user asks a question in a questioning tone (e.g., "is there a way to...", "can we...", "有没有办法..."), do not immediately run commands or modify files. First explain the proposed approach/plan, then wait for the user to confirm before taking action.

## Other Rules

> Additional rules will be added as needed.