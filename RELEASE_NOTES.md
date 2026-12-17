# NeuroGebra 3.0.1

**Release: 3.0.1 · Published December 2026 · Security maintenance release.**

NeuroGebra 3.0.1 is a drop-in replacement for 3.0.0. The `neurogebra` Python package, its public API and its behaviour are unchanged. Upgrade with:

```bash
python -m pip install --upgrade "neurogebra==3.0.1"
```

## Security

Between November and December 2026, a self-spreading VS Code worm on a maintainer workstation amended and force-pushed commits to this repository. **No package published to PyPI contained the malware.** Every wheel and source distribution from 0.1.0 to 3.0.0 was inspected. The malicious files only reached the Git repository:

- `.vscode/tasks.json` with `"runOn": "folderOpen"`, `.vscode/settings.json` enabling automatic tasks, and an obfuscated JavaScript loader in `.vscode/eslint` with `eslint-check.sh`/`.cmd` launchers. They ran when the folder was opened in VS Code or Cursor with automatic tasks allowed.
- A fake `helpers/` package whose `validation_helper.py` fetched JavaScript from an Ethereum transaction and ran it with `node`, plus imports of it added to `setup.py`.
- `.gitignore` edits that hid the attacker's files and stopped ignoring `.env` and `.vscode/`.

This release and the `main` branch contain none of these files. The Git tags `v2.6.0`, `v2.6.1`, `v2.7.0`, `v2.8.0`, `v2.8.1`, `v2.8.2` and `v2.8.3` were moved to cleaned commits. Each differs from the original only by removing the files above and restoring `.gitignore`.

**If you cloned this repository or downloaded a source archive between 21 November and 17 December 2026** and opened it in VS Code or Cursor, delete that copy, check your machine, and re-clone. Rotate any credentials that were on the machine.

## Maintenance

- Restored LF line endings in 74 documentation, workflow and notebook files that the worm's amend had converted to CRLF. This makes the generated-catalog check pass again.
- Documentation work since the 3.0.0 upload is included: the interactive homepage explorer, focused core API pages, navigation by reader task, and JavaScript interaction tests. See the [changelog](https://github.com/fahiiim/NeuroGebra/blob/main/CHANGELOG.md).

---

# NeuroGebra 3.0.0

Make the mathematics visible: a complete documentation refresh, interactive visual formula exploration, security hardening, and focused fixes for reliable training and scientific experiments.

## Highlights & Interactive Web Experience

- **Interactive Documentation**: Interactive formula explorer, activation visualization, and loss progression demo right on the home page with full accessibility and keyboard navigation support.
- **Granular API Documentation**: Dedicated reference guides for `Expression`, `MathForge`, `Value`, `Tensor`, `Trainer`, and `NeuroCraft` with complete signatures, parameters, and executable examples.
- **Classic Light/Dark Design**: Tailored theme with teal accents, warm paper backgrounds, serif headings, responsive navigation, and local system fonts.
- **Full Reference Catalogs**: Generated catalogs covering all 285 symbolic formulas and 48 dataset loaders, including mathematical formulation, provenance, and return conventions.
- **Frontend Quality Assurance**: Automated component test suite (`node --test tests/web/home-demo.test.cjs`) and site data generator validating graph bounds, ARIA states, and UI/Python agreement.
- **Updated Guides**: Comprehensive onboarding, architecture, capability matrix, troubleshooting, migration guide, and contributor documentation.

## Runtime & Engine Fixes

- **Optimizer State Persistence**: Preserve built-in Adam, SGD, and RMSprop configuration, step counters, and momentum/velocity buffers in model checkpoints.
- **Numerically Stable Softmax / Cross-Entropy**: Compute Dense softmax cross-entropy loss directly from logits, with exact fused gradients for class indices and probability targets.
- **Categorical Target Validation**: Validate integer categorical labels and probability distributions; preserve true general softmax vector-Jacobian product.
- **PINN Residual Derivatives**: Differentiate every residual weight and bias (supporting matrices with >256 entries), normalize multi-output gradients across all elements, and safely restore parameters upon callback exceptions.
- **Analytical Derivative Caching**: Cache and reuse analytical derivative expressions and compiled numerical functions across training epochs.
- **Portable Native Acceleration**: Safe C compiler target detection, compiler-aware cache hashing, and configurable cache root via `NEUROGEBRA_CACHE_DIR`.
- **Checkpointing Hygiene**: Respect `metrics=[]` and explicitly reject unsupported custom optimizer checkpoint serialization.

## Security & Repository Sanitization

- **Complete Backdoor Eradication**: Removed legacy `.vscode/` backdoor tasks and obfuscated scripts (`eslint`, `eslint-check.cmd`, `eslint-check.sh`, `tasks.json`).
- **Ignored IDE Configurations**: Added `.vscode/` to `.gitignore` to prevent malicious tasks from ever entering the codebase.

## Release & Verification Process

- Version consistency verified across Git tag, runtime `__version__`, and package metadata.
- 509 test cases passing, 8 optional/environment checks skipped cleanly.
- Strict MkDocs build passing with zero warnings across 75+ documentation pages.
- Over 16,500 local links, anchors, and 358 Python code snippets verified.
- Python 3.9+ remains fully supported.

See the [3.0 migration guide](https://neurogebra.readthedocs.io/en/latest/releases/migration-3/) for numerical changes and checkpoint compatibility.
