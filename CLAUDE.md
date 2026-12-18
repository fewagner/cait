# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`cait` is a Python package for raw data analysis of cryogenic solid-state detectors. Users import it as `import cait as ai` and the newer flexible API as `import cait.versatile as vai`.

## Architecture

There are two API layers that coexist:

1. **Classic API (`cait`)**: `DataHandler` (`cait/data_handler.py`) is bound to one HDF5 file and stores raw events plus all derived features in it. Raw data is grouped into `events`, `noise` and `testpulses`. Most of its methods are **not** in `data_handler.py`. They come from mixin classes in `cait/mixins/_data_handler_*.py` (`FitMixin`, `FeaturesMixin`, `TriggerCollectionMixin`, `SimulateMixin`, …). Look there when searching for a `dh.<method>`. The mixins delegate to the thematic utility subpackages (`filter`, `fit`, `features`, `trigger`, `data`, `calibration`, `cuts`, `simulate`, `models`, `datasets`, …).

2. **Versatile API (`cait/versatile`)**: a composable, file-format-agnostic layer built from:
   - **Data sources** (`datasources/`): hardware-triggered `.rdt`/`.par` files, continuous streams (`stream/`: VDAQ2, VDAQ3, CSMPL, mock, sum, created via `factory.py`) and simulations.
   - **Iterators** (`iterators/`, base `IteratorBaseClass`): yield events (optionally in batches) from data sources or pulse simulations. `with_processing(f)` maps iterators through functions `f`, and iterators can be added (`IteratorCollection`).
   - **Event functions** (`eventfunctions/`, base `FncBaseClass`): `processing/` functions transform events (e.g. `RemoveBaseline`, `OptimumFiltering`); `scalarfunctions/` reduce an event to features (e.g. `FitBaseline`, `OFPulseHeight`, `TemplateFit`).
   - **Analysis objects** (`analysisobjects/`): `SEV`, `NPS`, `OF`, energy calibration and so on, built on `ArrayWithBenefits`.
   - **`functions/`**: `apply(f, iterator)` (multiprocessing via `multiprocess`; batches are resolved transparently), file helpers, and stream triggering (`trigger/`: `trigger_of`, `trigger_zscore`).
   - **`plot/`**: backend-agnostic plotting (`backends/`: matplotlib, plotly, uniplot) with basic and high-level viewers.

   Many newer `DataHandler` methods (e.g. `dh.trigger_of`, `dh.apply_ofilter`, `dh.apply_template_fit`) are thin wrappers that extract event iterators from the `DataHandler`, apply (versatile) functions to them, and save the results to the `DataHandler` (see `dh.get_event_iterator`, `dh.set`, `vai.apply`). These newer methods replace deprecated predecessors.

## Design philosophy (from `docs/source/contributing.rst`)

- **Building blocks first, mixins second.** Abstract the problem as far as is reasonable and solve it with a reusable function in `cait.versatile`. Then expose it to users through a thin `DataHandler` mixin method. Do not write the logic directly inside a mixin.
- **Reuse, don't duplicate.** Before writing anything, check `cait.versatile` for an existing building block: file and stream access, event iterators, baseline handling, timestamp coincidences, plotting, multiprocessing (`vai.apply`). Never add another file reader, multiprocessing loop or plotting helper. If an existing block is insufficient, improve that block so every caller benefits.
- The long-term goal is for all of `cait` to rest on tested `cait.versatile` building blocks. The legacy mixin code is poorly covered by tests and gains coverage indirectly when it is rebased onto building blocks.
- Fewer input arguments to functions and classes are preferred.
- Avoid hard coupling within the code base.

## Testing

- Tests are **mandatory** for new features, as far as is reasonable. Place them under `tests/`, mirroring the package structure (e.g. `tests/versatile/`). Files and functions use the `test_` prefix. Assert known outputs for known inputs, and use `pytest.raises` to check input validation.
- **Bug fixes are test-first:** write a test that reproduces the bug, confirm that it fails, fix the bug, then confirm that it passes.

## Code style

- Follow PEP8: `lower_snake_case` for functions and variables, `CamelCase` for classes. Prefer numpy vectorisation over C-style loops, and never use global variables.
- Use descriptive names (`recoil_energy`, not `E_r`). Established abbreviations such as `sev`, `nps`, `of` and `bl` are fine.
- Use type hints on public signatures.
- Comment algorithmic blocks every few lines to explain what happens.
- Every function and class needs a reStructuredText docstring (`:param:`/`:type:`/`:return:`/`:rtype:`) covering all arguments. Include a short `**Example:**` code block where feasible, and an image when the function produces plots. Sphinx renders these docstrings into the docs.
- All added features and fixed bugs have to be mentioned in `docs/source/changelog.rst` under the 'develop' heading. Backwards-incompatible changes need a changelog note in the docstring plus an instructive warning or exception. A renamed function keeps its old name, with a deprecation warning, until the next-but-one release.
- Deviating from these rules is acceptable only when it clearly improves usability or readability. Extra effort or personal habit is not a reason to deviate.

## Git usage
- Make atomic commits
- Use conventional commits guidelines (especially prefixes) for commit messages.