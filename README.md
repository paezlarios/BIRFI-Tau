# tcspc_lifetime

Fluorescence lifetimes from TCSPC decays, with the instrument response function (IRF)
extracted blindly from a monoexponential decay (BIRFI, Gómez-Sánchez *et al.*, Biophys. Rep.
4, 100155, 2024) and the λ–m approach. Built to be called by a GUI for batch processing.
The full specification is `docs/SPECIFICATION.md`.

## Status: version 0.4.2 — build steps 1–3

- **Per-decay mode** (step 1): the IRF comes from the decay being fitted.
- **Calibration mode** (steps 2–3): the IRF comes from N repetitions of a calibration dye.
  Mismatched repetitions (a different sample) are detected blindly and excluded; λ and m
  are chosen by leaving one repetition out; the IRF is extracted from the sum. Samples are
  fitted with 1–3 exponentials plus shift, scatter and offset, each fixable, with ranges
  and a fitting interval, by Poisson maximum likelihood. Every parameter gets a
  statistical error, a jackknife IRF error and their combination.
- **Validation** of the calibration methods: `validation/README.md`.
- **Not yet:** quality flags (step 4).

## Install and test

Python 3.9 or later (tested on 3.10–3.13). From a clone of this repository:

    pip install -e ".[test]"            # the library and pytest
    pip install -e ".[test,examples]"   # also matplotlib and Jupyter, for the walkthrough
    pytest              # fast tests (under a minute)
    pytest -m slow -s   # error-bar coverage and 20-decay recovery (about 10 minutes)

## Use

    from tcspc_lifetime import read_decay, build_calibration, Model, Parameter, run_batch

    calibration = build_calibration([read_decay(p) for p in calibration_paths])
    model = Model(2, lifetimes_ns=[Parameter(lower=0.2, upper=1.8), Parameter(lower=1.8, upper=8)])
    results = run_batch([read_decay(p) for p in sample_paths], calibration, model)
    results[0].value("tau_1_ns"), results[0].error("tau_1_ns")
    payload = results[0].to_dict()        # JSON-safe, for the GUI

`examples/walkthrough.ipynb` runs the whole workflow on simulated example data with known
true values (`examples/data/`, made by `examples/make_example_data.py`), then on measured
decays of three dyes in solution (`examples/data/measured/`).

All times are in ns; every result field name carries its unit.

## Repository layout

| Folder | Contents |
|---|---|
| `src/tcspc_lifetime/` | the library (the only code that is installed) |
| `tests/` | fast tests; `pytest -m slow` adds the long simulations |
| `examples/` | the walkthrough notebook, its simulated data and measured dye data |
| `validation/` | the simulation study behind the calibration methods |
| `docs/` | the specification (`SPECIFICATION.md`), the verification guide, and `FILES.md`, a guide to every file |
| `reference/` | the BIRFI work the library was built from; source of the regression numbers |

Changes are listed in `CHANGELOG.md`. Each released version is tagged (`v0.3.1`, ...);
applications that embed the library, such as TACO, copy a tagged version unmodified.

## Licence

Copyright © 2026 the tcspc_lifetime authors.

This library is free software: you can redistribute it and/or modify it under the terms of
the GNU General Public License as published by the Free Software Foundation, either version 3
of the License, or (at your option) any later version (`GPL-3.0-or-later`; full text in
`LICENSE`). It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

In short: you may use, study, modify and share it, also for commercial purposes, but any
program you distribute that includes it must be released under the GPL too, with its source.

The BIRFI method is by Gómez-Sánchez *et al.*, Biophys. Rep. 4, 100155 (2024),
[doi:10.1016/j.bpr.2024.100155](https://doi.org/10.1016/j.bpr.2024.100155); please cite
that paper when you publish results obtained with this library. The library's code is an
independent implementation; the transcriptions of the paper's own MATLAB code in
`reference/` keep the authors' terms (see `reference/README.md`).
