# tests

The tests are plain scripts and need no test runner.

```bash
uv run python tests/test_bispectral.py
uv run python tests/test_passthrough.py
```

| File | Checks |
| --- | --- |
| `test_bispectral.py` | the multilinear path-tensor contraction against a direct stage-by-stage simulation, the exact daily integrator against a fine Euler integration, the monotone loss trace of the block-coordinate estimator and its out-of-sample recovery of a known synthetic cascade, complete monotonicity of the steady pass-through to order four and the convergence of the saturation clock to its fixed point |
| `test_passthrough.py` | the closed form of the single-atom pass-through model, recovery of a gamma reactivity spectrum, stability under noise, complete monotonicity and tilting |

Each script prints one line per check and ends with a summary line.

The loss-descent check uses fixed clocks, and synthetic recovery concerns predictions rather than unique physical
parameters. The clock test uses 40 iterations; production prediction uses eight. The integrator test covers a
single compartment with constant daily forcing, not exact integration of the continuously coupled train.
