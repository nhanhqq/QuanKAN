# Code verification

The test suite covers model geometry, the quantum circuit and readout, parameter counts, checkpoint selection, target isolation, and the paired comparison's split checks.

```bash
pytest -q
quankan-smoke
quankan-size
```

The smoke check runs two epochs on synthetic EEG trials with one held-out subject. It exercises source validation, checkpoint restoration, and one final test pass. The [machine-readable record](verification.json) summarizes these code checks.
