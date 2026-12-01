# Bonsai Low-Bit Lab: curated model-free references

- **Version:** 0.1.0
- **Release date:** 2026-12-01
- **Author:** Jeremy Shows · ForgeWire Labs
- **License:** Apache-2.0; see [`LICENSE`](LICENSE).

This release makes a small, inspectable selection of Bonsai Low-Bit Lab research code available. It contains synthetic recurrence/state references and offline packed-weight/selective-precision examples. It does not publish the full lab repository, its research history, or its runtime integrations.

## Included

- `scripts/brc/wi006/`: a synthetic Rust recurrence/state-lifecycle fixture, a separate arithmetic oracle, and source tests.
- `scripts/weight_space/pq2_synthetic_fixture.py`: a narrow synthetic PQ2_0 layout/patch fixture, not a general GGUF parser or real checkpoint editor.
- `scripts/weight_space/selective_precision_reference.py` and `selective_precision_v2.py`: offline mathematical and serialization references with tests; they do not load checkpoints or run inference.
- `scripts/weight_space/requirements-pytest.txt`: the pinned pytest runner dependency. Pytest is not bundled and retains its own license.

The exact 12 source paths and their SHA-256 digests are recorded in [`SOURCE-MANIFEST.json`](SOURCE-MANIFEST.json). Those files were copied from the reviewed private source tree at commit `518110a23cc7ee083f71004f37ae850af0c46b1d`; that private commit and its history are not included. The owner confirmed that the historical GitHub author name `DigitalHallucinations` and current name `Jeremy Shows` refer to the same personal account. This release uses the current attribution, Jeremy Shows · ForgeWire Labs.

## Limits

- No model weights, runtime binaries or patches, raw experiment captures, host logs, frozen prompts/token IDs/sidecars, live runners, credentials, or dataset files are included.
- This source does not reproduce the lab's historical Bonsai throughput measurements or host-reported Bonsai 2 runs.
- Synthetic checks and offline references do not establish model efficacy, answer correctness, or a quality gain.
- Tests are included but were not run during publication preparation. To run them, install the pinned Python test dependency and use pytest; run the Rust fixture with Cargo.
- Model and upstream runtime files remain with their respective publishers and their own terms.

## Citation

Please cite the versioned release using [`CITATION.cff`](CITATION.cff).
