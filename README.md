# Bonsai Low-Bit Lab: curated model-free references

- **Version:** 0.1.1
- **Release date:** 2026-12-02
- **Previous release:** [v0.1.0](https://github.com/ForgeWireLabs/bonsai-low-bit-lab/releases/tag/v0.1.0) · 2026-12-01
- **Author:** Jeremy Shows · ForgeWire Labs
- **License:** Apache-2.0; see [`LICENSE`](LICENSE).

This curated Apache-2.0 source snapshot makes a small, inspectable selection of Bonsai Low-Bit Lab research code available. The associated [ongoing technical report](https://forgewirelabs.com/engineering/bonsai-low-bit-lab/) is not peer reviewed. The snapshot is not a reproduction package for its historical live experiments. It contains synthetic recurrence/state references and offline packed-weight/selective-precision examples. It does not publish the full lab repository, its research history, or its runtime integrations.

## Included

- `scripts/brc/wi006/`: a synthetic Rust recurrence/state-lifecycle fixture, a separate arithmetic oracle, and source tests.
- `scripts/weight_space/pq2_synthetic_fixture.py`: a narrow synthetic PQ2_0 layout/patch fixture, not a general GGUF parser or real checkpoint editor.
- `scripts/weight_space/selective_precision_reference.py` and `selective_precision_v2.py`: offline mathematical and serialization references with tests; they do not load checkpoints or run inference.
- `scripts/weight_space/requirements-pytest.txt`: the pinned pytest runner dependency. Pytest is not bundled and retains its own license.

The exact 12 source paths and SHA-256 digests of their committed Git blob bytes are recorded in [`SOURCE-MANIFEST.json`](SOURCE-MANIFEST.json). Checkout line-ending conversion can change file hashes; verify the committed bytes, not a platform-transformed working copy. The original v0.1.0 files were copied from the reviewed private source tree at commit `518110a23cc7ee083f71004f37ae850af0c46b1d`; that private commit and its history are not included. For v0.1.1, one test file is adapted to the public package scope; the other eleven source files and LICENSE are unchanged. The adaptation and updated digest are recorded in the manifest. The owner reports that `DigitalHallucinations`, ForgeWire Labs and `Jeremy Shows` were successive names of the same personal GitHub account; this is owner-reported history, not independently verified provenance. The current attribution is Jeremy Shows · ForgeWire Labs. The owner selected Apache-2.0 for the curated source; a preparation scan found no existing copyright, license or SPDX headers in the selected files, but this was not a comprehensive authorship or rights audit. Third-party model and runtime artifacts are not included or relicensed.

## Limits

- No model weights, runtime binaries or patches, raw experiment captures, host logs, frozen prompts/token IDs/sidecars, live runners, credentials, or dataset files are included.
- This source does not reproduce the lab's historical Bonsai throughput measurements or host-reported Bonsai 2 runs.
- Synthetic checks and offline references do not establish model efficacy, answer correctness, or a quality gain.
- Tests were included but not run during v0.1.0 publication preparation. An initial clean-checkout verification of the metadata-only v0.1.1 candidate reported 61 Python tests passed and one failed because an internal JSON schema was outside the approved package scope; offline Cargo passed 20/20 and CFF validation passed. The subsequent candidate separates the self-contained reference-validator test from the schema-conformance test, which explicitly skips when that schema is absent. A fresh clean checkout of candidate commit `23b591e963a7b26986f677ce3d8213d3421b2d85` (tree `3d2cd77b2469922e78359f1454c9d7e0c85696a9`) verified all 12 committed-blob manifest digests, passed 62 Python tests with one explicitly skipped internal-schema test (Python 3.12.4, pytest 9.0.3), passed 20 offline Rust unit tests with zero doctests (Cargo/rustc 1.96.0), and passed CFF 1.2.0 validation (cffconvert 2.0.0 and direct schema validation). The excluded schema test was not run; no schema conformance, live inference parity, or model efficacy is claimed.
- Model and upstream runtime files remain with their respective publishers and their own terms.

## Verify the curated snapshot

From a fresh checkout of the exact candidate commit or published tag, with Python 3 and a Rust/Cargo toolchain available:

```sh
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install -r scripts/weight_space/requirements-pytest.txt
python -m pytest -q scripts/brc/wi006 scripts/weight_space
cargo test --offline --manifest-path scripts/brc/wi006/Cargo.toml
```

To check the 12 source digests without relying on checkout line endings, run from the repository root:

```sh
python -c "import json,hashlib,subprocess; m=json.load(open('SOURCE-MANIFEST.json',encoding='utf-8')); bad=[f['path'] for f in m['files'] if hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+f['path']])).hexdigest()!=f['sha256']]; print('manifest mismatches:',bad); raise SystemExit(bool(bad))"
```

The v0.1.0 manifest recorded hashes matching CRLF-transformed bytes rather than the exact LF Git blobs (12/12). This v0.1.1 release corrects the manifest hash basis without rewriting the v0.1.0 tag. One public test file is separately adapted as described above; no reference implementation is changed. These checks do not execute models, download weights, validate historical performance, or reproduce research results.

## v0.1.1 release notes

- Corrected all 12 manifest SHA-256 values to cover exact committed Git blob bytes. The v0.1.0 values matched line-ending-converted bytes.
- Adapted the public test to separate standalone reference validation from internal schema conformance. Because the internal schema is excluded, its schema-only test explicitly skips and is not counted as a pass.
- The qualified candidate recorded 62 Python passes and one explicit skip, 20 offline Rust passes with zero doctests, and CFF 1.2.0 validation.
- This release changes release metadata only. All 12 source files and LICENSE are byte-identical to qualified candidate 23b591e963a7b26986f677ce3d8213d3421b2d85; the reference implementations and source scope are unchanged.

## Citation

Please cite the versioned release using [`CITATION.cff`](CITATION.cff).
