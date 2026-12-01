import copy
import json

import pytest

import selective_precision_reference as v1
import selective_precision_v2 as v2


def binding_fixture():
    value = {
        "schema": v2.BINDING_SCHEMA_ID,
        "version": 1,
        "original_runtime": {
            "repository": "PrismML-Eng/llama.cpp",
            "source_commit": v1.RUNTIME_SOURCE_COMMIT,
            "runtime_id": v1.RUNTIME_ID,
            "llama_dll_sha256": v1.LLAMA_DLL_SHA256,
            "ggml_dll_sha256": v1.GGML_DLL_SHA256,
        },
        "experimental_runtime": {
            "runtime_id": "wsp001-sp1a-0123456789ab",
            "source_patch_sha256": "1" * 64,
            "source_tree_sha256": "2" * 64,
            "compiler": "MSVC-19.44.35225",
            "build_config": "Release-x64-fp-strict-cpu-dl",
            "llama_dll_sha256": "3" * 64,
            "ggml_dll_sha256": "4" * 64,
            "ggml_base_dll_sha256": "6" * 64,
            "cpu_backend_dll_sha256": "5" * 64,
        },
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def test_v1_positive_contract_stays_unchanged():
    manifest, payload = v1.create_sidecar([(0, 0, 0.25)])
    assert v1.validate_manifest(manifest, payload) == [v1.CorrectionEntry(0, 0, 0.25)]


def test_v2_round_trip_retains_v1_numeric_contract():
    binding = binding_fixture()
    manifest, payload = v2.create_sidecar_v2(
        [(0, 0, 0.3333), (2559, 9215, -0.5)],
        binding_manifest=binding,
        correction_scale=1.25,
    )
    entries = v2.validate_manifest_v2(manifest, payload, binding)
    assert [(entry.input_index, entry.output_index) for entry in entries] == [(0, 0), (2559, 9215)]
    assert manifest["runtime"]["experimental_runtime"] == json.loads(binding)["experimental_runtime"]


def test_v2_rejects_binding_and_digest_tampering():
    binding = binding_fixture()
    manifest, payload = v2.create_sidecar_v2([(4, 9, 0.125)], binding_manifest=binding)
    altered_binding = binding.replace(b'"build_config":"Release', b'"build_config":"Debug', 1)
    with pytest.raises(v1.ContractError):
        v2.validate_manifest_v2(manifest, payload, altered_binding)
    changed = bytearray(payload)
    changed[-1] ^= 1
    with pytest.raises(v1.ContractError):
        v2.validate_manifest_v2(manifest, bytes(changed), binding)


@pytest.mark.parametrize("field", ["source_patch_sha256", "source_tree_sha256", "compiler", "build_config",
                                    "llama_dll_sha256", "ggml_dll_sha256", "ggml_base_dll_sha256",
                                    "cpu_backend_dll_sha256"])
def test_v2_rejects_unknown_runtime_identity(field):
    binding = json.loads(binding_fixture())
    binding["experimental_runtime"][field] = "" if field in {"compiler", "build_config"} else "unexpected"
    raw = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"
    with pytest.raises(v1.ContractError):
        v2.load_binding_manifest(raw)


def test_v2_rejects_v1_manifest_as_runtime_install_contract():
    binding = binding_fixture()
    manifest, payload = v1.create_sidecar([(1, 1, 0.5)])
    with pytest.raises(v1.ContractError):
        v2.validate_manifest_v2(manifest, payload, binding)


def test_v2_rejects_reordered_or_duplicate_records():
    binding = binding_fixture()
    with pytest.raises(v1.ContractError):
        v2.create_sidecar_v2([(1, 2, 0.5), (0, 2, 0.5)], binding_manifest=binding)
    with pytest.raises(v1.ContractError):
        v2.create_sidecar_v2([(1, 2, 0.5), (1, 2, 0.25)], binding_manifest=binding)


def test_v2_payload_count_and_bundle_limits():
    binding = binding_fixture()
    entries = ([(index, 0, 0.5) for index in range(v1.INPUT_DIM)] +
               [(index, 1, 0.5) for index in range(v1.MAX_ENTRIES - v1.INPUT_DIM)])
    manifest, payload = v2.create_sidecar_v2(entries, binding_manifest=binding)
    assert len(payload) == v1.MAX_PAYLOAD_BYTES
    assert len(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")) + 1 + len(payload) <= v1.MAX_BUNDLE_BYTES
    with pytest.raises(v1.ContractError):
        v2.create_sidecar_v2(entries + [(v1.MAX_ENTRIES, v1.MAX_ENTRIES, 0.5)], binding_manifest=binding)
