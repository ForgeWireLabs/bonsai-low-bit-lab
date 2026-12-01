"""Offline-only reference contract for sparse folded-basis corrections.

This module contains no runtime bindings, model access, adapter installation, or
checkpoint I/O. Its transforms and sparse operations are small synthetic
references for the SP-0 architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
from typing import Iterable, Sequence


SCHEMA_ID = "wsp001-selective-precision-sidecar-v1"
VERSION = 1
SERIALIZATION = "canonical-json+binary-payload-v1"

BASE_MODEL_SHA256 = "d406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409"
RUNTIME_SOURCE_COMMIT = "a15369706017f177cae8aa40b6b8592259a48806"
RUNTIME_ID = "prism-b10828-a153697"
LLAMA_DLL_SHA256 = "3977f17cadb7ecd4f2deaa3601d94c6d0f3ee50159a818d12765d2905585817f"
GGML_DLL_SHA256 = "3fc8af6f1137020e97549566c064ff734274961215a6f9417ea83764b2699a4b"

TENSOR_NAME = "blk.0.ffn_up.weight"
TENSOR_SEMANTIC_NAME = "qwen35.block.0.ffn_up"
INPUT_DIM = 2560
OUTPUT_DIM = 9216
BASE_TYPE = "PQ2_0"
BASE_TYPE_ID = 142
TRANSFORM_ID = "prism.hadamard.v2.normalized-sylvester-walsh-hadamard"
TRANSFORM_WIDTH = 512
SIGN_VECTOR_SHA256_I32LE = "dc104fe14abf3bff3fd1998e53e5ee02ba9ecae1d228644712c47e426f0d8b59"

ENTRY_BYTES = 10  # uint32 input, uint32 output, IEEE-754 binary16 value
MAX_ENTRIES = 4096
MAX_PAYLOAD_BYTES = ENTRY_BYTES * MAX_ENTRIES
MAX_BUNDLE_BYTES = 64 * 1024
MAX_ABS_ENTRY_VALUE = 1.0
MAX_ABS_SCALE = 8.0


class ContractError(ValueError):
    """A malformed or incompatible synthetic sidecar contract."""


@dataclass(frozen=True)
class CorrectionEntry:
    input_index: int
    output_index: int
    value: float


def _f32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, TypeError, ValueError, struct.error) as exc:
        raise ContractError("value cannot be represented as float32") from exc


def _finite_f32(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a finite number")
    result = _f32(value)
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite in float32")
    return result


def _float16(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a finite number")
    try:
        result = struct.unpack("<e", struct.pack("<e", float(value)))[0]
    except (OverflowError, TypeError, ValueError, struct.error) as exc:
        raise ContractError(f"{label} cannot be represented as float16") from exc
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite in float16")
    if abs(result) > MAX_ABS_ENTRY_VALUE:
        raise ContractError(f"{label} exceeds the maximum absolute entry value")
    return result


def normalized_signed_hadamard(values: Sequence[float], signs: Sequence[int],
                                block_width: int) -> list[float]:
    """Apply the pinned input ordering using the source's float32 FWHT order.

    Each block computes ``H @ (signs * values)`` with normalized Sylvester H.
    Blocks are independent and remain in increasing input order. This supports
    small deterministic synthetic fixtures; it does not access model metadata.
    """
    if type(block_width) is not int or block_width <= 0 or block_width & (block_width - 1):
        raise ContractError("Hadamard width must be a positive power of two")
    if not isinstance(values, (list, tuple)) or not values or len(values) % block_width:
        raise ContractError("input length must be a non-empty multiple of the Hadamard width")
    if not isinstance(signs, (list, tuple)) or len(signs) != len(values):
        raise ContractError("sign vector length must equal input length")
    if any(type(sign) is not int or sign not in (-1, 1) for sign in signs):
        raise ContractError("sign values must be integer -1 or +1")

    root = _f32(math.sqrt(float(block_width)))
    scale = _f32(1.0 / root)
    result: list[float] = []
    for start in range(0, len(values), block_width):
        block = []
        for offset in range(block_width):
            value = _finite_f32(values[start + offset], "transform input")
            signed = _f32(value * signs[start + offset])
            block.append(_f32(signed * scale))

        length = 1
        while length < block_width:
            for i in range(0, block_width, 2 * length):
                for j in range(length):
                    u = block[i + j]
                    v = block[i + length + j]
                    block[i + j] = _f32(u + v)
                    block[i + length + j] = _f32(u - v)
            length *= 2
        result.extend(block)
    return result


def _entry(value: CorrectionEntry | tuple[int, int, float]) -> CorrectionEntry:
    if isinstance(value, CorrectionEntry):
        return value
    if isinstance(value, tuple) and len(value) == 3:
        return CorrectionEntry(value[0], value[1], value[2])
    raise ContractError("each entry must contain input index, output index, and value")


def encode_entries(entries: Iterable[CorrectionEntry | tuple[int, int, float]], *,
                   input_dim: int = INPUT_DIM,
                   output_dim: int = OUTPUT_DIM) -> bytes:
    """Encode sorted COO entries as packed little-endian uint32,uint32,float16."""
    if type(input_dim) is not int or type(output_dim) is not int or input_dim <= 0 or output_dim <= 0:
        raise ContractError("matrix dimensions must be positive integers")
    packed = bytearray()
    previous: tuple[int, int] | None = None
    count = 0
    for raw in entries:
        item = _entry(raw)
        if type(item.input_index) is not int or type(item.output_index) is not int:
            raise ContractError("entry coordinates must be integers")
        if not 0 <= item.input_index < input_dim or not 0 <= item.output_index < output_dim:
            raise ContractError("entry coordinate is outside the matrix bounds")
        key = (item.output_index, item.input_index)
        if previous is not None and key <= previous:
            raise ContractError("entries must be strictly sorted by output then input, without duplicates")
        value = _float16(item.value, "entry value")
        packed.extend(struct.pack("<IIe", item.input_index, item.output_index, value))
        previous = key
        count += 1
        if count > MAX_ENTRIES:
            raise ContractError("entry count exceeds the version-1 limit")
    if len(packed) > MAX_PAYLOAD_BYTES:
        raise ContractError("payload exceeds the version-1 byte limit")
    return bytes(packed)


def decode_entries(payload: bytes, entry_count: int, *,
                   input_dim: int = INPUT_DIM,
                   output_dim: int = OUTPUT_DIM) -> list[CorrectionEntry]:
    if not isinstance(payload, bytes):
        raise ContractError("payload must be bytes")
    if type(entry_count) is not int or not 0 <= entry_count <= MAX_ENTRIES:
        raise ContractError("entry count is outside the version-1 limit")
    if len(payload) != entry_count * ENTRY_BYTES or len(payload) > MAX_PAYLOAD_BYTES:
        raise ContractError("payload length does not match entry count")
    result = []
    previous: tuple[int, int] | None = None
    for offset in range(0, len(payload), ENTRY_BYTES):
        input_index, output_index, value = struct.unpack_from("<IIe", payload, offset)
        if input_index >= input_dim or output_index >= output_dim:
            raise ContractError("payload coordinate is outside the matrix bounds")
        if not math.isfinite(value) or abs(value) > MAX_ABS_ENTRY_VALUE:
            raise ContractError("payload value is non-finite or outside the allowed range")
        key = (output_index, input_index)
        if previous is not None and key <= previous:
            raise ContractError("payload entries are duplicated or not in canonical order")
        result.append(CorrectionEntry(input_index, output_index, value))
        previous = key
    return result


def _canonical_json(value: dict) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ContractError("manifest is not canonical JSON data") from exc


def _copy_manifest(manifest: dict) -> dict:
    return json.loads(_canonical_json(manifest).decode("utf-8"))


def _seal_digests(manifest: dict, payload: bytes) -> None:
    digests = manifest["digests"]
    digests["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    without_manifest_and_bundle = _copy_manifest(manifest)
    without_manifest_and_bundle["digests"].pop("manifest_sha256", None)
    without_manifest_and_bundle["digests"].pop("bundle_sha256", None)
    digests["manifest_sha256"] = hashlib.sha256(
        _canonical_json(without_manifest_and_bundle)
    ).hexdigest()

    without_bundle = _copy_manifest(manifest)
    without_bundle["digests"].pop("bundle_sha256", None)
    digests["bundle_sha256"] = hashlib.sha256(
        _canonical_json(without_bundle) + b"\n" + payload
    ).hexdigest()


def create_sidecar(entries: Iterable[CorrectionEntry | tuple[int, int, float]], *,
                   enabled: bool = True,
                   correction_scale: float = 1.0) -> tuple[dict, bytes]:
    """Create a pinned v1 manifest and synthetic binary payload with digests."""
    if type(enabled) is not bool:
        raise ContractError("enabled must be a boolean")
    scale = _finite_f32(correction_scale, "correction scale")
    if abs(scale) > MAX_ABS_SCALE:
        raise ContractError("correction scale exceeds the version-1 limit")
    payload = encode_entries(entries)
    decoded = decode_entries(payload, len(payload) // ENTRY_BYTES)
    no_op = not decoded or scale == 0.0 or all(item.value == 0.0 for item in decoded)

    manifest = {
        "schema": SCHEMA_ID,
        "version": VERSION,
        "serialization": SERIALIZATION,
        "base_model": {"sha256": BASE_MODEL_SHA256},
        "runtime": {
            "repository": "PrismML-Eng/llama.cpp",
            "source_commit": RUNTIME_SOURCE_COMMIT,
            "runtime_id": RUNTIME_ID,
            "llama_dll_sha256": LLAMA_DLL_SHA256,
            "ggml_dll_sha256": GGML_DLL_SHA256,
        },
        "target": {
            "semantic_name": TENSOR_SEMANTIC_NAME,
            "tensor_name": TENSOR_NAME,
            "shape_gguf": [INPUT_DIM, OUTPUT_DIM],
            "axis_0": "input_features",
            "axis_1": "output_features",
            "orientation": "ggml_ne0_input_ne1_output",
            "base_type": BASE_TYPE,
            "base_type_id": BASE_TYPE_ID,
            "coordinate_order": "input_index_then_output_index",
            "index_base": 0,
            "operation": "y[output_index] += delta[output_index,input_index] * x_folded[input_index]",
        },
        "transform": {
            "id": TRANSFORM_ID,
            "block_width": TRANSFORM_WIDTH,
            "normalization": "1/sqrt(512)",
            "axis": "input-last-dimension",
            "sign_mode": "explicit",
            "sign_vector_width": INPUT_DIM,
            "sign_vector_sha256_i32le": SIGN_VECTOR_SHA256_I32LE,
        },
        "numeric": {
            "correction_storage_dtype": "float16-le",
            "correction_input_dtype": "float32-pre-PQ2_0-activation-quantization",
            "correction_accumulation_dtype": "float32",
            "correction_scale": scale,
            "operation_order": "float32(float16(value)*float32(scale)); float32(term*x_folded); sorted sequential float32 add",
        },
        "payload": {
            "encoding": "u32le-input-u32le-output-f16le",
            "entry_count": len(decoded),
            "record_bytes": ENTRY_BYTES,
            "payload_bytes": len(payload),
            "max_entries": MAX_ENTRIES,
            "max_payload_bytes": MAX_PAYLOAD_BYTES,
            "max_bundle_bytes": MAX_BUNDLE_BYTES,
            "max_abs_entry_value": MAX_ABS_ENTRY_VALUE,
            "max_abs_scale": MAX_ABS_SCALE,
        },
        "application": {"enabled": enabled, "no_op": no_op},
        "digests": {
            "payload_sha256": "",
            "manifest_sha256": "",
            "bundle_sha256": "",
        },
    }
    _seal_digests(manifest, payload)
    validate_manifest(manifest, payload)
    return manifest, payload


def _require_object(value: object, expected_keys: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ContractError(f"{label} fields do not match the closed v1 schema")
    return value


def validate_manifest(manifest: dict, payload: bytes) -> list[CorrectionEntry]:
    """Fail-closed validation; returns entries only after all identity/digest checks."""
    top = _require_object(manifest, {
        "schema", "version", "serialization", "base_model", "runtime", "target",
        "transform", "numeric", "payload", "application", "digests",
    }, "manifest")
    if top["schema"] != SCHEMA_ID or type(top["version"]) is not int or top["version"] != VERSION:
        raise ContractError("schema identifier or version is unsupported")
    if top["serialization"] != SERIALIZATION:
        raise ContractError("serialization identifier is unsupported")

    base = _require_object(top["base_model"], {"sha256"}, "base_model")
    if base["sha256"] != BASE_MODEL_SHA256:
        raise ContractError("base-model SHA-256 does not match the immutable pinned checkpoint")

    runtime = _require_object(top["runtime"], {
        "repository", "source_commit", "runtime_id", "llama_dll_sha256", "ggml_dll_sha256",
    }, "runtime")
    expected_runtime = {
        "repository": "PrismML-Eng/llama.cpp",
        "source_commit": RUNTIME_SOURCE_COMMIT,
        "runtime_id": RUNTIME_ID,
        "llama_dll_sha256": LLAMA_DLL_SHA256,
        "ggml_dll_sha256": GGML_DLL_SHA256,
    }
    if runtime != expected_runtime:
        raise ContractError("runtime source or binary identity mismatch")

    target = _require_object(top["target"], {
        "semantic_name", "tensor_name", "shape_gguf", "axis_0", "axis_1", "orientation",
        "base_type", "base_type_id", "coordinate_order", "index_base", "operation",
    }, "target")
    expected_target = {
        "semantic_name": TENSOR_SEMANTIC_NAME,
        "tensor_name": TENSOR_NAME,
        "shape_gguf": [INPUT_DIM, OUTPUT_DIM],
        "axis_0": "input_features",
        "axis_1": "output_features",
        "orientation": "ggml_ne0_input_ne1_output",
        "base_type": BASE_TYPE,
        "base_type_id": BASE_TYPE_ID,
        "coordinate_order": "input_index_then_output_index",
        "index_base": 0,
        "operation": "y[output_index] += delta[output_index,input_index] * x_folded[input_index]",
    }
    if target != expected_target:
        raise ContractError("tensor semantic name, shape, orientation, or indexing mismatch")

    transform = _require_object(top["transform"], {
        "id", "block_width", "normalization", "axis", "sign_mode", "sign_vector_width",
        "sign_vector_sha256_i32le",
    }, "transform")
    expected_transform = {
        "id": TRANSFORM_ID,
        "block_width": TRANSFORM_WIDTH,
        "normalization": "1/sqrt(512)",
        "axis": "input-last-dimension",
        "sign_mode": "explicit",
        "sign_vector_width": INPUT_DIM,
        "sign_vector_sha256_i32le": SIGN_VECTOR_SHA256_I32LE,
    }
    if transform != expected_transform:
        raise ContractError("folded-basis transform identity mismatch")

    numeric = _require_object(top["numeric"], {
        "correction_storage_dtype", "correction_input_dtype", "correction_accumulation_dtype",
        "correction_scale", "operation_order",
    }, "numeric")
    if (numeric["correction_storage_dtype"] != "float16-le"
            or numeric["correction_input_dtype"] != "float32-pre-PQ2_0-activation-quantization"
            or numeric["correction_accumulation_dtype"] != "float32"
            or numeric["operation_order"] != "float32(float16(value)*float32(scale)); float32(term*x_folded); sorted sequential float32 add"):
        raise ContractError("correction dtype or accumulation contract mismatch")
    scale = _finite_f32(numeric["correction_scale"], "correction scale")
    if abs(scale) > MAX_ABS_SCALE:
        raise ContractError("correction scale exceeds the version-1 limit")

    payload_info = _require_object(top["payload"], {
        "encoding", "entry_count", "record_bytes", "payload_bytes", "max_entries",
        "max_payload_bytes", "max_bundle_bytes", "max_abs_entry_value", "max_abs_scale",
    }, "payload")
    count = payload_info["entry_count"]
    if type(count) is not int or not 0 <= count <= MAX_ENTRIES:
        raise ContractError("entry count exceeds the version-1 limit")
    if payload_info != {
        "encoding": "u32le-input-u32le-output-f16le",
        "entry_count": count,
        "record_bytes": ENTRY_BYTES,
        "payload_bytes": count * ENTRY_BYTES,
        "max_entries": MAX_ENTRIES,
        "max_payload_bytes": MAX_PAYLOAD_BYTES,
        "max_bundle_bytes": MAX_BUNDLE_BYTES,
        "max_abs_entry_value": MAX_ABS_ENTRY_VALUE,
        "max_abs_scale": MAX_ABS_SCALE,
    }:
        raise ContractError("payload encoding or declared limits mismatch")
    if not isinstance(payload, bytes) or len(payload) != count * ENTRY_BYTES:
        raise ContractError("payload byte length does not match the declared entry count")
    entries = decode_entries(payload, count)

    application = _require_object(top["application"], {"enabled", "no_op"}, "application")
    if type(application["enabled"]) is not bool or type(application["no_op"]) is not bool:
        raise ContractError("enabled and no_op must be explicit booleans")
    actual_no_op = not entries or scale == 0.0 or all(item.value == 0.0 for item in entries)
    if application["no_op"] is not actual_no_op:
        raise ContractError("explicit no_op state disagrees with stored values and scale")

    digests = _require_object(top["digests"], {
        "payload_sha256", "manifest_sha256", "bundle_sha256",
    }, "digests")
    for name, digest in digests.items():
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ContractError(f"{name} must be a lowercase SHA-256 hex digest")
    if hashlib.sha256(payload).hexdigest() != digests["payload_sha256"]:
        raise ContractError("payload digest mismatch")

    without_manifest_and_bundle = _copy_manifest(top)
    without_manifest_and_bundle["digests"].pop("manifest_sha256")
    without_manifest_and_bundle["digests"].pop("bundle_sha256")
    expected_manifest_digest = hashlib.sha256(_canonical_json(without_manifest_and_bundle)).hexdigest()
    if expected_manifest_digest != digests["manifest_sha256"]:
        raise ContractError("manifest digest mismatch")

    without_bundle = _copy_manifest(top)
    without_bundle["digests"].pop("bundle_sha256")
    expected_bundle_digest = hashlib.sha256(
        _canonical_json(without_bundle) + b"\n" + payload
    ).hexdigest()
    if expected_bundle_digest != digests["bundle_sha256"]:
        raise ContractError("bundle digest mismatch")
    if len(_canonical_json(top)) + 1 + len(payload) > MAX_BUNDLE_BYTES:
        raise ContractError("serialized sidecar exceeds the version-1 total byte limit")
    return entries


def apply_sparse_entries(base_output: Sequence[float], folded_input: Sequence[float],
                         entries: Sequence[CorrectionEntry], correction_scale: float,
                         *, enabled: bool) -> list[float]:
    """Apply sorted FP16 entries to a synthetic FP32 output in declared order."""
    if type(enabled) is not bool:
        raise ContractError("enabled must be a boolean")
    output = [_finite_f32(value, "base output") for value in base_output]
    folded = [_finite_f32(value, "folded input") for value in folded_input]
    scale = _finite_f32(correction_scale, "correction scale")
    if abs(scale) > MAX_ABS_SCALE:
        raise ContractError("correction scale exceeds the version-1 limit")
    checked: list[CorrectionEntry] = []
    previous: tuple[int, int] | None = None
    for raw in entries:
        item = _entry(raw)
        if (type(item.input_index) is not int or type(item.output_index) is not int
                or not 0 <= item.input_index < len(folded)
                or not 0 <= item.output_index < len(output)):
            raise ContractError("entry coordinate is outside the supplied vector bounds")
        key = (item.output_index, item.input_index)
        if previous is not None and key <= previous:
            raise ContractError("entries must be strictly sorted by output then input")
        value = _float16(item.value, "entry value")
        checked.append(CorrectionEntry(item.input_index, item.output_index, value))
        previous = key

    # Skip arithmetic for all no-op states so even signed-zero base values keep
    # their original FP32 bit pattern.
    if not enabled or scale == 0.0 or not checked or all(item.value == 0.0 for item in checked):
        return output

    for item in checked:
        scaled_weight = _f32(item.value * scale)
        term = _f32(scaled_weight * folded[item.input_index])
        output[item.output_index] = _f32(output[item.output_index] + term)
        if not math.isfinite(output[item.output_index]):
            raise ContractError("correction produced a non-finite output")
    return output


def apply_sidecar(base_output: Sequence[float], folded_input: Sequence[float],
                  manifest: dict, payload: bytes) -> list[float]:
    """Validate a complete sidecar before applying it to synthetic vectors."""
    entries = validate_manifest(manifest, payload)
    if len(base_output) != OUTPUT_DIM or len(folded_input) != INPUT_DIM:
        raise ContractError("synthetic activation dimensions do not match the pinned tensor")
    if not manifest["application"]["enabled"] or manifest["application"]["no_op"]:
        return [_finite_f32(value, "base output") for value in base_output]
    return apply_sparse_entries(
        base_output,
        folded_input,
        entries,
        manifest["numeric"]["correction_scale"],
        enabled=manifest["application"]["enabled"],
    )


__all__ = [
    "BASE_MODEL_SHA256", "ContractError", "CorrectionEntry", "ENTRY_BYTES", "INPUT_DIM",
    "MAX_ABS_ENTRY_VALUE", "MAX_ABS_SCALE", "MAX_BUNDLE_BYTES", "MAX_ENTRIES",
    "MAX_PAYLOAD_BYTES", "OUTPUT_DIM", "SCHEMA_ID", "SIGN_VECTOR_SHA256_I32LE",
    "TENSOR_NAME", "TRANSFORM_ID", "TRANSFORM_WIDTH", "VERSION", "apply_sidecar",
    "apply_sparse_entries", "create_sidecar", "decode_entries", "encode_entries",
    "normalized_signed_hadamard", "validate_manifest",
]
