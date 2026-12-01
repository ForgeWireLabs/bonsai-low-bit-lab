"""Offline-only v2 runtime binding for the SP-1A sparse sidecar.

This module wraps the unchanged SP-0 v1 mathematical contract. It does not
open model files, install a correction, or execute inference.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

import selective_precision_reference as v1


SCHEMA_ID = "wsp001-selective-precision-sidecar-v2"
VERSION = 2
BINDING_SCHEMA_ID = "wsp001-experimental-runtime-binding"


def _canonical(value: dict) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise v1.ContractError("value is not canonical JSON data") from exc


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_binding_manifest(raw: bytes) -> dict:
    if not isinstance(raw, bytes) or not raw or len(raw) > 16 * 1024:
        raise v1.ContractError("runtime binding bytes are empty or oversized")
    try:
        parsed = json.loads(raw.decode("ascii"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise v1.ContractError("runtime binding is not valid ASCII JSON") from exc
    if not isinstance(parsed, dict) or set(parsed) != {
        "schema", "version", "original_runtime", "experimental_runtime",
    }:
        raise v1.ContractError("runtime binding fields do not match the closed schema")
    if parsed["schema"] != BINDING_SCHEMA_ID or type(parsed["version"]) is not int or parsed["version"] != 1:
        raise v1.ContractError("runtime binding schema or version is unsupported")
    original = parsed["original_runtime"]
    if not isinstance(original, dict) or original != {
        "repository": "PrismML-Eng/llama.cpp",
        "source_commit": v1.RUNTIME_SOURCE_COMMIT,
        "runtime_id": v1.RUNTIME_ID,
        "llama_dll_sha256": v1.LLAMA_DLL_SHA256,
        "ggml_dll_sha256": v1.GGML_DLL_SHA256,
    }:
        raise v1.ContractError("original runtime identity differs from SP-0")
    experimental = parsed["experimental_runtime"]
    required = {
        "runtime_id", "source_patch_sha256", "source_tree_sha256", "compiler",
        "build_config", "llama_dll_sha256", "ggml_dll_sha256", "ggml_base_dll_sha256",
        "cpu_backend_dll_sha256",
    }
    if not isinstance(experimental, dict) or set(experimental) != required:
        raise v1.ContractError("experimental runtime identity fields are incomplete")
    for key in ("source_patch_sha256", "source_tree_sha256", "llama_dll_sha256", "ggml_dll_sha256",
                "ggml_base_dll_sha256", "cpu_backend_dll_sha256"):
        value = experimental[key]
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise v1.ContractError(f"{key} must be a lowercase SHA-256 digest")
    for key in ("runtime_id", "compiler", "build_config"):
        if not isinstance(experimental[key], str) or not experimental[key]:
            raise v1.ContractError(f"{key} must be a non-empty string")
    if not experimental["runtime_id"].startswith("wsp001-sp1a-"):
        raise v1.ContractError("runtime id is outside the SP-1A namespace")
    if raw != _canonical(parsed) + b"\n":
        raise v1.ContractError("runtime binding is not canonical JSON with one trailing newline")
    return parsed


def _runtime_for_sidecar(binding: dict) -> dict:
    return {
        "original_runtime": binding["original_runtime"],
        "experimental_runtime": binding["experimental_runtime"],
        "binding_manifest_sha256": _sha256(_canonical(binding) + b"\n"),
    }


def _seal_v2(manifest: dict, payload: bytes) -> None:
    digests = manifest["digests"]
    digests["payload_sha256"] = _sha256(payload)
    without_manifest = json.loads(_canonical(manifest).decode("ascii"))
    without_manifest["digests"].pop("manifest_sha256", None)
    without_manifest["digests"].pop("bundle_sha256", None)
    digests["manifest_sha256"] = _sha256(_canonical(without_manifest))
    without_bundle = json.loads(_canonical(manifest).decode("ascii"))
    without_bundle["digests"].pop("bundle_sha256", None)
    digests["bundle_sha256"] = _sha256(_canonical(without_bundle) + b"\n" + payload)


def create_sidecar_v2(entries: Iterable[v1.CorrectionEntry | tuple[int, int, float]], *,
                      binding_manifest: bytes, enabled: bool = True,
                      correction_scale: float = 1.0) -> tuple[dict, bytes]:
    """Create a v2 bundle with the unchanged SP-0 payload and numeric rules."""
    binding = load_binding_manifest(binding_manifest)
    manifest, payload = v1.create_sidecar(entries, enabled=enabled,
                                          correction_scale=correction_scale)
    manifest["schema"] = SCHEMA_ID
    manifest["version"] = VERSION
    manifest["runtime"] = _runtime_for_sidecar(binding)
    _seal_v2(manifest, payload)
    validate_manifest_v2(manifest, payload, binding_manifest)
    return manifest, payload


def validate_manifest_v2(manifest: dict, payload: bytes,
                          binding_manifest: bytes) -> list[v1.CorrectionEntry]:
    binding = load_binding_manifest(binding_manifest)
    if not isinstance(manifest, dict) or set(manifest) != {
        "schema", "version", "serialization", "base_model", "runtime", "target",
        "transform", "numeric", "payload", "application", "digests",
    }:
        raise v1.ContractError("manifest fields do not match the closed v2 schema")
    if manifest["schema"] != SCHEMA_ID or type(manifest["version"]) is not int or manifest["version"] != VERSION:
        raise v1.ContractError("sidecar schema or version is unsupported")
    if manifest["runtime"] != _runtime_for_sidecar(binding):
        raise v1.ContractError("experimental runtime binding mismatch")
    if not isinstance(payload, bytes):
        raise v1.ContractError("payload must be bytes")
    digests = manifest["digests"]
    if not isinstance(digests, dict) or set(digests) != {"payload_sha256", "manifest_sha256", "bundle_sha256"}:
        raise v1.ContractError("digest fields do not match the v2 schema")
    for digest in digests.values():
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise v1.ContractError("sidecar digest is malformed")
    if _sha256(payload) != digests["payload_sha256"]:
        raise v1.ContractError("payload digest mismatch")
    without_manifest = json.loads(_canonical(manifest).decode("ascii"))
    without_manifest["digests"].pop("manifest_sha256")
    without_manifest["digests"].pop("bundle_sha256")
    if _sha256(_canonical(without_manifest)) != digests["manifest_sha256"]:
        raise v1.ContractError("manifest digest mismatch")
    without_bundle = json.loads(_canonical(manifest).decode("ascii"))
    without_bundle["digests"].pop("bundle_sha256")
    if _sha256(_canonical(without_bundle) + b"\n" + payload) != digests["bundle_sha256"]:
        raise v1.ContractError("bundle digest mismatch")
    if len(_canonical(manifest)) + 1 + len(payload) > v1.MAX_BUNDLE_BYTES:
        raise v1.ContractError("serialized sidecar exceeds the v2 total byte limit")

    # Revalidate all retained v1 mathematical, target, transform, payload and
    # no-op fields with the original validator after checking the v2 digests.
    compatibility = json.loads(_canonical(manifest).decode("ascii"))
    compatibility["schema"] = v1.SCHEMA_ID
    compatibility["version"] = v1.VERSION
    compatibility["runtime"] = {
        "repository": "PrismML-Eng/llama.cpp",
        "source_commit": v1.RUNTIME_SOURCE_COMMIT,
        "runtime_id": v1.RUNTIME_ID,
        "llama_dll_sha256": v1.LLAMA_DLL_SHA256,
        "ggml_dll_sha256": v1.GGML_DLL_SHA256,
    }
    v1._seal_digests(compatibility, payload)
    return v1.validate_manifest(compatibility, payload)


__all__ = [
    "BINDING_SCHEMA_ID", "SCHEMA_ID", "VERSION", "create_sidecar_v2",
    "load_binding_manifest", "validate_manifest_v2",
]
