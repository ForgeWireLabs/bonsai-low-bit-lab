"""Synthetic tests for the SP-0 sparse correction reference contract."""

import json
import math
from pathlib import Path
import struct
import unittest

import selective_precision_reference as ref


class TransformReferenceTests(unittest.TestCase):
    def test_signed_normalized_hadamard_matches_direct_matrix(self):
        values = [0.25, -1.0, 0.5, 2.0, -0.75, 0.125, 1.25, -0.5,
                  0.375, 0.625, -1.5, 0.875, 0.0, -0.25, 1.0, 0.5]
        signs = [-1, 1, -1, 1, 1, -1, 1, -1,
                 -1, -1, 1, 1, -1, 1, 1, -1]
        width = 8
        folded = ref.normalized_signed_hadamard(values, signs, width)
        expected = []
        for block_start in range(0, len(values), width):
            for row in range(width):
                total = 0.0
                for col in range(width):
                    parity = (row & col).bit_count() & 1
                    h = -1.0 if parity else 1.0
                    total += h * signs[block_start + col] * values[block_start + col]
                expected.append(total / math.sqrt(width))
        for actual, wanted in zip(folded, expected):
            self.assertAlmostEqual(actual, wanted, delta=2e-6)

    def test_folded_sparse_delta_equals_original_basis_dense_delta(self):
        values = [0.25, -1.0, 0.5, 2.0, -0.75, 0.125, 1.25, -0.5,
                  0.375, 0.625, -1.5, 0.875, 0.0, -0.25, 1.0, 0.5]
        signs = [-1, 1, -1, 1, 1, -1, 1, -1,
                 -1, -1, 1, 1, -1, 1, 1, -1]
        entries = [
            ref.CorrectionEntry(1, 0, 0.125),
            ref.CorrectionEntry(6, 0, -0.25),
            ref.CorrectionEntry(10, 2, 0.5),
        ]
        scale = 0.75
        folded = ref.normalized_signed_hadamard(values, signs, 8)
        folded_result = ref.apply_sparse_entries([0.0] * 4, folded, entries, scale, enabled=True)

        dense_result = [0.0] * 4
        for entry in entries:
            row = entry.input_index % 8
            block = entry.input_index // 8
            for col in range(8):
                parity = (row & col).bit_count() & 1
                h = (-1.0 if parity else 1.0) / math.sqrt(8)
                dense_result[entry.output_index] += (
                    scale * entry.value * h * signs[block * 8 + col] * values[block * 8 + col]
                )
        for actual, wanted in zip(folded_result, dense_result):
            self.assertAlmostEqual(actual, wanted, delta=2e-6)

    def test_invalid_hadamard_inputs_fail_closed(self):
        with self.assertRaises(ref.ContractError):
            ref.normalized_signed_hadamard([1.0] * 7, [1] * 7, 8)
        with self.assertRaises(ref.ContractError):
            ref.normalized_signed_hadamard([1.0] * 8, [1] * 7, 8)
        with self.assertRaises(ref.ContractError):
            ref.normalized_signed_hadamard([1.0] * 8, [1] * 7 + [0], 8)
        with self.assertRaises(ref.ContractError):
            ref.normalized_signed_hadamard([1.0] * 8, [1] * 8, 6)
        with self.assertRaises(ref.ContractError):
            ref.normalized_signed_hadamard([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, float("nan")], [1] * 8, 8)


class PayloadTests(unittest.TestCase):
    def test_binary_payload_round_trips_fp16_values_and_boundary_coordinates(self):
        entries = [
            ref.CorrectionEntry(2559, 0, 0.125),
            ref.CorrectionEntry(0, 9215, -0.5),
        ]
        payload = ref.encode_entries(entries)
        self.assertEqual(len(payload), 2 * ref.ENTRY_BYTES)
        decoded = ref.decode_entries(payload, 2)
        self.assertEqual(decoded[0], entries[0])
        self.assertEqual(decoded[1], entries[1])
        self.assertEqual(payload[:8], struct.pack("<II", 2559, 0))

    def test_duplicate_unsorted_and_out_of_bounds_coordinates_rejected(self):
        with self.assertRaises(ref.ContractError):
            ref.encode_entries([(0, 0, 0.25), (0, 0, 0.5)])
        with self.assertRaises(ref.ContractError):
            ref.encode_entries([(1, 0, 0.25), (0, 0, 0.5)])
        with self.assertRaises(ref.ContractError):
            ref.encode_entries([(2560, 0, 0.25)])
        with self.assertRaises(ref.ContractError):
            ref.encode_entries([(0, 9216, 0.25)])

    def test_nonfinite_and_out_of_range_values_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf"), 1.5, -1.5):
            with self.subTest(value=value), self.assertRaises(ref.ContractError):
                ref.encode_entries([(0, 0, value)])
        for half in (float("nan"), float("inf"), -float("inf")):
            payload = struct.pack("<IIe", 0, 0, half)
            with self.subTest(value=half), self.assertRaises(ref.ContractError):
                ref.decode_entries(payload, 1)

    def test_payload_count_byte_and_entry_limits(self):
        with self.assertRaises(ref.ContractError):
            ref.decode_entries(b"\x00" * 9, 1)
        with self.assertRaises(ref.ContractError):
            ref.decode_entries(b"", ref.MAX_ENTRIES + 1)
        entries = [ref.CorrectionEntry(i, 0, 0.0) for i in range(2560)]
        entries += [ref.CorrectionEntry(i, 1, 0.0) for i in range(1536)]
        payload = ref.encode_entries(entries)
        self.assertEqual(len(payload), ref.MAX_PAYLOAD_BYTES)
        entries.append(ref.CorrectionEntry(1536, 1, 0.0))
        with self.assertRaises(ref.ContractError):
            ref.encode_entries(entries)


class ManifestTests(unittest.TestCase):
    def _valid(self):
        return ref.create_sidecar([ref.CorrectionEntry(0, 0, 0.125)])

    def test_reference_manifest_names_required_contract_fields(self):
        manifest, payload = self._valid()
        for name in ("base_model", "runtime", "target", "transform", "numeric", "payload", "application", "digests"):
            self.assertIn(name, manifest)
        self.assertEqual(manifest["numeric"]["correction_input_dtype"],
                         "float32-pre-PQ2_0-activation-quantization")
        self.assertEqual(ref.validate_manifest(manifest, payload), [ref.CorrectionEntry(0, 0, 0.125)])

    def test_versioned_json_schema_is_closed_and_names_required_contract_fields(self):
        root = Path(__file__).resolve().parents[2]
        schema_path = root / "docs" / "weight-space-programming" / "selective-precision-sidecar-v1.schema.json"
        if not schema_path.exists():
            self.skipTest("Internal versioned JSON schema is not included in the curated public snapshot")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertFalse(schema["additionalProperties"])
        for name in ("base_model", "runtime", "target", "transform", "numeric", "payload", "application", "digests"):
            self.assertIn(name, schema["required"])
            self.assertIn(name, schema["properties"])
        manifest, payload = self._valid()
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is optional; reference-validator checks still run")
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)
        validator.validate(manifest)
        for invalid in (
            {**manifest, "unexpected": True},
            {**manifest, "version": 2},
            {**manifest, "payload": {**manifest["payload"], "entry_count": ref.MAX_ENTRIES + 1}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(jsonschema.ValidationError):
                validator.validate(invalid)

    def test_required_fields_unknown_fields_and_identity_rejections(self):
        manifest, payload = self._valid()
        missing = json.loads(json.dumps(manifest))
        del missing["runtime"]["source_commit"]
        with self.assertRaises(ref.ContractError):
            ref.validate_manifest(missing, payload)

        extra = json.loads(json.dumps(manifest))
        extra["unexpected"] = True
        with self.assertRaises(ref.ContractError):
            ref.validate_manifest(extra, payload)

        wrong_base = json.loads(json.dumps(manifest))
        wrong_base["base_model"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ref.ContractError, "base-model"):
            ref.validate_manifest(wrong_base, payload)

        wrong_basis = json.loads(json.dumps(manifest))
        wrong_basis["transform"]["sign_vector_sha256_i32le"] = "0" * 64
        with self.assertRaisesRegex(ref.ContractError, "transform identity"):
            ref.validate_manifest(wrong_basis, payload)

    def test_digest_tampering_and_mismatched_payload_rejected(self):
        manifest, payload = self._valid()
        with self.assertRaisesRegex(ref.ContractError, "payload digest"):
            changed_payload = payload[:-1] + bytes([payload[-1] ^ 1])
            ref.validate_manifest(manifest, changed_payload)
        changed = json.loads(json.dumps(manifest))
        changed["application"]["enabled"] = False
        with self.assertRaisesRegex(ref.ContractError, "manifest digest"):
            ref.validate_manifest(changed, payload)

    def test_manifest_rejects_scale_bounds_noop_mismatch_and_payload_length(self):
        for scale in (9.0, float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaises(ref.ContractError):
                ref.create_sidecar([], correction_scale=scale)

        zero_manifest, zero_payload = ref.create_sidecar([(0, 0, 0.0)])
        self.assertTrue(zero_manifest["application"]["no_op"])
        false_noop = json.loads(json.dumps(zero_manifest))
        false_noop["application"]["no_op"] = False
        with self.assertRaisesRegex(ref.ContractError, "no_op"):
            ref.validate_manifest(false_noop, zero_payload)

        short = json.loads(json.dumps(zero_manifest))
        short["payload"]["payload_bytes"] = 0
        with self.assertRaisesRegex(ref.ContractError, "payload encoding"):
            ref.validate_manifest(short, zero_payload)

    def test_entry_coordinate_order_and_float16_validation_are_rechecked_on_load(self):
        payload = struct.pack("<IIe", 2560, 0, 0.25)
        manifest, _ = ref.create_sidecar([])
        manifest["payload"]["entry_count"] = 1
        manifest["payload"]["payload_bytes"] = ref.ENTRY_BYTES
        with self.assertRaisesRegex(ref.ContractError, "coordinate"):
            ref.validate_manifest(manifest, payload)


class ApplicationTests(unittest.TestCase):
    def test_disabled_nonzero_sidecar_is_exact_base_output(self):
        manifest, payload = ref.create_sidecar([(0, 0, 0.5)], enabled=False)
        base = [0.25] * ref.OUTPUT_DIM
        folded = [0.5] * ref.INPUT_DIM
        self.assertEqual(ref.apply_sidecar(base, folded, manifest, payload), base)

    def test_enabled_zero_valued_sidecar_runs_as_noop(self):
        manifest, payload = ref.create_sidecar([(0, 0, 0.0), (1, 3, -0.0)], enabled=True)
        self.assertTrue(manifest["application"]["enabled"])
        self.assertTrue(manifest["application"]["no_op"])
        base = [0.25] * ref.OUTPUT_DIM
        base[0] = -0.0
        folded = [0.5] * ref.INPUT_DIM
        result = ref.apply_sidecar(base, folded, manifest, payload)
        self.assertEqual(result, base)
        self.assertEqual(struct.pack("<f", result[0]), struct.pack("<f", base[0]))

    def test_enabled_nonzero_sidecar_uses_fp16_storage_and_fp32_accumulation(self):
        manifest, payload = ref.create_sidecar([(0, 0, 0.1), (2, 1, -0.25)], correction_scale=1.5)
        base = [0.0] * ref.OUTPUT_DIM
        folded = [2.0] * ref.INPUT_DIM
        result = ref.apply_sidecar(base, folded, manifest, payload)
        stored_half = struct.unpack("<e", struct.pack("<e", 0.1))[0]
        self.assertEqual(result[0], struct.unpack("<f", struct.pack("<f", stored_half * 1.5 * 2.0))[0])
        self.assertEqual(result[1], -0.75)
        self.assertTrue(math.isfinite(result[0]))

    def test_nonfinite_inputs_and_output_overflow_are_rejected(self):
        with self.assertRaises(ref.ContractError):
            ref.apply_sparse_entries([0.0], [float("nan")], [], 1.0, enabled=True)
        with self.assertRaises(ref.ContractError):
            ref.apply_sparse_entries([3.0e38], [3.0e38], [ref.CorrectionEntry(0, 0, 1.0)], 8.0, enabled=True)

    def test_sidecar_activation_dimensions_are_fixed_to_the_pinned_tensor(self):
        manifest, payload = ref.create_sidecar([])
        with self.assertRaisesRegex(ref.ContractError, "dimensions"):
            ref.apply_sidecar([0.0], [0.0], manifest, payload)


if __name__ == "__main__":
    unittest.main()
