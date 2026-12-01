"""Synthetic-only byte-level checks for the WSP-001 PQ2_0 layout."""
import struct
import unittest

from pq2_synthetic_fixture import (
    ALIGNMENT,
    BLOCK_BYTES,
    BLOCK_VALUES,
    EXPECTED_TENSORS,
    FixtureError,
    GGML_TYPE_F32,
    build_synthetic_fixture,
    get_pq2_code,
    parse_synthetic_fixture,
    patch_synthetic_fixture,
    reverse_synthetic_patch,
    sha256_hex,
)


class SyntheticGGUFLayoutTests(unittest.TestCase):
    def setUp(self):
        self.fixture = build_synthetic_fixture()
        self.parsed = parse_synthetic_fixture(self.fixture)

    def test_header_version_metadata_and_tensor_descriptors(self):
        self.assertEqual(self.fixture[:4], b"GGUF")
        self.assertEqual(struct.unpack_from("<I", self.fixture, 4)[0], 3)
        self.assertEqual(self.parsed.alignment, 32)
        self.assertEqual(self.parsed.alignment % 32, 0)
        actual = tuple((t.name, t.type_id, t.ne0, t.offset) for t in self.parsed.tensors)
        self.assertEqual(actual, EXPECTED_TENSORS)
        self.assertEqual([t.type_id for t in self.parsed.tensors], [142, 0, 142])

    def test_relative_and_absolute_tensor_offsets(self):
        self.assertEqual([t.offset for t in self.parsed.tensors], [0, 96, 128])
        self.assertEqual([t.absolute_start for t in self.parsed.tensors],
                         [self.parsed.data_start, self.parsed.data_start + 96,
                          self.parsed.data_start + 128])
        self.assertEqual(self.parsed.data_start % ALIGNMENT, 0)
        self.assertEqual(len(self.fixture), self.parsed.data_start + 192)

    def test_raw_payload_and_padded_allocation_sizes(self):
        self.assertEqual([(t.raw_size, t.padded_size) for t in self.parsed.tensors],
                         [(68, 96), (12, 32), (34, 64)])
        self.assertEqual(self.parsed.tensors[0].ne0 // BLOCK_VALUES, 2)
        self.assertEqual(BLOCK_BYTES, 34)

    def test_hand_packed_patterns_and_fp16_scale_bytes(self):
        pq_a = self.parsed.tensors[0]
        start = pq_a.absolute_start
        self.assertEqual(self.fixture[start:start + 2], bytes.fromhex("003c"))
        self.assertEqual(self.fixture[start + 2:start + 34], bytes([0xE4]) * 32)
        self.assertEqual(self.fixture[start + 34:start + 36], bytes.fromhex("0040"))
        self.assertEqual(self.fixture[start + 36:start + 68], bytes([0x1B]) * 32)
        pq_b = self.parsed.tensors[2]
        self.assertEqual(self.fixture[pq_b.absolute_start:pq_b.absolute_start + 2],
                         bytes.fromhex("0038"))
        self.assertEqual(self.fixture[pq_b.absolute_start + 2:pq_b.absolute_start + 34],
                         bytes([0x39]) * 32)

    def test_decoder_maps_all_four_codes_and_scales(self):
        expected_a = ((0, 1.0, -1.0), (1, 1.0, 0.0), (2, 1.0, 1.0), (3, 1.0, 2.0))
        for lane, expected in enumerate(expected_a):
            self.assertEqual(get_pq2_code(self.fixture, "fixture.pq_a", lane), expected)
        expected_b = ((3, 2.0, 4.0), (2, 2.0, 2.0), (1, 2.0, 0.0), (0, 2.0, -2.0))
        for lane, expected in enumerate(expected_b):
            self.assertEqual(get_pq2_code(self.fixture, "fixture.pq_a", 128 + lane), expected)
        expected_c = ((1, 0.5, 0.0), (2, 0.5, 0.5), (3, 0.5, 1.0), (0, 0.5, -0.5))
        for lane, expected in enumerate(expected_c):
            self.assertEqual(get_pq2_code(self.fixture, "fixture.pq_b", lane), expected)

    def test_all_256_pq_a_values_match_the_explicit_code_and_scale_sequence(self):
        expected_codes = (0, 1, 2, 3) * 32 + (3, 2, 1, 0) * 32
        expected_scales = (1.0,) * 128 + (2.0,) * 128
        expected_values = tuple((code - 1) * scale
                                for code, scale in zip(expected_codes, expected_scales))
        actual = tuple(get_pq2_code(self.fixture, "fixture.pq_a", index)
                       for index in range(256))
        self.assertEqual(tuple(item[0] for item in actual), expected_codes)
        self.assertEqual(tuple(item[1] for item in actual), expected_scales)
        self.assertEqual(tuple(item[2] for item in actual), expected_values)

    def test_lane_boundaries_across_code_bytes(self):
        expected_codes = (0, 1, 2, 3, 0, 3, 0, 3, 0, 3, 0, 3, 3, 2, 1, 0)
        positions = (0, 1, 2, 3, 4, 31, 32, 63, 64, 95, 96, 127,
                     128, 129, 130, 131)
        for position, expected in zip(positions, expected_codes):
            with self.subTest(position=position):
                self.assertEqual(get_pq2_code(self.fixture, "fixture.pq_a", position)[0], expected)

    def test_elements_127_and_128_use_distinct_scale_blocks(self):
        self.assertEqual(get_pq2_code(self.fixture, "fixture.pq_a", 127), (3, 1.0, 2.0))
        self.assertEqual(get_pq2_code(self.fixture, "fixture.pq_a", 128), (3, 2.0, 4.0))
        block0_byte = self.parsed.tensors[0].absolute_start + 2 + 31
        block1_byte = self.parsed.tensors[0].absolute_start + 34 + 2
        self.assertEqual(block1_byte - block0_byte, 3)

    def test_f32_sentinel_and_padding_are_deterministic(self):
        sentinel = self.parsed.tensors[1]
        self.assertEqual(struct.unpack_from("<fff", self.fixture, sentinel.absolute_start),
                         (1.25, -2.5, 3.75))
        self.assertEqual(self.fixture[sentinel.absolute_start + sentinel.raw_size:
                                      sentinel.absolute_start + sentinel.padded_size], bytes(20))

    def test_rejects_bad_header_metadata_and_tensor_layout(self):
        mutations = (
            (0, b"NOPE", "magic"),
            (4, struct.pack("<I", 2), "version"),
            (8, struct.pack("<Q", 2), "tensor count"),
            (16, struct.pack("<Q", 2), "metadata count"),
            (self.parsed.alignment_value_pos, struct.pack("<I", 3), "alignment"),
            (self.parsed.tensors[0].offset_pos, struct.pack("<Q", 32), "tensor offset"),
            (self.parsed.tensors[2].offset_pos, struct.pack("<Q", 2**64 - 1), "offset overflow"),
            (self.parsed.tensors[0].type_pos, struct.pack("<I", GGML_TYPE_F32), "tensor type"),
            (self.parsed.tensors[0].type_pos, struct.pack("<I", 42), "Q2_0 is not PQ2_0"),
            (self.parsed.tensors[0].ne0_pos, struct.pack("<Q", 255), "tensor shape"),
        )
        for offset, replacement, label in mutations:
            with self.subTest(label=label):
                damaged = bytearray(self.fixture)
                damaged[offset:offset + len(replacement)] = replacement
                with self.assertRaises(FixtureError):
                    parse_synthetic_fixture(bytes(damaged))

    def test_rejects_truncation_and_nonzero_padding(self):
        with self.assertRaises(FixtureError):
            parse_synthetic_fixture(self.fixture[:-1])
        with self.assertRaises(FixtureError):
            parse_synthetic_fixture(self.fixture[:-34])
        damaged = bytearray(self.fixture)
        first = self.parsed.tensors[0]
        damaged[first.absolute_start + first.raw_size] = 1
        with self.assertRaises(FixtureError):
            parse_synthetic_fixture(bytes(damaged))


class SyntheticPatchTests(unittest.TestCase):
    def setUp(self):
        self.fixture = build_synthetic_fixture()
        self.base_sha = sha256_hex(self.fixture)

    def test_patch_changes_only_one_selected_two_bit_field(self):
        before = parse_synthetic_fixture(self.fixture)
        patched, manifest = patch_synthetic_fixture(
            self.fixture, self.base_sha, "fixture.pq_a", 0, 0, 2)
        after = parse_synthetic_fixture(patched)
        self.assertEqual(manifest["base_sha256"], self.base_sha)
        self.assertEqual(manifest["patched_sha256"], sha256_hex(patched))
        self.assertEqual(manifest["old_code"], 0)
        self.assertEqual(manifest["new_code"], 2)
        self.assertEqual(get_pq2_code(patched, "fixture.pq_a", 0)[0], 2)
        changed = [i for i, pair in enumerate(zip(self.fixture, patched)) if pair[0] != pair[1]]
        self.assertEqual(changed, [manifest["absolute_file_offset"]])
        offset = changed[0]
        shift = manifest["bit_shift"]
        mask = 0x03 << shift
        self.assertEqual(self.fixture[offset] & ~mask, patched[offset] & ~mask)
        self.assertEqual((self.fixture[offset] >> shift) & 3, 0)
        self.assertEqual((patched[offset] >> shift) & 3, 2)
        self.assertEqual(before.data_start, after.data_start)
        for tensor_before, tensor_after in zip(before.tensors, after.tensors):
            self.assertEqual((tensor_before.name, tensor_before.offset, tensor_before.type_id),
                             (tensor_after.name, tensor_after.offset, tensor_after.type_id))
        for tensor_name, limit in (("fixture.pq_a", 256), ("fixture.pq_b", 128)):
            for index in range(limit):
                old = get_pq2_code(self.fixture, tensor_name, index)
                new = get_pq2_code(patched, tensor_name, index)
                if tensor_name == "fixture.pq_a" and index == 0:
                    self.assertEqual(old[1], new[1])
                    self.assertEqual(new[2] - old[2], 2.0 * old[1])
                    continue
                self.assertEqual(old, new)

    def test_patch_at_block_boundary_and_in_second_tensor(self):
        patched, manifest = patch_synthetic_fixture(
            self.fixture, self.base_sha, "fixture.pq_a", 129, 2, 0)
        self.assertEqual(manifest["block_index"], 1)
        self.assertEqual(get_pq2_code(patched, "fixture.pq_a", 129)[0], 0)
        patched_b, manifest_b = patch_synthetic_fixture(
            self.fixture, self.base_sha, "fixture.pq_b", 127, 0, 1)
        self.assertEqual(manifest_b["tensor_name"], "fixture.pq_b")
        self.assertEqual(get_pq2_code(patched_b, "fixture.pq_b", 127)[0], 1)

    def test_reverse_patch_restores_exact_bytes_and_digest(self):
        patched, manifest = patch_synthetic_fixture(
            self.fixture, self.base_sha, "fixture.pq_a", 126, 2, 1)
        restored = reverse_synthetic_patch(patched, manifest)
        self.assertEqual(restored, self.fixture)
        self.assertEqual(sha256_hex(restored), self.base_sha)
        self.assertEqual(manifest["schema"], "wsp001-synthetic-pq2-patch-v1")
        self.assertEqual(manifest["absolute_file_offset"],
                         parse_synthetic_fixture(self.fixture).tensors[0].absolute_start + 2 + 31)

    def test_duplicate_patch_request_is_rejected_by_base_hash_precondition(self):
        patched, _ = patch_synthetic_fixture(
            self.fixture, self.base_sha, "fixture.pq_a", 0, 0, 2)
        before = patched
        with self.assertRaises(FixtureError):
            patch_synthetic_fixture(patched, self.base_sha, "fixture.pq_a", 0, 0, 2)
        self.assertEqual(patched, before)

    def test_patch_preconditions_reject_without_mutating_input(self):
        rejected = (
            ("wrong sha", dict(expected_base_sha256="0" * 64)),
            ("wrong old code", dict(expected_old_code=1)),
            ("old reserved code", dict(expected_old_code=3)),
            ("new reserved code", dict(new_code=3)),
            ("same code", dict(expected_old_code=0, new_code=0)),
            ("sentinel", dict(tensor_name="fixture.sentinel")),
            ("unknown tensor", dict(tensor_name="fixture.other")),
            ("negative index", dict(element_index=-1)),
            ("past end", dict(element_index=256)),
        )
        for label, overrides in rejected:
            with self.subTest(label=label):
                args = dict(expected_base_sha256=self.base_sha, tensor_name="fixture.pq_a",
                            element_index=0, expected_old_code=0, new_code=2)
                args.update(overrides)
                before = self.fixture
                with self.assertRaises(FixtureError):
                    patch_synthetic_fixture(self.fixture, **args)
                self.assertEqual(self.fixture, before)

    def test_rejects_nonfinite_or_negative_scale_and_allows_zero(self):
        parsed = parse_synthetic_fixture(self.fixture)
        scale_offset = parsed.tensors[0].absolute_start
        for scale in (float("nan"), float("inf"), -1.0):
            damaged = bytearray(self.fixture)
            struct.pack_into("<e", damaged, scale_offset, scale)
            damaged = bytes(damaged)
            with self.subTest(scale=scale):
                before = damaged
                with self.assertRaises(FixtureError):
                    patch_synthetic_fixture(damaged, sha256_hex(damaged),
                                            "fixture.pq_a", 0, 0, 2)
                self.assertEqual(damaged, before)
        zero = bytearray(self.fixture)
        struct.pack_into("<e", zero, scale_offset, 0.0)
        zero = bytes(zero)
        before = get_pq2_code(zero, "fixture.pq_a", 0)
        after, _ = patch_synthetic_fixture(zero, sha256_hex(zero),
                                           "fixture.pq_a", 0, 0, 2)
        self.assertEqual(before[1:], get_pq2_code(after, "fixture.pq_a", 0)[1:])
        self.assertTrue(all(get_pq2_code(zero, "fixture.pq_a", i)[2] == 0.0
                            for i in range(128)))

    def test_reverse_rejects_changed_candidate_or_manifest(self):
        patched, manifest = patch_synthetic_fixture(
            self.fixture, self.base_sha, "fixture.pq_a", 0, 0, 2)
        damaged = bytearray(patched)
        damaged[-1] = 1
        damaged_candidate = bytes(damaged)
        with self.assertRaises(FixtureError):
            reverse_synthetic_patch(damaged_candidate, manifest)
        self.assertEqual(damaged_candidate, bytes(damaged))
        invalid_manifest = dict(manifest)
        invalid_manifest["absolute_file_offset"] += 1
        manifest_before = dict(invalid_manifest)
        with self.assertRaises(FixtureError):
            reverse_synthetic_patch(patched, invalid_manifest)
        self.assertEqual(invalid_manifest, manifest_before)
