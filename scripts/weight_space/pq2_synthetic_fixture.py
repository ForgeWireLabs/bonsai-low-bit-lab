"""Narrow, synthetic-only PQ2_0 fixture and patch helpers for WSP-001 Gate 1.

This module is not a general GGUF parser or editor. It recognizes only the
three-tensor fixture built here and never opens files or model paths.
"""
from dataclasses import dataclass
import hashlib
import math
import struct

MAGIC = b"GGUF"
VERSION = 3
ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_PQ2_0 = 142
GGUF_VALUE_UINT32 = 4
GGUF_VALUE_STRING = 8
BLOCK_VALUES = 128
BLOCK_BYTES = 34
FIXTURE_ARCHITECTURE = "wsp001-synthetic"
FIXTURE_NAME = "WSP-001 Synthetic PQ2_0 Fixture"
EXPECTED_TENSORS = (
    ("fixture.pq_a", GGML_TYPE_PQ2_0, 256, 0),
    ("fixture.sentinel", GGML_TYPE_F32, 3, 96),
    ("fixture.pq_b", GGML_TYPE_PQ2_0, 128, 128),
)


class FixtureError(ValueError):
    """Invalid synthetic fixture or patch request."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    type_id: int
    ne0: int
    offset: int
    raw_size: int
    padded_size: int
    info_pos: int
    ne0_pos: int
    type_pos: int
    offset_pos: int
    absolute_start: int


@dataclass(frozen=True)
class FixtureInfo:
    data_start: int
    alignment: int
    tensors: tuple
    alignment_value_pos: int


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def _align(value, alignment):
    return (value + alignment - 1) & ~(alignment - 1)


def _pack_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv_string(key, value):
    return _pack_string(key) + struct.pack("<I", GGUF_VALUE_STRING) + _pack_string(value)


def _pack_pq2_block(scale, byte_pattern):
    if len(byte_pattern) != 32:
        raise FixtureError("PQ2_0 blocks require exactly 32 packed bytes")
    return struct.pack("<e", scale) + byte_pattern


def build_synthetic_fixture():
    """Build the exact small GGUF v3 fixture specified in the WSP protocol."""
    metadata = bytearray()
    metadata += _pack_kv_string("general.architecture", FIXTURE_ARCHITECTURE)
    metadata += _pack_kv_string("general.name", FIXTURE_NAME)
    metadata += _pack_string("general.alignment")
    metadata += struct.pack("<II", GGUF_VALUE_UINT32, ALIGNMENT)

    infos = bytearray()
    for name, type_id, ne0, offset in EXPECTED_TENSORS:
        infos += _pack_string(name)
        infos += struct.pack("<I Q I Q", 1, ne0, type_id, offset)

    header = MAGIC + struct.pack("<I Q Q", VERSION, 3, 3) + metadata + infos
    data_start = _align(len(header), ALIGNMENT)
    prefix = header + bytes(data_start - len(header))

    pq_a = (_pack_pq2_block(1.0, bytes([0xE4]) * 32)
            + _pack_pq2_block(2.0, bytes([0x1B]) * 32))
    sentinel = struct.pack("<fff", 1.25, -2.5, 3.75)
    pq_b = _pack_pq2_block(0.5, bytes([0x39]) * 32)
    payloads = (pq_a, sentinel, pq_b)

    data = bytearray()
    for payload, (_, _, _, offset) in zip(payloads, EXPECTED_TENSORS):
        if len(data) != offset:
            raise AssertionError("synthetic fixture offset plan drifted")
        padded = _align(len(payload), ALIGNMENT)
        data += payload + bytes(padded - len(payload))
    return prefix + bytes(data)

class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, size):
        if size < 0 or self.pos + size > len(self.data):
            raise FixtureError("truncated GGUF fixture")
        result = self.data[self.pos:self.pos + size].tobytes()
        self.pos += size
        return result

    def unpack(self, fmt):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise FixtureError("truncated GGUF fixture")
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values

    def string(self):
        (length,) = self.unpack("<Q")
        if length > len(self.data) - self.pos:
            raise FixtureError("GGUF string extends beyond fixture")
        try:
            return self.take(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FixtureError("invalid UTF-8 in GGUF string") from exc


def parse_synthetic_fixture(data):
    """Parse and validate only this exact three-tensor synthetic fixture."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise FixtureError("fixture input must be an in-memory byte buffer")
    reader = _Reader(data)
    if reader.take(4) != MAGIC:
        raise FixtureError("wrong GGUF magic")
    (version, n_tensors, n_kv) = reader.unpack("<I Q Q")
    if version != VERSION:
        raise FixtureError("wrong GGUF version")
    if n_tensors != 3 or n_kv != 3:
        raise FixtureError("fixture must have exactly three tensors and three metadata entries")

    metadata = {}
    alignment_value_pos = None
    for _ in range(n_kv):
        key = reader.string()
        (value_type,) = reader.unpack("<I")
        if key in ("general.architecture", "general.name"):
            if value_type != GGUF_VALUE_STRING:
                raise FixtureError("fixture string metadata has the wrong GGUF value type")
            value = reader.string()
        elif key == "general.alignment":
            if value_type != GGUF_VALUE_UINT32:
                raise FixtureError("general.alignment must be a GGUF uint32")
            alignment_value_pos = reader.pos
            (value,) = reader.unpack("<I")
        else:
            raise FixtureError("unexpected metadata key in synthetic fixture")
        if key in metadata:
            raise FixtureError("duplicate metadata key")
        metadata[key] = value

    expected_metadata = {
        "general.architecture": FIXTURE_ARCHITECTURE,
        "general.name": FIXTURE_NAME,
        "general.alignment": ALIGNMENT,
    }
    if metadata != expected_metadata:
        raise FixtureError("synthetic fixture metadata differs from the fixed schema")
    alignment = metadata["general.alignment"]
    if alignment == 0 or (alignment & (alignment - 1)) != 0:
        raise FixtureError("GGUF alignment must be a nonzero power of two")

    parsed = []
    for expected_name, expected_type, expected_ne0, expected_offset in EXPECTED_TENSORS:
        info_pos = reader.pos
        name = reader.string()
        (n_dims,) = reader.unpack("<I")
        if n_dims != 1:
            raise FixtureError("synthetic fixture tensors must be one-dimensional")
        ne0_pos = reader.pos
        (ne0,) = reader.unpack("<Q")
        type_pos = reader.pos
        (type_id,) = reader.unpack("<I")
        offset_pos = reader.pos
        (offset,) = reader.unpack("<Q")
        if (name, type_id, ne0, offset) != (expected_name, expected_type, expected_ne0, expected_offset):
            raise FixtureError("tensor descriptor differs from the fixed synthetic schema")
        if type_id == GGML_TYPE_PQ2_0:
            if ne0 % BLOCK_VALUES:
                raise FixtureError("PQ2_0 row length must be divisible by 128")
            raw_size = (ne0 // BLOCK_VALUES) * BLOCK_BYTES
        elif type_id == GGML_TYPE_F32:
            raw_size = ne0 * 4
        else:
            raise FixtureError("unsupported tensor type in synthetic fixture")
        padded_size = _align(raw_size, alignment)
        parsed.append(TensorInfo(
            name=name, type_id=type_id, ne0=ne0, offset=offset,
            raw_size=raw_size, padded_size=padded_size, info_pos=info_pos,
            ne0_pos=ne0_pos, type_pos=type_pos, offset_pos=offset_pos,
            absolute_start=0,
        ))

    data_start = _align(reader.pos, alignment)
    metadata_padding = reader.take(data_start - reader.pos)
    if metadata_padding != bytes(len(metadata_padding)):
        raise FixtureError("metadata-to-data padding is not zero")
    if data_start % alignment:
        raise FixtureError("tensor data start is not aligned")

    expected_offset = 0
    fixed = []
    for tensor in parsed:
        if tensor.offset != expected_offset or tensor.offset % alignment:
            raise FixtureError("tensor offset is overlapping, unaligned, or out of order")
        absolute_start = data_start + tensor.offset
        raw_end = absolute_start + tensor.raw_size
        padded_end = absolute_start + tensor.padded_size
        if raw_end > len(reader.data) or padded_end > len(reader.data):
            raise FixtureError("tensor payload or padded allocation extends beyond fixture")
        if reader.data[raw_end:padded_end].tobytes() != bytes(tensor.padded_size - tensor.raw_size):
            raise FixtureError("tensor padding is not zero")
        fixed.append(TensorInfo(
            name=tensor.name, type_id=tensor.type_id, ne0=tensor.ne0,
            offset=tensor.offset, raw_size=tensor.raw_size,
            padded_size=tensor.padded_size, info_pos=tensor.info_pos,
            ne0_pos=tensor.ne0_pos, type_pos=tensor.type_pos,
            offset_pos=tensor.offset_pos, absolute_start=absolute_start,
        ))
        expected_offset += tensor.padded_size

    if len(reader.data) != data_start + expected_offset:
        raise FixtureError("fixture file size does not match aligned tensor allocations")
    return FixtureInfo(data_start=data_start, alignment=alignment,
                       tensors=tuple(fixed), alignment_value_pos=alignment_value_pos)


def _get_tensor(parsed, name):
    for tensor in parsed.tensors:
        if tensor.name == name:
            return tensor
    raise FixtureError("unknown tensor in the fixed synthetic fixture")


def get_pq2_code(data, tensor_name, element_index):
    parsed = parse_synthetic_fixture(data)
    tensor = _get_tensor(parsed, tensor_name)
    if tensor.type_id != GGML_TYPE_PQ2_0:
        raise FixtureError("requested tensor is not PQ2_0")
    if not 0 <= element_index < tensor.ne0:
        raise FixtureError("element index is outside the synthetic tensor")
    block_index, in_block = divmod(element_index, BLOCK_VALUES)
    byte_index, lane = divmod(in_block, 4)
    shift = 2 * lane
    block_start = tensor.absolute_start + block_index * BLOCK_BYTES
    d = struct.unpack_from("<e", data, block_start)[0]
    packed_byte = data[block_start + 2 + byte_index]
    code = (packed_byte >> shift) & 0x03
    return code, d, (code - 1) * d


def patch_synthetic_fixture(data, expected_base_sha256, tensor_name,
                            element_index, expected_old_code, new_code):
    """Return a patched byte string and reversal manifest for this fixture only."""
    if not isinstance(data, bytes):
        raise FixtureError("patch input must be immutable fixture bytes")
    if not isinstance(expected_base_sha256, str) or sha256_hex(data) != expected_base_sha256:
        raise FixtureError("fixture SHA-256 precondition failed")

    parsed = parse_synthetic_fixture(data)
    tensor = _get_tensor(parsed, tensor_name)
    if tensor.type_id != GGML_TYPE_PQ2_0 or tensor_name not in ("fixture.pq_a", "fixture.pq_b"):
        raise FixtureError("only the two synthetic PQ2_0 tensors may be patched")
    if type(element_index) is not int or not 0 <= element_index < tensor.ne0:
        raise FixtureError("element index is outside the synthetic tensor")
    if type(expected_old_code) is not int or expected_old_code not in (0, 1, 2):
        raise FixtureError("ternary-preserving edits require an old code in {0,1,2}")
    if type(new_code) is not int or new_code not in (0, 1, 2):
        raise FixtureError("ternary-preserving edits permit only new codes 0, 1, or 2")
    if new_code == expected_old_code:
        raise FixtureError("patch must change the selected code")

    block_index, in_block = divmod(element_index, BLOCK_VALUES)
    byte_index, lane = divmod(in_block, 4)
    shift = 2 * lane
    block_start = tensor.absolute_start + block_index * BLOCK_BYTES
    scale_bytes = data[block_start:block_start + 2]
    scale = struct.unpack("<e", scale_bytes)[0]
    if not math.isfinite(scale) or scale < 0:
        raise FixtureError("patch helper rejects non-finite or negative scales")

    actual_old_code, _, _ = get_pq2_code(data, tensor_name, element_index)
    if actual_old_code != expected_old_code:
        raise FixtureError("selected code does not match expected old code")
    relative_byte = block_index * BLOCK_BYTES + 2 + byte_index
    absolute_byte = parsed.data_start + tensor.offset + relative_byte
    old_byte = data[absolute_byte]
    mask = 0x03 << shift
    new_byte = (old_byte & ~mask) | (new_code << shift)
    candidate = bytearray(data)
    candidate[absolute_byte] = new_byte
    patched = bytes(candidate)
    manifest = {
        "schema": "wsp001-synthetic-pq2-patch-v1",
        "base_sha256": expected_base_sha256,
        "patched_sha256": sha256_hex(patched),
        "tensor_name": tensor.name,
        "tensor_shape": [tensor.ne0],
        "type_id": tensor.type_id,
        "tensor_offset": tensor.offset,
        "data_start": parsed.data_start,
        "element_index": element_index,
        "block_index": block_index,
        "in_block_index": in_block,
        "code_byte_index": byte_index,
        "bit_shift": shift,
        "relative_tensor_byte_offset": relative_byte,
        "absolute_file_offset": absolute_byte,
        "old_code": expected_old_code,
        "new_code": new_code,
        "scale_hex": scale_bytes.hex(),
        "old_byte": old_byte,
        "new_byte": new_byte,
    }
    return patched, manifest


def reverse_synthetic_patch(candidate, manifest):
    """Reverse one manifest-produced patch and require the exact base digest."""
    if not isinstance(candidate, bytes) or not isinstance(manifest, dict):
        raise FixtureError("candidate and patch manifest have invalid types")
    if sha256_hex(candidate) != manifest.get("patched_sha256"):
        raise FixtureError("patched fixture SHA-256 precondition failed")
    parsed = parse_synthetic_fixture(candidate)
    tensor = _get_tensor(parsed, manifest.get("tensor_name"))
    index = manifest.get("element_index")
    old_code = manifest.get("old_code")
    new_code = manifest.get("new_code")
    if (tensor.type_id != GGML_TYPE_PQ2_0 or tensor.ne0 != manifest.get("tensor_shape", [None])[0]
            or tensor.offset != manifest.get("tensor_offset") or parsed.data_start != manifest.get("data_start")):
        raise FixtureError("manifest tensor identity or offsets do not match fixture")
    if type(index) is not int or not 0 <= index < tensor.ne0:
        raise FixtureError("manifest element index is invalid")
    if old_code not in (0, 1, 2) or new_code not in (0, 1, 2) or old_code == new_code:
        raise FixtureError("manifest codes violate the ternary patch policy")

    block_index, in_block = divmod(index, BLOCK_VALUES)
    byte_index, lane = divmod(in_block, 4)
    shift = 2 * lane
    relative_byte = block_index * BLOCK_BYTES + 2 + byte_index
    absolute_byte = parsed.data_start + tensor.offset + relative_byte
    block_start = tensor.absolute_start + block_index * BLOCK_BYTES
    scale_bytes = candidate[block_start:block_start + 2]
    code, _, _ = get_pq2_code(candidate, tensor.name, index)
    if code != new_code or scale_bytes.hex() != manifest.get("scale_hex"):
        raise FixtureError("candidate code or scale differs from patch manifest")
    if (relative_byte != manifest.get("relative_tensor_byte_offset")
            or absolute_byte != manifest.get("absolute_file_offset")
            or byte_index != manifest.get("code_byte_index")
            or shift != manifest.get("bit_shift")):
        raise FixtureError("manifest byte addressing does not match fixture")
    current_byte = candidate[absolute_byte]
    if current_byte != manifest.get("new_byte"):
        raise FixtureError("candidate byte differs from patch manifest")
    old_byte = (current_byte & ~(0x03 << shift)) | (old_code << shift)
    if old_byte != manifest.get("old_byte"):
        raise FixtureError("manifest old-byte value is inconsistent")

    restored = bytearray(candidate)
    restored[absolute_byte] = old_byte
    result = bytes(restored)
    if sha256_hex(result) != manifest.get("base_sha256"):
        raise FixtureError("reversed fixture SHA-256 differs from original")
    parse_synthetic_fixture(result)
    return result