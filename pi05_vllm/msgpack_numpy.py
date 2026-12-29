"""openpi_client.msgpack_numpy wire format (NumPy arrays in msgpack, no pickle), without the openpi dependency."""

from __future__ import annotations

import functools
import math
from typing import Any

import msgpack
import numpy as np

ALLOWED_DTYPE_KINDS = ("b", "i", "u", "f")
MAX_NDIM = 4
MAX_ARRAY_ELEMENTS = 16 * 1024 * 1024  # 16M elements (~48 MB RGB 4K upper bound; blocks shape bombs)
_UNPACK_LIMITS = {
    "max_array_len": 131_072,
    "max_map_len": 1_024,
    "max_str_len": 1_048_576,
    "max_ext_len": 1_048_576,
}


def validate_wire_dtype(raw_dtype: Any) -> np.dtype:
    """Parse and validate a wire-transmitted NumPy dtype, rejecting object/void/structured/complex types."""
    if isinstance(raw_dtype, bytes):
        try:
            raw_dtype = raw_dtype.decode("ascii")
        except UnicodeDecodeError as e:
            raise ValueError(f"Invalid wire dtype encoding: {raw_dtype!r}") from e
    if not isinstance(raw_dtype, str):
        raise ValueError(f"Wire dtype must be a string, got {type(raw_dtype).__name__}")
    try:
        dt = np.dtype(raw_dtype)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid wire dtype: {raw_dtype!r}") from e
    if dt.kind not in ALLOWED_DTYPE_KINDS or dt.hasobject or dt.names is not None or dt.subdtype is not None:
        raise ValueError(f"Unsupported wire dtype: {dt}")
    return dt


def validate_wire_shape(raw_shape: Any, itemsize: int, nbytes: int) -> tuple[int, ...]:
    """Validate array shape rank, non-negative int dimensions, element ceiling, and exact byte length."""
    if not isinstance(raw_shape, (list, tuple)):
        raise ValueError(f"Wire array shape must be a list or tuple, got {type(raw_shape).__name__}")
    if len(raw_shape) > MAX_NDIM:
        raise ValueError(f"Wire array rank {len(raw_shape)} exceeds maximum {MAX_NDIM}")
    dims: list[int] = []
    for d in raw_shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"Invalid wire array dimension {d!r} in shape {raw_shape!r}")
        dims.append(d)
    shape = tuple(dims)
    numel = math.prod(shape) if shape else 1
    if numel > MAX_ARRAY_ELEMENTS:
        raise ValueError(f"Wire array has {numel} elements, exceeding maximum {MAX_ARRAY_ELEMENTS}")
    expected_nbytes = numel * itemsize
    if nbytes != expected_nbytes:
        raise ValueError(f"Wire array buffer size {nbytes} does not match shape {shape} * itemsize {itemsize} ({expected_nbytes})")
    return shape


def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if not isinstance(obj, dict):
        return obj
    if b"__ndarray__" in obj:
        for req in (b"data", b"dtype", b"shape"):
            if req not in obj:
                raise ValueError(f"Malformed wire ndarray: missing key {req!r}")
        buf = obj[b"data"]
        if not isinstance(buf, (bytes, bytearray, memoryview)):
            raise ValueError(f"Wire ndarray data must be bytes-like, got {type(buf).__name__}")
        dt = validate_wire_dtype(obj[b"dtype"])
        shape = validate_wire_shape(obj[b"shape"], dt.itemsize, len(buf))
        return np.ndarray(buffer=buf, dtype=dt, shape=shape)
    if b"__npgeneric__" in obj:
        for req in (b"data", b"dtype"):
            if req not in obj:
                raise ValueError(f"Malformed wire npgeneric: missing key {req!r}")
        dt = validate_wire_dtype(obj[b"dtype"])
        data = obj[b"data"]
        if isinstance(data, (bytes, bytearray, memoryview)) and len(data) == dt.itemsize:
            return np.frombuffer(data, dtype=dt, count=1)[0]
        return dt.type(data)
    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array, **_UNPACK_LIMITS)
