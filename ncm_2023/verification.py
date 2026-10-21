"""Canonical, order-independent fingerprints for QPR output sets and inputs."""

from __future__ import annotations

from hashlib import sha256
from struct import pack

import numpy as np


_MODULUS = 1 << 256


class BoundarySetFingerprint:
    """Stream a set fingerprint without retaining the boundary vectors.

    A lower-boundary vector is represented canonically by its positive integer
    level and the sorted identifiers of the path edges carrying that level.
    Each serialized vector is hashed separately.  Modular addition and XOR of
    the individual digests make the final fingerprint independent of the
    enumeration order.  The solution count is included in the final SHA-256
    digest, so the check is also sensitive to multiplicity.
    """

    __slots__ = ("count", "digest_sum", "digest_xor")

    def __init__(self) -> None:
        self.count = 0
        self.digest_sum = 0
        self.digest_xor = 0

    def add(self, edge_ids: list[int], level: int) -> None:
        ordered = sorted(edge_ids)
        payload = pack(">QQ", int(level), len(ordered))
        payload += b"".join(pack(">Q", edge_id) for edge_id in ordered)
        value = int.from_bytes(sha256(payload).digest(), "big")
        self.count += 1
        self.digest_sum = (self.digest_sum + value) % _MODULUS
        self.digest_xor ^= value

    def hexdigest(self) -> str:
        payload = (
            pack(">Q", self.count)
            + self.digest_sum.to_bytes(32, "big")
            + self.digest_xor.to_bytes(32, "big")
        )
        return sha256(payload).hexdigest()


def instance_sha256(arguments: dict[str, object]) -> str:
    """Return a stable SHA-256 digest of a complete solver input."""
    digest = sha256()
    for name in ("adjacency", "capacities", "costs", "lead_times"):
        matrix = np.asarray(arguments[name], dtype="<i8", order="C")
        digest.update(name.encode("ascii") + b"\0")
        digest.update(pack(">QQ", *matrix.shape))
        digest.update(matrix.tobytes(order="C"))
    for name in ("demand", "budget", "time_limit", "source", "sink"):
        digest.update(name.encode("ascii") + b"\0" + pack(">q", int(arguments[name])))
    digest.update(b"directed\0" + (b"1" if bool(arguments.get("directed", False)) else b"0"))
    return digest.hexdigest()


__all__ = ["BoundarySetFingerprint", "instance_sha256"]
