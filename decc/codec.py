"""Lossless codec audit of recorded I-EPOS packets; not a new network run."""

import json, struct, zlib
import numpy as np

import gzip
from .archive import DATA, OUT

ROOT = DATA / "communication"
OUT.mkdir(exist_ok=True)


def pack(v, bits):
    planes = ((v.astype(np.uint64)[:, None] >> np.arange(bits, dtype=np.uint64)) & 1).astype(
        np.uint8
    )
    return np.packbits(planes.reshape(-1), bitorder="little").tobytes()


def unpack(data, n, bits):
    planes = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[
        : n * bits
    ].reshape(n, bits)
    return (planes.astype(np.uint64) * (1 << np.arange(bits, dtype=np.uint64))).sum(axis=1)


results = {}
for method in ["Baseline", "DECC-UAV"]:
    totals = {
        "messages": 0,
        "previous_bytes": 0,
        "bit_packed_bytes": 0,
        "adaptive_encoded_bytes": 0,
        "nonbinary_messages": 0,
        "max_value": 0,
        "modes": {},
    }
    with gzip.open(ROOT / (method + "_EPOS.bin.gz"), "rb") as f:
        while True:
            length = f.read(4)
            if not length:
                break
            size = struct.unpack(">I", length)[0]
            raw = f.read(size)
            assert len(raw) == size
            dim = struct.unpack(">I", raw[9:13])[0]
            width = raw[13]
            values = np.frombuffer(
                raw[14 : 14 + dim * width], dtype={1: "u1", 2: ">u2", 8: ">f8"}[width]
            )
            assert np.all(values >= 0) and np.all(values == np.floor(values))
            maximum = int(values.max())
            bits = max(1, maximum.bit_length())
            payload = pack(values, bits)
            assert np.array_equal(unpack(payload, dim, bits), values)
            # Header byte formerly held element width; now holds bits per value.
            head = raw[:13] + bytes([bits])
            tail = raw[14 + dim * width :]
            dense = head + payload + tail
            nz = np.flatnonzero(values)
            index_width = 2 if dim <= 65536 else 4
            sparse = (
                head
                + struct.pack(">I", len(nz))
                + nz.astype(">u2" if index_width == 2 else ">u4").tobytes()
                + pack(values[nz], bits)
                + tail
            )
            sparse_indices = np.frombuffer(
                sparse[18 : 18 + len(nz) * index_width], dtype=">u2" if index_width == 2 else ">u4"
            )
            restored = np.zeros(dim, dtype=np.uint64)
            start = 18 + len(nz) * index_width
            plen = (len(nz) * bits + 7) // 8
            restored[sparse_indices] = unpack(sparse[start : start + plen], len(nz), bits)
            assert np.array_equal(restored, values)
            variants = {
                "dense": dense,
                "sparse": sparse,
                "dense_zlib": zlib.compress(dense),
                "sparse_zlib": zlib.compress(sparse),
                "original": raw,
                "original_zlib": zlib.compress(raw),
            }
            assert zlib.decompress(variants["dense_zlib"]) == dense
            assert zlib.decompress(variants["sparse_zlib"]) == sparse
            chosen = min(variants, key=lambda k: len(variants[k]))
            totals["messages"] += 1
            totals["previous_bytes"] += len(raw)
            totals["bit_packed_bytes"] += len(dense) + 1
            totals["adaptive_encoded_bytes"] += len(variants[chosen]) + 1
            totals["nonbinary_messages"] += int(maximum > 1)
            totals["max_value"] = max(totals["max_value"], maximum)
            totals["modes"][chosen] = totals["modes"].get(chosen, 0) + 1
    results[method] = totals
results["scope"] = (
    "Offline lossless re-encoding of recorded simulation messages, same codec for both methods, one codec identifier byte per packet. Not an APF or network simulation, not runtime or peak memory measurement. No network headers included."
)
(OUT / "bit_encoding_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
baseline = json.loads((ROOT / "bit_encoding_audit.json").read_text())
for method in ("Baseline", "DECC-UAV"):
    value = results[method]["adaptive_encoded_bytes"]
    reference = baseline[method]["adaptive_encoded_bytes"]
    print(f"{method}: {value} bytes ({value - reference:+d} vs archive)")
