"""Audit the compressed library sizes in the paired communication experiment."""

import hashlib
import json
import struct
import zlib

from .archive import blocks, DATA, MAIN, METHODS, OUT


def main():
    audit = json.loads((DATA / "communication/compressed_candidate_storage.json").read_text())
    results = {}
    for method in METHODS:
        stream = hashlib.sha256()
        sizes = []
        original = 0
        for idx, raw, _ in blocks(method):
            original += len(raw)
            packed = zlib.compress(raw, 9)
            assert zlib.decompress(packed) == raw
            stream.update(struct.pack("<II", idx, len(packed)))
            stream.update(packed)
            sizes.append(8 + len(packed))
        saved = (MAIN / f"{method}.agent_zlib").read_bytes()
        assert hashlib.sha256(saved).hexdigest() == audit[method]["sha256"]
        assert original == audit[method]["original_compact_bytes"]
        results[method] = dict(
            compact=original,
            archived_bytes=len(saved),
            recompressed_bytes=sum(sizes),
            min_bytes=min(sizes),
            max_bytes=max(sizes),
            same_bytes=stream.hexdigest() == audit[method]["sha256"],
            zlib=zlib.ZLIB_RUNTIME_VERSION,
        )
        print(method, results[method])
    OUT.mkdir(exist_ok=True)
    (OUT / "storage_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
