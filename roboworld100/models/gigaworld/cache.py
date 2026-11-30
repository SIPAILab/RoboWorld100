"""Process-safe atomic shared storage; interrupted files are never published."""

import fcntl
import hashlib
import json
import os
import uuid
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("w") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class AtomicWindowCache:
    def __init__(self, root):
        self.root = Path(root)

    def get_or_create(self, key, encode):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache key must be a sha256 digest")
        folder = self.root / key[:2]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (key + ".pt")
        receipt = folder / (key + ".json")
        with (folder / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists() and receipt.exists():
                try:
                    record = json.loads(receipt.read_text())
                    if (
                        record["key"] == key
                        and record["size"] == path.stat().st_size
                        and record["sha256"] == sha(path)
                    ):
                        return path, False
                except (KeyError, ValueError, OSError):
                    pass
            temp = folder / (key + "." + uuid.uuid4().hex + ".tmp")
            try:
                encode(temp)
                if not temp.exists() or not temp.stat().st_size:
                    raise ValueError("encoder produced no complete cache")
                record = dict(key=key, size=temp.stat().st_size, sha256=sha(temp))
                with temp.open("rb") as stream:
                    os.fsync(stream.fileno())
                os.replace(temp, path)
                atomic_json(receipt, record)
            finally:
                temp.unlink(missing_ok=True)
            return path, True
