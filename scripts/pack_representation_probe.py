"""Package a reproducible flat/stair subset without changing the source cache."""

import argparse
import copy
import io
import json
from pathlib import Path
import random
import tarfile
import hashlib
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cache = Path(args.cache)
    manifest = json.loads((cache/"manifest.json").read_text())
    records = []
    rng = random.Random(20261021)
    for split, count in (("train", 16), ("validation", 4)):
        for stairs in (False, True):
            eligible = [r for r in manifest["records"] if r["split"] == split
                        and 128 <= r["frames"] <= 800
                        and ("stairs" in r["source"].lower()) == stairs]
            rng.shuffle(eligible)
            if len(eligible) < count:
                raise ValueError(f"Insufficient {split} stairs={stairs}: {len(eligible)}")
            records.extend(copy.deepcopy(eligible[:count]))
    manifest["records"] = records
    paths = {r["path"] for r in records}
    for record in records:
        paths.update(v["path"] for v in record.get("variants", []))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        hashes = {}
        for relative in sorted(paths):
            item = torch.load(cache/relative, map_location="cpu", weights_only=False)
            if "erp_cache" in item:
                observation = torch.load(item.pop("erp_cache"), map_location="cpu", weights_only=False)
                item.update(depth=observation["depth"], valid=observation["valid"])
            buffer = io.BytesIO()
            torch.save(item, buffer)
            data = buffer.getvalue()
            hashes[relative] = hashlib.sha256(data).hexdigest()
            entry = tarfile.TarInfo(relative)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        for record in records:
            record["cache_sha256"] = hashes[record["path"]]
            for variant in record.get("variants", []):
                variant["cache_sha256"] = hashes[variant["path"]]
        data = json.dumps(manifest, indent=2).encode()
        entry = tarfile.TarInfo("manifest.json")
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
    print(json.dumps(dict(records=len(records), files=len(paths), bytes=output.stat().st_size)))


if __name__ == "__main__":
    main()
