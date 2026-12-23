"""Read-only MLX checkpoint inspection."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

BLOCK = 262144


def coordinate(offset, shape):
    return list(map(int, np.unravel_index(offset, shape)))


def inspect_tensor(tensor):
    shape = list(tensor.shape)
    size = tensor.size
    flat = tensor.reshape(-1)
    errors, warnings, blocks, energy = [], [], [], []
    result = dict(shape=shape, dtype=str(tensor.dtype), size=size,
                  errors=errors, warnings=warnings, blocks=blocks)
    if not size:
        errors.append("empty tensor")
        return result
    if tensor.dtype == mx.complex64:
        raise ValueError("complex weights unsupported")
    digest = hashlib.sha256()
    invalid = zeros = 0
    peak = -1
    low, high = math.inf, -math.inf
    # Up to 32 contiguous regions for the display, smaller blocks for hashing.
    width = math.ceil(size / 32)
    for start in range(0, size, width):
        end = min(size, start + width)
        power = 0.0
        for pos in range(start, end, BLOCK):
            part = flat[pos:min(pos + BLOCK, end)]
            raw = np.asarray(part.view(mx.uint8)).tobytes()
            digest.update(raw)
            blocks.append([pos, hashlib.sha256(raw).hexdigest()])
            if tensor.dtype == mx.bfloat16:
                part = part.astype(mx.float32)
            values = np.asarray(part).astype(np.float64)
            bad = ~np.isfinite(values)
            if bad.any():
                if not invalid:
                    result["first_invalid"] = coordinate(pos + int(bad.argmax()), shape)
                invalid += int(bad.sum())
                values[bad] = 0
            zeros += int(np.count_nonzero(values == 0)) - int(bad.sum())
            low = min(low, values.min().item())
            high = max(high, values.max().item())
            np.abs(values, out=values)
            i = int(values.argmax())
            if values[i] > peak:
                peak = float(values[i])
                result["peak_at"] = coordinate(pos + i, shape)
            power += float(np.sum(values * values))
        energy.append(math.sqrt(power / (end - start)))
    rms = math.sqrt(sum(x*x*min(width, size-i*width)
                        for i, x in enumerate(energy)) / size)
    result.update(sha256=digest.hexdigest(), invalid=invalid, zeros=zeros,
                  peak=peak, rms=rms, profile=energy)
    if invalid:
        errors.append(f"{invalid} nonfinite, first at {result['first_invalid']}")
    elif size >= 16 and low == high:
        warnings.append("all zero" if not peak else "constant")
    elif rms and peak > 32 * rms:
        warnings.append(f"peak {peak/rms:.1f}x RMS at {result['peak_at']}")
    return result


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def checkpoint(path):
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix in (".safetensors", ".npz"))
        indexes = list(path.glob("*.safetensors.index.json"))
    else:
        files, indexes = [path], []
    if len(indexes) > 1:
        raise ValueError("multiple shard indexes")
    expected = None
    if indexes:
        expected = json.loads(indexes[0].read_text(), object_pairs_hook=unique)["weight_map"]
        if not isinstance(expected, dict) or not expected:
            raise ValueError("invalid weight_map")
    actual = {}
    for file in files:
        if file.suffix not in (".safetensors", ".npz"):
            raise ValueError("expected .safetensors, .npz or model directory")
        weights = mx.load(str(file))
        if not weights:
            raise ValueError(f"empty shard {file.name}")
        for name, tensor in weights.items():
            if name in actual:
                raise ValueError(f"duplicate tensor {name!r}")
            actual[name] = file.name
            yield name, tensor
        del weights
    if expected is not None and actual != expected:
        wrong = sorted(k for k in expected.keys() | actual.keys()
                       if expected.get(k) != actual.get(k) or k not in actual)
        raise ValueError(f"shard index mismatch for {len(wrong)} keys: {wrong[:5]}")


def audit(items, baseline=None):
    tensors, seen, errors = {}, {}, []
    for name, tensor in items:
        if name in tensors:
            raise ValueError(f"duplicate tensor {name!r}")
        row = tensors[name] = inspect_tensor(tensor)
        if tensor.size >= 1024 and row.get("rms"):
            key = (tuple(tensor.shape), row["dtype"], row["sha256"])
            if key in seen:
                row["warnings"].append(f"identical to {seen[key]!r}")
            seen.setdefault(key, name)
    if not tensors:
        raise ValueError("no tensors found")
    # Adjacent projections can amplify the same hidden channel.
    for name, up in tensors.items():
        if not name.endswith("fc1.weight"):
            continue
        down = tensors.get(name[:-10] + "fc2.weight")
        if not down or len(up["shape"]) != 2 or down["shape"] != up["shape"][::-1]:
            continue
        if all(r.get("rms") and r["peak"] > 32 * r["rms"] for r in (up, down)):
            channel = up["peak_at"][0]
            if channel == down["peak_at"][1]:
                up["warnings"].append(f"peak aligns with fc2 on hidden channel {channel}")
    if baseline is not None:
        if baseline["version"] != 1 or baseline["errors"]:
            raise ValueError("expected a successful v1 baseline")
        ref = baseline["tensors"]
        for name in sorted(ref.keys() - tensors.keys()):
            errors.append(f"missing {name!r}")
        for name, row in tensors.items():
            if name not in ref:
                errors.append(f"unexpected {name!r}")
                continue
            old = ref[name]
            if old["shape"] != row["shape"] or old["dtype"] != row["dtype"]:
                row["errors"].append("shape or dtype changed")
            elif old["sha256"] != row.get("sha256"):
                previous = dict(old["blocks"])
                changed = [p for p, h in row["blocks"] if previous.get(p) != h]
                row["changed_offsets"] = changed
                row["errors"].append(f"{len(changed)} changed blocks, first starts at {changed[0]}")
    for name, row in tensors.items():
        errors.extend(f"{name!r}: {msg}" for msg in row["errors"])
    return dict(version=1, tensors=tensors, errors=errors,
                elements=sum(r["size"] for r in tensors.values()))


def audit_model(model, baseline=None, *, unpack=False):
    from mlx.utils import tree_flatten
    def parameters():
        yield from tree_flatten(model.parameters())
        if unpack:
            import mlx.nn as nn
            for name, layer in model.named_modules():
                if isinstance(layer, nn.QuantizedLinear):
                    weight = mx.dequantize(layer.weight, layer.scales, layer.biases,
                                           group_size=layer.group_size, bits=layer.bits,
                                           mode=layer.mode)
                    yield f"{name}.decoded_weight".lstrip("."), weight
    return audit(parameters(), baseline)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--json", type=Path, help="new report file")
    parser.add_argument("--all", action="store_true", help="display every tensor")
    parser.add_argument("--strict", action="store_true", help="fail on warnings too")
    args = parser.parse_args(argv)
    try:
        baseline = json.loads(args.baseline.read_text(), object_pairs_hook=unique) if args.baseline else None
        report = audit(checkpoint(args.path), baseline)
        if args.json:
            with args.json.open("x") as out:
                json.dump(report, out, allow_nan=False, indent=2)
    except Exception as exc:
        parser.exit(2, f"Scan incomplete: {exc}\n")
    warnings = 0
    for name, row in report["tensors"].items():
        warnings += len(row["warnings"])
        if args.all or row["warnings"] or row["errors"]:
            values = row.get("profile", [])
            scale = max(values, default=0) or 1
            strip = "".join("·▁▂▃▄▅▆▇█"[math.ceil(v/scale*8)] for v in values)
            print(f"{strip:32} {name!r} {row['shape']}", *row["warnings"])
    for msg in report["errors"]:
        print("ERROR", msg)
    print(f"{len(report['tensors']):,} tensors | {report['elements']:,} elements | "
          f"{len(report['errors'])} errors | {warnings} warnings")
    return int(bool(report["errors"] or (args.strict and warnings)))


if __name__ == "__main__":
    raise SystemExit(main())
