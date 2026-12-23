# MLX Debugger

Inspect every loaded weight on Apple silicon. See where a tensor concentrates its energy, trace extreme values across paired MLP projections, and locate changes against a trusted snapshot. Scans are read-only and local.

## Run

Use Python 3.10+ with MLX and Metal support. From this directory run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mlx-debug ./model --all --json scan.json
python -m unittest
```

Pass a single safetensors or NPZ file, or a directory containing all shards of one model. Directory scans include every top-level file in those formats and verify the exact tensor-to-file mapping when a single safetensors index is present. Use the directory for sharded models. A single-file scan cannot detect omitted shards.

## Read the output

```text
▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃█▃▃▃▃▃▃▃▃▃▃▃▃▃▃ 'blocks.7.mlp.fc1.weight' [768, 192] peak 39.2x RMS at [417, 39]
```

Each bar shows root mean square magnitude in one contiguous region of the flattened tensor. Up to 32 bars share a scale within each tensor. A dot means zero. Nonfinite values count as zero for this display and RMS, and separately trigger errors with a count and first coordinate. Coordinates are zero-based.

By default only findings and totals appear. Warnings include constant tensors of at least 16 elements, exact nonzero copies of at least 1,024 elements, peaks above 32 times RMS, and aligned peaks on the same hidden channel of matching fc1 and fc2 matrices. Inspect these before editing weights. Tied embeddings, normalization and trained features can all produce legitimate warnings.

## Detect silent changes

```sh
mlx-debug ./trusted --json reference.json
mlx-debug ./candidate --baseline reference.json --json comparison.json
```

Reports must use new filenames. Keep the reference from a known-good model. Comparisons check names, shapes, dtypes and SHA-256 of every loaded tensor's bytes. The JSON lists changed block starts as flat element offsets. Each block ends at the next offset in `blocks` or the tensor size. Blocks contain at most 262,144 elements. Shard layout and container metadata are outside this comparison.

Exit code 0 means no errors, 1 means findings that fail the scan (including warnings under `--strict`), and 2 means an incomplete scan or usage error. Without an index or reference, missing tensors may go undetected. A clean scan cannot establish inference quality.

## Live MLX models

```python
from mlx_debugger import audit_model

report = audit_model(model, unpack=True)
print(report["errors"])
```

This traverses all parameters including frozen ones. File scans inspect packed integers and companion tensors as stored. For live MLX QuantizedLinear layers, unpack=True also scans reconstructed weights using the layer's own quantization settings. These additional tensors count toward totals. Compare reports made with the same options. Allow memory for a loaded shard or model and any decoded matrix. Complex weights are unsupported.

## MLX visual tribute

The root Next.js app presents three interactive studies of MLX. It runs independently of the Python debugger. Use Node.js 22.18+ and run `npm ci` followed by `npm run dev`. Open http://localhost:3000 to explore the studies, drag a sculpture or save a 2400 × 2400 PNG.

Run `npm test` and `npm run typecheck` to check the geometry and types. Run `npm run build` followed by `npm start` for a production preview.
