import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_debugger import audit, audit_model, checkpoint, inspect_tensor, main


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_live(self):
        model = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        self.assertEqual(audit_model(model)["elements"], 58)

    def test_last_element(self):
        x = mx.ones((3, 300001), mx.bfloat16)
        x[0, 1] = float("inf")
        x[-1, -1] = float("nan")
        row = inspect_tensor(x)
        self.assertEqual(row["invalid"], 2)
        self.assertEqual(row["first_invalid"], [0, 1])

    def test_quantized(self):
        layer = nn.QuantizedLinear(128, 64, bits=4)
        report = audit_model(layer, unpack=True)
        self.assertEqual(report["tensors"]["decoded_weight"]["size"], 8192)
        self.assertIn("scales", report["tensors"])
        self.assertFalse(report["errors"])

    def test_bit_change(self):
        x = mx.arange(128, dtype=mx.uint32)
        ref = audit([("a", x)])
        x[-1] = 126
        report = audit([("a", x)], ref)
        self.assertEqual(report["tensors"]["a"]["changed_offsets"], [124])

    def test_shards(self):
        index = self.root / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map":{"a":"1.safetensors","b":"2.safetensors"}}))
        mx.save_safetensors(str(self.root / "1.safetensors"), {"a":mx.arange(3)})
        with self.assertRaisesRegex(ValueError, "index mismatch"):
            audit(checkpoint(self.root))
        mx.save_safetensors(str(self.root / "2.safetensors"), {"b":mx.arange(7)})
        self.assertEqual(audit(checkpoint(self.root))["elements"], 10)
        mx.save_safetensors(str(self.root / "3.safetensors"), {"b":mx.arange(7)})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(checkpoint(self.root))

    def test_cli(self):
        file = str(self.root / "x.npz")
        mx.savez(file, w=mx.zeros(64))
        out = str(self.root / "result.json")
        self.assertEqual(main([file, "--json", out]), 0)
        self.assertEqual(main([file, "--strict"]), 1)
        self.assertEqual(main([file, "--baseline", out]), 0)
        mx.savez(file, w=mx.ones(32), extra=mx.array(1))
        self.assertEqual(main([file, "--baseline", out]), 1)

    def test_empty(self):
        self.assertTrue(inspect_tensor(mx.zeros((0, 2)))["errors"])

    def test_copy(self):
        x = mx.arange(1024)
        self.assertTrue(audit([("x", x), ("y", x)])["tensors"]["y"]["warnings"])
