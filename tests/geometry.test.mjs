import test from "node:test";
import assert from "node:assert/strict";
import { point } from "../app/geometry.ts";
for (const study of [0, 1, 2]) {
  test(
    "Study " + (study + 1) + " has a closed curve and valid ring projections",
    () => {
      for (const phase of [0, 1, 3, 6, 10]) {
        const sample = (t) => point(t, study, phase, phase * 0.5);
        const end = sample(2 * Math.PI);
        sample(0).forEach((value, i) =>
          assert.ok(Math.abs(value - end[i]) < 1e-10),
        );
        for (let t = 0; t < 2 * Math.PI; t += 0.02) {
          const [x, y, z, r] = sample(t);
          const [u, v, w] = sample(t + 0.0001);
          assert.ok(r > 0 && Math.hypot(x - u, y - v, z - w) > 1e-10);
        }
      }
    },
  );
}
