const { sin, cos, PI, hypot } = Math;
export function point(
  t: number,
  study: number,
  phase: number,
  rotation: number,
) {
  let x, y, z, r;
  if (study === 0) {
    x = sin(t) + 2 * sin(2 * t);
    y = cos(t) - 2 * cos(2 * t);
    z = -1.15 * sin(3 * t);
    r = 0.79;
  } else if (study === 1) {
    x = 2.8 * cos(t);
    y = 1.35 * sin(2 * t + phase * 0.5);
    z = 1.8 * sin(t);
    r = 0.76 + 0.28 * cos(3 * t - phase);
  } else {
    const d = 2 + 0.58 * cos(5 * t + phase);
    x = d * cos(t);
    y = d * sin(t);
    z = sin(5 * t + phase);
    r = 0.52 + 0.19 * sin(5 * t + phase);
  }
  const a = rotation + 0.32 * sin(phase * 0.41),
    b = 0.28 * cos(phase * 0.53),
    c = -0.32 + 0.1 * sin(phase * 0.3);
  const u = x * cos(a) + z * sin(a),
    v = z * cos(a) - x * sin(a),
    w = y * cos(b) - v * sin(b);
  return [
    u * cos(c) - w * sin(c),
    u * sin(c) + w * cos(c),
    y * sin(b) + v * cos(b),
    r,
  ];
}
export function draw(
  ctx: CanvasRenderingContext2D,
  study: number,
  phase: number,
  rotation: number,
  width: number,
) {
  const canvas = ctx.canvas;
  const W = canvas.width,
    H = canvas.height;
  ctx.resetTransform();
  ctx.fillStyle = "#f8f8f5";
  ctx.fillRect(0, 0, W, H);
  const rings = [];
  let left = Infinity,
    right = -Infinity,
    top = Infinity,
    bottom = -Infinity;
  const count = Math.round(
    (study === 0 ? 420 : 300) * Math.min(1, Math.max(0.58, width / 620)),
  );
  for (let n = 0; n < count; n++) {
    const t = (n * 2 * PI) / count;
    const [x, y, z, r] = point(t, study, phase, rotation),
      [u, v, w] = point(t + 0.0001, study, phase, rotation);
    // Project each cross-section perpendicular to the tangent onto the canvas.
    const length = hypot(u - x, v - y, w - z);
    const rx = (r * hypot(v - y, w - z)) / length,
      ry = (r * hypot(u - x, w - z)) / length;
    left = Math.min(left, x - rx);
    right = Math.max(right, x + rx);
    top = Math.min(top, y - ry);
    bottom = Math.max(bottom, y + ry);
    rings.push({
      x,
      y,
      z,
      r,
      minor: (r * Math.abs(w - z)) / length,
      angle: Math.atan2(v - y, u - x),
      t,
    });
  }
  const scale = 0.94 * Math.min(W / (right - left), H / (bottom - top));
  ctx.translate(
    (W - scale * (right + left)) / 2,
    (H - scale * (bottom + top)) / 2,
  );
  ctx.scale(scale, scale);
  ctx.fillStyle = "#f8f8f5";
  ctx.lineWidth = Math.max(1, (1.08 * W) / width) / scale;
  for (const ring of rings.sort((a, b) => a.z - b.z)) {
    const { x, y, r, minor, angle, t } = ring;
    ctx.beginPath();
    ctx.ellipse(x, y, minor, r, angle, 0, 2 * PI);
    ctx.fill();
    ctx.strokeStyle = cos(t - phase - 1.6) > 0.992 ? "#ff5017" : "#171715";
    ctx.stroke();
  }
}
