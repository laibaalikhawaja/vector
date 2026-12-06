import assert from 'node:assert/strict';
import test from 'node:test';
import { preprocessForCnc } from './preprocessor';
import { SAMPLE_FIXTURES } from './samples';
import { RasterBuffer } from './types';
import { vectorizeCncRaster } from './vectorizer';

function buildNoisyCubeAndLogoRaster(unevenBg: boolean): RasterBuffer {
  const w = 640;
  const h = 440;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      let bg = unevenBg ? 236 - Math.round(16 * (x / w) + 12 * (y / h)) : 255;
      if (unevenBg && (x * 73 + y * 139) % 197 === 0) {
        bg -= 28;
      }
      data[idx] = bg;
      data[idx + 1] = bg;
      data[idx + 2] = bg;
      data[idx + 3] = 255;
    }
  }

  const fillPoly = (pts: Array<[number, number]>, rgb: [number, number, number]) => {
    let minY = h;
    let maxY = 0;
    let minX = w;
    let maxX = 0;
    for (const [px, py] of pts) {
      minY = Math.min(minY, py);
      maxY = Math.max(maxY, py);
      minX = Math.min(minX, px);
      maxX = Math.max(maxX, px);
    }
    for (let y = Math.max(0, Math.floor(minY) - 1); y <= Math.min(h - 1, Math.ceil(maxY) + 1); y++) {
      for (let x = Math.max(0, Math.floor(minX) - 1); x <= Math.min(w - 1, Math.ceil(maxX) + 1); x++) {
        let cov = 0;
        for (let sy = 0; sy < 2; sy++) {
          for (let sx = 0; sx < 2; sx++) {
            const tx = x + 0.25 + sx * 0.5;
            const ty = y + 0.25 + sy * 0.5;
            let inside = false;
            for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
              const [xi, yi] = pts[i];
              const [xj, yj] = pts[j];
              if (yi > ty !== yj > ty && tx < ((xj - xi) * (ty - yi)) / (yj - yi) + xi) {
                inside = !inside;
              }
            }
            if (inside) cov += 0.25;
          }
        }
        if (cov > 0) {
          const idx = (y * w + x) * 4;
          const jitter = unevenBg ? ((x * 31 + y * 17) % 19) - 9 : 0;
          data[idx] = Math.max(0, Math.min(255, Math.round(data[idx] * (1 - cov) + (rgb[0] + jitter) * cov)));
          data[idx + 1] = Math.max(0, Math.min(255, Math.round(data[idx + 1] * (1 - cov) + (rgb[1] + jitter) * cov)));
          data[idx + 2] = Math.max(0, Math.min(255, Math.round(data[idx + 2] * (1 - cov) + (rgb[2] + jitter) * cov)));
        }
      }
    }
  };

  // Three-face isometric cube with diagonal straight edges
  fillPoly(
    [
      [150, 90],
      [235, 138],
      [150, 186],
      [65, 138],
    ],
    [224, 72, 46],
  );
  fillPoly(
    [
      [65, 138],
      [150, 186],
      [150, 286],
      [65, 238],
    ],
    [36, 48, 68],
  );
  fillPoly(
    [
      [150, 186],
      [235, 138],
      [235, 238],
      [150, 286],
    ],
    [156, 42, 32],
  );

  // Geometric block 'D' with counter hole + 'C'
  fillPoly(
    [
      [290, 130],
      [410, 130],
      [410, 250],
      [290, 250],
    ],
    [28, 32, 42],
  );
  fillPoly(
    [
      [320, 160],
      [375, 160],
      [375, 220],
      [320, 220],
    ],
    [245, 245, 245],
  );
  fillPoly(
    [
      [440, 130],
      [560, 130],
      [560, 160],
      [472, 160],
      [472, 220],
      [560, 220],
      [560, 250],
      [440, 250],
    ],
    [28, 32, 42],
  );

  return { width: w, height: h, data };
}

test('Clean Vector Quality: suppresses micro-fragment pocket explosion and fits straight lines on noisy cube/logo rasters', () => {
  for (const uneven of [false, true]) {
    const res = vectorizeCncRaster(buildNoisyCubeAndLogoRaster(uneven), 400, 'auto');
    assert.equal(res.resolvedMode, 'contour_logo');
    assert.ok(
      res.holeCount <= 3,
      `Expected no micro-pocket explosion (<=3 holes) for uneven=${uneven}, got ${res.holeCount}`,
    );
    assert.ok(
      res.lineCount >= 22,
      `Expected straight cube/block edges to stay lines (>=22) for uneven=${uneven}, got ${res.lineCount}`,
    );
    assert.ok(
      res.bezierCount <= (uneven ? 6 : 2),
      `Expected minimal Beziers for uneven=${uneven}, got ${res.bezierCount}`,
    );
  }
});

test('Clean Vector Quality: 3DCenter logo stays zero-Bezier and identical across 100mm, 400mm, and 500mm widths', () => {
  const logo = SAMPLE_FIXTURES.find((f) => f.id === '3dcenter-logo')!;
  const base = vectorizeCncRaster(logo.buildBuffer(), 100, 'auto');
  assert.equal(base.bezierCount, 0);

  for (const widthMm of [400, 500]) {
    const scaled = vectorizeCncRaster(logo.buildBuffer(), widthMm, 'auto');
    assert.equal(scaled.resolvedMode, 'polygonal_fretwork');
    assert.equal(scaled.bezierCount, 0, `Expected 0 Beziers at ${widthMm}mm, got ${scaled.bezierCount}`);
    assert.equal(scaled.outerCount, base.outerCount);
    assert.equal(scaled.holeCount, base.holeCount);
    assert.equal(scaled.arcCount, base.arcCount);
    assert.equal(scaled.lineCount, base.lineCount);
  }
});

test('Clean Vector Quality: retains smooth curves on curved emblems and keeps crisp binary rasters unblurred', () => {
  const emblem = SAMPLE_FIXTURES.find((f) => f.id === 'multicolor-emblem')!;
  const emblemRes = vectorizeCncRaster(emblem.buildBuffer(), 120, 'auto');
  assert.equal(emblemRes.resolvedMode, 'contour_logo');
  assert.ok(emblemRes.bezierCount > 0, `Expected smooth Beziers on emblem curves, got ${emblemRes.bezierCount}`);

  const bw = 200;
  const bh = 200;
  const bData = new Uint8ClampedArray(bw * bh * 4).fill(255);
  for (let y = 40; y < 160; y++) {
    for (let x = 40; x < 160; x++) {
      const i = (y * bw + x) * 4;
      bData[i] = 0;
      bData[i + 1] = 0;
      bData[i + 2] = 0;
    }
  }
  const pre = preprocessForCnc({ width: bw, height: bh, data: bData });
  assert.equal(pre.smoothingRadiusPx, 0);
});
