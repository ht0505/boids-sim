import * as THREE from 'three';
import type { FishDetail } from '../types/simulation';
import { UNDERWATER_OPTICS_GLSL } from './environment';

export interface FishSwimUniforms {
  uTime: { value: number };
  uSwimAmp: { value: number };
  uTurnAmp: { value: number };
  uWaveNum: { value: number };
  uHalfLen: { value: number };
  uSunIntensity: { value: number };
  uClarity: { value: number };
  uFogDensity: { value: number };
  uBlueTint: { value: number };
}

export interface FishAssetBundle {
  geometry: THREE.BufferGeometry;
  material: THREE.MeshStandardMaterial;
  depthMaterial: THREE.MeshDepthMaterial;
  uniforms: FishSwimUniforms;
  dispose: () => void;
}

export interface SardineAssetBundle extends FishAssetBundle {
  swarmGeometry: THREE.BufferGeometry;
  lowGeometry: THREE.BufferGeometry;
  highGeometry: THREE.BufferGeometry;
  fastMaterial: THREE.ShaderMaterial;
}

interface BodyProfile {
  length: number;
  lengthSegs: number;
  radialSegs: number;
  heightAt: (t: number) => number;
  widthAt: (t: number) => number;
  spineYAt: (t: number) => number;
  tailLength: number;
  tailHalfSpan: number;
  tailForkDepth: number;
  dorsalStart: number;
  dorsalEnd: number;
  dorsalHeight: number;
  secondDorsal?: { start: number; end: number; height: number };
  analStart: number;
  analEnd: number;
  analHeight: number;
  pectoralPos: number;
  pectoralLength: number;
  pectoralSpan: number;
  pelvicPos: number;
  pelvicLength: number;
  pelvicHeight: number;
  eyeT: number;
  eyeYOffsetFrac: number;
  eyeRadius: number;
  includeEyeDomes?: boolean;
  thinFins?: boolean;
  finSegScale?: number;
  skipMinorFins?: boolean;
}

class IndexedMeshBuilder {
  public readonly positions: number[] = [];
  public readonly uvs: number[] = [];
  public readonly indices: number[] = [];

  public addVertex(x: number, y: number, z: number, u: number, v: number): number {
    const id = this.positions.length / 3;
    this.positions.push(x, y, z);
    this.uvs.push(u, v);
    return id;
  }

  public addTri(a: number, b: number, c: number): void {
    this.indices.push(a, b, c);
  }

  /**
   * Adds a thin sculpted 3D fin blade (lenticular diamond section tapering cleanly
   * from rootThickness at the base to zero at the outer trailing edge).
   * Separate vertices ensure crisp attachment creases against the body fuselage.
   */
  public addSculptedFinStrip(
    segments: number,
    rootPointAt: (k: number) => [number, number, number, number, number],
    tipPointAt: (k: number) => [number, number, number, number, number],
    thicknessDir: [number, number, number],
    baseThickness: number,
    midThickness: number,
  ): void {
    const tx = thicknessDir[0];
    const ty = thicknessDir[1];
    const tz = thicknessDir[2];

    const rootL: number[] = [];
    const rootR: number[] = [];
    const midL: number[] = [];
    const midR: number[] = [];
    const tipV: number[] = [];

    for (let s = 0; s <= segments; s++) {
      const k = s / segments;
      const r = rootPointAt(k);
      const t = tipPointAt(k);
      const midFrac = 0.42;
      const mx = r[0] + (t[0] - r[0]) * midFrac;
      const my = r[1] + (t[1] - r[1]) * midFrac;
      const mz = r[2] + (t[2] - r[2]) * midFrac;
      const mu = r[3] + (t[3] - r[3]) * midFrac;
      const mv = r[4] + (t[4] - r[4]) * midFrac;

      const edgeTaper = Math.sin(k * Math.PI) * 0.65 + 0.35;
      const bt = baseThickness * edgeTaper;
      const mt = midThickness * edgeTaper;

      rootL.push(this.addVertex(r[0] + tx * bt, r[1] + ty * bt, r[2] + tz * bt, r[3], r[4]));
      rootR.push(this.addVertex(r[0] - tx * bt, r[1] - ty * bt, r[2] - tz * bt, r[3], r[4]));
      midL.push(this.addVertex(mx + tx * mt, my + ty * mt, mz + tz * mt, mu, mv));
      midR.push(this.addVertex(mx - tx * mt, my - ty * mt, mz - tz * mt, mu, mv));
      tipV.push(this.addVertex(t[0], t[1], t[2], t[3], t[4]));
    }

    for (let s = 0; s < segments; s++) {
      // Left side surface
      this.addTri(rootL[s], rootL[s + 1], midL[s + 1]);
      this.addTri(rootL[s], midL[s + 1], midL[s]);
      this.addTri(midL[s], midL[s + 1], tipV[s + 1]);
      this.addTri(midL[s], tipV[s + 1], tipV[s]);

      // Right side surface (opposite winding)
      this.addTri(rootR[s], midR[s + 1], rootR[s + 1]);
      this.addTri(rootR[s], midR[s], midR[s + 1]);
      this.addTri(midR[s], tipV[s + 1], midR[s + 1]);
      this.addTri(midR[s], tipV[s], tipV[s + 1]);
    }
  }

  /** Lightweight double-sided thin fin strip (4× fewer triangles than diamond-section fins). */
  public addThinFinStrip(
    segments: number,
    rootPointAt: (k: number) => [number, number, number, number, number],
    tipPointAt: (k: number) => [number, number, number, number, number],
  ): void {
    const rA: number[] = [];
    const tA: number[] = [];
    const rB: number[] = [];
    const tB: number[] = [];

    for (let s = 0; s <= segments; s++) {
      const k = s / segments;
      const r = rootPointAt(k);
      const t = tipPointAt(k);
      rA.push(this.addVertex(r[0], r[1], r[2], r[3], r[4]));
      tA.push(this.addVertex(t[0], t[1], t[2], t[3], t[4]));
      rB.push(this.addVertex(r[0], r[1], r[2], r[3], r[4]));
      tB.push(this.addVertex(t[0], t[1], t[2], t[3], t[4]));
    }

    for (let s = 0; s < segments; s++) {
      this.addTri(rA[s], rA[s + 1], tA[s + 1]);
      this.addTri(rA[s], tA[s + 1], tA[s]);
      this.addTri(rB[s], tB[s + 1], rB[s + 1]);
      this.addTri(rB[s], tB[s], tB[s + 1]);
    }
  }

  /** Adds a subtle 3D spherical eyeball cap on the side of the head. */
  public addEyeDome(
    cx: number,
    cy: number,
    cz: number,
    radius: number,
    sideSign: number,
    uCenter: number,
    vCenter: number,
    uRadius: number,
    vRadius: number,
  ): void {
    const rings = 5;
    const sectors = 10;
    const ringVerts: number[][] = [];

    for (let r = 0; r <= rings; r++) {
      const phi = (r / rings) * (Math.PI * 0.48); // Hemisphere cap
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      const row: number[] = [];

      for (let s = 0; s < sectors; s++) {
        const theta = (s / sectors) * Math.PI * 2;
        const dy = Math.sin(theta) * sinP;
        const dz = Math.cos(theta) * sinP;
        const dx = sideSign * cosP * 0.56;

        const x = cx + dx * radius;
        const y = cy + dy * radius;
        const z = cz + dz * radius;
        // Align texture UV so +Z points toward nose (-u) and +Y points dorsal (+v)
        const u = uCenter - dz * uRadius;
        const v = vCenter + dy * vRadius;
        row.push(this.addVertex(x, y, z, u, v));
      }
      ringVerts.push(row);
    }

    for (let r = 0; r < rings; r++) {
      const r0 = ringVerts[r];
      const r1 = ringVerts[r + 1];
      for (let s = 0; s < sectors; s++) {
        const sNext = (s + 1) % sectors;
        if (sideSign > 0) {
          this.addTri(r0[s], r1[s], r1[sNext]);
          this.addTri(r0[s], r1[sNext], r0[sNext]);
        } else {
          this.addTri(r0[s], r1[sNext], r1[s]);
          this.addTri(r0[s], r0[sNext], r1[sNext]);
        }
      }
    }
  }

  public build(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(this.positions, 3),
    );
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(this.uvs, 2));
    geometry.setIndex(this.indices);
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    return geometry;
  }
}

/**
 * Builds an indexed, silky-smooth anatomical 3D fish oriented along +Z
 * (nose at +halfLen, tail tip at -halfLen).
 */
function buildFishGeometry(profile: BodyProfile): {
  geometry: THREE.BufferGeometry;
  halfLen: number;
} {
  const { length, lengthSegs, radialSegs, heightAt, widthAt, spineYAt } =
    profile;
  const totalLen = length + profile.tailLength;
  const zOffset = totalLen * 0.5 - profile.tailLength * 0.08;
  const bodyZ = (t: number) => zOffset - t * length;

  const builder = new IndexedMeshBuilder();

  // Shared nose tip vertex
  const noseTipId = builder.addVertex(
    0,
    spineYAt(0),
    bodyZ(0) + length * 0.012,
    0.02,
    0.5,
  );

  // Seamless indexed fuselage rings (ZERO duplicated vertices around seam!)
  const ringIds: number[][] = [];
  for (let i = 0; i <= lengthSegs; i++) {
    const t = i / lengthSegs;
    const z = bodyZ(t);
    const halfH = heightAt(t);
    const halfW = widthAt(t);
    const cy = spineYAt(t);
    const u = 0.02 + t * 0.8;

    const ring: number[] = [];
    for (let j = 0; j < radialSegs; j++) {
      const a = (j / radialSegs) * Math.PI * 2;
      const sinA = Math.sin(a);
      const cosA = Math.cos(a);

      // Subtle hydrodynamic ridge along dorsal spine & fuller rounded lower flank
      const lateralPinch = cosA > 0 ? 1.0 - Math.pow(cosA, 2.2) * 0.14 : 1.0 - Math.pow(-cosA, 3.0) * 0.08;
      const x = sinA * halfW * lateralPinch;
      const y = cy + cosA * halfH;
      // Mirrored UV: v=0.98 dorsal spine, v=0.02 ventral belly (seam-free!)
      const v = 0.5 + cosA * 0.48;

      ring.push(builder.addVertex(x, y, z, u, v));
    }
    ringIds.push(ring);
  }

  // Cap snout nose seamlessly
  for (let j = 0; j < radialSegs; j++) {
    const jNext = (j + 1) % radialSegs;
    builder.addTri(noseTipId, ringIds[0][j], ringIds[0][jNext]);
  }

  // Connect fuselage rings with outward winding
  for (let i = 0; i < lengthSegs; i++) {
    const r0 = ringIds[i];
    const r1 = ringIds[i + 1];
    for (let j = 0; j < radialSegs; j++) {
      const jNext = (j + 1) % radialSegs;
      builder.addTri(r0[j], r1[j], r1[jNext]);
      builder.addTri(r0[j], r1[jNext], r0[jNext]);
    }
  }

  // Cap caudal peduncle cleanly
  const peduncleCenterId = builder.addVertex(
    0,
    spineYAt(1),
    bodyZ(1) - length * 0.01,
    0.82,
    0.5,
  );
  const lastRing = ringIds[lengthSegs];
  for (let j = 0; j < radialSegs; j++) {
    const jNext = (j + 1) % radialSegs;
    builder.addTri(peduncleCenterId, lastRing[jNext], lastRing[j]);
  }

  const includeEyeDomes = profile.includeEyeDomes ?? true;
  const thinFins = profile.thinFins ?? false;
  const segScale = profile.finSegScale ?? 1;
  const finSegs = (base: number) => Math.max(2, Math.round(base * segScale));

  const addFin = (
    segments: number,
    rootPointAt: (k: number) => [number, number, number, number, number],
    tipPointAt: (k: number) => [number, number, number, number, number],
    thicknessDir: [number, number, number],
    baseThickness: number,
    midThickness: number,
  ) => {
    if (thinFins) {
      builder.addThinFinStrip(segments, rootPointAt, tipPointAt);
    } else {
      builder.addSculptedFinStrip(
        segments,
        rootPointAt,
        tipPointAt,
        thicknessDir,
        baseThickness,
        midThickness,
      );
    }
  };

  // 3D Sculpted Eyeballs embedded flush on both sides of the head (skipped for Lv.1 sardines)
  if (includeEyeDomes) {
    const eyeZ = bodyZ(profile.eyeT);
    const eyeY = spineYAt(profile.eyeT) + heightAt(profile.eyeT) * profile.eyeYOffsetFrac;
    const eyeX = widthAt(profile.eyeT) * 0.9;
    const eyeU = 0.02 + profile.eyeT * 0.8;
    const eyeV = 0.5 + profile.eyeYOffsetFrac * 0.48;
    const eyeURad = (profile.eyeRadius / length) * 0.8;
    const eyeVRad = (profile.eyeRadius / (heightAt(0.32) * 2)) * 0.48;

    for (const side of [1, -1]) {
      builder.addEyeDome(
        side * eyeX,
        eyeY,
        eyeZ,
        profile.eyeRadius,
        side,
        eyeU,
        eyeV,
        eyeURad,
        eyeVRad,
      );
    }
  }

  // Forked lunate caudal (tail) fin
  const tailBaseZ = bodyZ(0.95);
  const tailBaseY = spineYAt(0.95);
  const tailBaseH = heightAt(0.95) * 0.88;
  const forkZ = tailBaseZ - profile.tailLength * (1 - profile.tailForkDepth);
  const tipZ = tailBaseZ - profile.tailLength;
  const tailThick = widthAt(0.96) * 0.34;

  for (const side of [1, -1]) {
    addFin(
      finSegs(9),
      (k) => [
        0,
        tailBaseY + side * tailBaseH * (0.04 + k * 0.96),
        tailBaseZ - k * profile.tailLength * 0.14,
        0.825,
        0.5 + side * k * 0.14,
      ],
      (k) => {
        const sweep = Math.pow(k, 0.82);
        const y = tailBaseY + side * profile.tailHalfSpan * (0.06 + sweep * 0.94);
        const z = forkZ + (tipZ - forkZ) * Math.pow(k, 1.28);
        return [0, y, z, 0.97 - (1 - k) * 0.04, 0.5 + side * (0.12 + k * 0.34)];
      },
      [1, 0, 0],
      tailThick,
      tailThick * 0.45,
    );
  }

  // Dorsal fin(s)
  const buildDorsal = (startT: number, endT: number, peakH: number, segs: number) => {
    const finThick = widthAt((startT + endT) * 0.5) * 0.07;
    addFin(
      finSegs(segs),
      (k) => {
        const t = startT + (endT - startT) * k;
        return [
          0,
          spineYAt(t) + heightAt(t) * 0.86,
          bodyZ(t),
          0.02 + t * 0.8,
          0.91,
        ];
      },
      (k) => {
        const t = startT + (endT - startT) * k;
        const shape = Math.sin(Math.pow(k, 0.5) * Math.PI);
        return [
          0,
          spineYAt(t) + heightAt(t) * 0.86 + peakH * shape,
          bodyZ(t) - peakH * 0.48 * shape,
          0.02 + t * 0.8,
          0.99,
        ];
      },
      [1, 0, 0],
      finThick,
      finThick * 0.4,
    );
  };

  buildDorsal(profile.dorsalStart, profile.dorsalEnd, profile.dorsalHeight, 7);
  if (profile.secondDorsal) {
    buildDorsal(
      profile.secondDorsal.start,
      profile.secondDorsal.end,
      profile.secondDorsal.height,
      8,
    );
  }

  // Anal, pectoral, and pelvic fins (skipped on ultra-light Swarm 52t tier)
  if (!profile.skipMinorFins) {
    // Anal fin
    {
      const finThick = widthAt(0.7) * 0.06;
      addFin(
        finSegs(5),
        (k) => {
          const t = profile.analStart + (profile.analEnd - profile.analStart) * k;
          return [
            0,
            spineYAt(t) - heightAt(t) * 0.84,
            bodyZ(t),
            0.02 + t * 0.8,
            0.11,
          ];
        },
        (k) => {
          const t = profile.analStart + (profile.analEnd - profile.analStart) * k;
          const shape = Math.sin(Math.pow(k, 0.55) * Math.PI);
          return [
            0,
            spineYAt(t) - heightAt(t) * 0.84 - profile.analHeight * shape,
            bodyZ(t) - profile.analHeight * 0.5 * shape,
            0.02 + t * 0.8,
            0.02,
          ];
        },
        [1, 0, 0],
        finThick,
        finThick * 0.4,
      );
    }

    // Swept falcate paired pectoral fins
    {
      const t = profile.pectoralPos;
      const baseZ = bodyZ(t);
      const baseW = widthAt(t) * 0.88;
      const baseY = spineYAt(t) - heightAt(t) * 0.24;
      const rootU = 0.02 + t * 0.8;
      const pThick = heightAt(t) * 0.032;

      for (const side of [1, -1]) {
        addFin(
          finSegs(6),
          (k) => [
            side * (baseW - k * baseW * 0.08),
            baseY + (0.14 - k * 0.34) * heightAt(t),
            baseZ - k * profile.pectoralLength * 0.2,
            rootU + k * 0.04,
            0.36 - k * 0.08,
          ],
          (k) => {
            const sweep = Math.sin(k * Math.PI * 0.88);
            return [
              side * (baseW + profile.pectoralSpan * (0.25 + sweep * 0.78)),
              baseY - heightAt(t) * (0.12 + k * 0.38),
              baseZ - profile.pectoralLength * (0.35 + k * 0.68),
              rootU + 0.14 + k * 0.05,
              0.3 - k * 0.08,
            ];
          },
          [0, 1, 0],
          pThick,
          pThick * 0.35,
        );
      }
    }

    // Subtle paired pelvic fins
    {
      const t = profile.pelvicPos;
      const baseZ = bodyZ(t);
      const baseY = spineYAt(t) - heightAt(t) * 0.78;
      const baseW = widthAt(t) * 0.34;
      const rootU = 0.02 + t * 0.8;
      const pvThick = heightAt(t) * 0.025;

      for (const side of [1, -1]) {
        addFin(
          finSegs(4),
          (k) => [
            side * baseW,
            baseY - k * profile.pelvicHeight * 0.22,
            baseZ - k * profile.pelvicLength * 0.28,
            rootU + k * 0.04,
            0.11,
          ],
          (k) => [
            side * (baseW + profile.pelvicHeight * (0.2 + k * 0.26)),
            baseY - profile.pelvicHeight * (0.45 + k * 0.58),
            baseZ - profile.pelvicLength * (0.42 + k * 0.62),
            rootU + 0.08 + k * 0.03,
            0.03,
          ],
          [1, 0, 0],
          pvThick,
          pvThick * 0.4,
        );
      }
    }
  }

  return { geometry: builder.build(), halfLen: totalLen * 0.5 };
}

function createCanvasPair(w: number, h: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire 2D canvas context for fish texture.');
  }
  return { canvas, ctx };
}

function configureTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Computes a true tangent-space RGB normal map via Sobel filter from a heightfield canvas.
 */
function buildNormalMapFromHeightCanvas(
  heightCanvas: HTMLCanvasElement,
  strength: number,
): THREE.CanvasTexture {
  const w = heightCanvas.width;
  const h = heightCanvas.height;
  const ctx = heightCanvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire height canvas context.');
  }
  const src = ctx.getImageData(0, 0, w, h).data;

  const { canvas: outCanvas, ctx: outCtx } = createCanvasPair(w, h);
  const out = outCtx.createImageData(w, h);
  const dst = out.data;

  const sample = (x: number, y: number): number => {
    const cx = x < 0 ? 0 : x >= w ? w - 1 : x;
    const cy = y < 0 ? 0 : y >= h ? h - 1 : y;
    return src[(cy * w + cx) * 4] / 255;
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;

      const invLen = 1 / Math.hypot(dx, dy, dz);
      const idx = (y * w + x) * 4;
      dst[idx] = Math.round((-dx * invLen * 0.5 + 0.5) * 255);
      dst[idx + 1] = Math.round((dy * invLen * 0.5 + 0.5) * 255);
      dst[idx + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      dst[idx + 3] = 255;
    }
  }

  outCtx.putImageData(out, 0, 0);
  return configureTexture(outCanvas, false);
}

/** Deterministic seeded PRNG for rich, reproducible organic textures. */
function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** C0-continuous front/back profile curve with zero discontinuity at peakT. */
function smoothProfile(
  t: number,
  nose: number,
  peakT: number,
  peak: number,
  tail: number,
  frontExp: number,
  backExp: number,
): number {
  if (t <= peakT) {
    const k = Math.max(0, t / peakT);
    return nose + (peak - nose) * Math.pow(Math.sin(k * Math.PI * 0.5), frontExp);
  }
  const k = Math.min(1, (t - peakT) / (1 - peakT));
  return tail + (peak - tail) * (1 - Math.pow(k, backExp));
}

function drawBiologicalScales(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  baseW: number,
  baseH: number,
  mode: 'color' | 'height' | 'metal' | 'rough',
  seed: number,
  alpha: number,
  startFrac = 0.17,
): void {
  const rng = createRng(seed);
  ctx.save();
  const startX = Math.floor(w * startFrac);
  const endX = Math.floor(w * 0.835);

  // Variable-size cycloid scales: slightly fuller mid-flank, finer near head/peduncle/belly
  const xPositions: number[] = [];
  let cursor = startX;
  while (cursor < endX) {
    const u = (cursor - startX) / (endX - startX);
    const sizeFactor = 0.72 + Math.sin(u * Math.PI) * 0.42;
    xPositions.push(cursor);
    cursor += Math.max(6, baseW * sizeFactor);
  }

  for (let row = -1; row < h / baseH + 2; row++) {
    const vBase = (row * baseH) / h;
    // Slightly finer scales near belly & dorsal ridge
    const rowSize = 0.78 + Math.sin(Math.max(0, Math.min(1, vBase)) * Math.PI) * 0.34;
    const y = row * baseH;
    const offset = row % 2 === 0 ? 0 : baseW * 0.46;

    for (let xi = 0; xi < xPositions.length; xi++) {
      const x = xPositions[xi] + offset;
      const u = x / w;
      const jitter = rng() - 0.5;
      const rScale = baseH * 0.62 * rowSize;
      // Soft mask so scales fade gracefully near extreme belly/dorsal/head edges
      const edgeFade =
        Math.min(1, (u - startFrac) * 14) *
        Math.min(1, (0.835 - u) * 12) *
        (0.45 + 0.55 * Math.sin(Math.max(0, Math.min(1, y / h)) * Math.PI));
      if (edgeFade <= 0.05) continue;

      if (mode === 'color') {
        const isDorsal = y < h * 0.36;
        // Soft translucent scale fill variation (NO harsh cartoon outlines)
        const bright = 185 + jitter * 58;
        ctx.globalAlpha = alpha * edgeFade * (0.28 + Math.abs(jitter) * 0.65);
        ctx.fillStyle = isDorsal
          ? `rgb(${Math.round(40 + jitter * 24)}, ${Math.round(92 + jitter * 32)}, ${Math.round(118 + jitter * 30)})`
          : `rgb(${Math.round(bright)}, ${Math.round(bright + 10)}, ${Math.round(bright + 16)})`;
        ctx.beginPath();
        ctx.arc(x, y, rScale, -Math.PI * 0.52, Math.PI * 0.52);
        ctx.fill();

        // Delicate soft rim glint on exposed posterior scale edge
        ctx.globalAlpha = alpha * edgeFade * (isDorsal ? 0.16 : 0.28);
        ctx.strokeStyle = isDorsal ? '#7ab2c8' : '#f2f9fc';
        ctx.lineWidth = 0.85;
        ctx.beginPath();
        ctx.arc(x - 0.8, y, rScale * 0.94, -Math.PI * 0.44, Math.PI * 0.44);
        ctx.stroke();

        // Subtle organic shadow tucked behind overlapping edge
        ctx.globalAlpha = alpha * edgeFade * (isDorsal ? 0.18 : 0.14);
        ctx.strokeStyle = '#1d3a4e';
        ctx.lineWidth = 0.75;
        ctx.beginPath();
        ctx.arc(x + 0.7, y, rScale * 0.98, -Math.PI * 0.46, Math.PI * 0.46);
        ctx.stroke();
      } else if (mode === 'height') {
        ctx.globalAlpha = alpha * edgeFade;
        const g = ctx.createRadialGradient(
          x - rScale * 0.22,
          y,
          0.8,
          x,
          y,
          rScale * 1.05,
        );
        const crest = Math.round(188 + jitter * 22);
        g.addColorStop(0.0, `rgb(${crest},${crest},${crest})`);
        g.addColorStop(0.72, 'rgb(138,138,138)');
        g.addColorStop(1.0, 'rgb(88,88,88)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(x, y, rScale, -Math.PI * 0.5, Math.PI * 0.5);
        ctx.fill();
      } else if (mode === 'metal') {
        // Subtle per-scale guanine platelet reflectance variation
        const v = Math.round(128 + jitter * 48);
        ctx.globalAlpha = alpha * edgeFade;
        ctx.fillStyle = `rgb(${v},${v},${v})`;
        ctx.beginPath();
        ctx.arc(x, y, rScale * 0.88, -Math.PI * 0.48, Math.PI * 0.48);
        ctx.fill();
      } else {
        // Slight per-scale satin roughness variance
        const v = Math.round(92 + jitter * 36);
        ctx.globalAlpha = alpha * edgeFade;
        ctx.fillStyle = `rgb(${v},${v},${v})`;
        ctx.beginPath();
        ctx.arc(x, y, rScale * 0.88, -Math.PI * 0.48, Math.PI * 0.48);
        ctx.fill();
      }
    }
  }
  ctx.restore();
}

function drawOrganicDorsalMottle(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  colors: string[],
  maxYFrac: number,
  seed: number,
  count: number,
): void {
  const rng = createRng(seed);
  ctx.save();
  for (let i = 0; i < count; i++) {
    const cx = rng() * w * 0.84;
    const cy = rng() * h * maxYFrac;
    const rx = 18 + rng() * 68;
    const ry = 6 + rng() * 20;
    const rot = (rng() - 0.5) * 0.42;
    const col = colors[Math.floor(rng() * colors.length)];

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rot);
    ctx.scale(1, ry / rx);
    const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
    grad.addColorStop(0.0, col);
    grad.addColorStop(1.0, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.globalAlpha = 0.24 + rng() * 0.28;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  ctx.restore();
}

function drawRealisticEye(
  ctx: CanvasRenderingContext2D,
  ex: number,
  ey: number,
  outerRadius: number,
  irisOuter: string,
  irisMid: string,
  irisInner: string,
  seed: number,
): void {
  const rng = createRng(seed);
  ctx.save();

  // Subtle recessed orbital shadow ring around eye socket
  const socketGrad = ctx.createRadialGradient(
    ex,
    ey,
    outerRadius * 0.72,
    ex,
    ey,
    outerRadius * 1.38,
  );
  socketGrad.addColorStop(0.0, 'rgba(10, 22, 34, 0.78)');
  socketGrad.addColorStop(0.6, 'rgba(18, 38, 54, 0.36)');
  socketGrad.addColorStop(1.0, 'rgba(18, 38, 54, 0)');
  ctx.fillStyle = socketGrad;
  ctx.beginPath();
  ctx.arc(ex, ey, outerRadius * 1.38, 0, Math.PI * 2);
  ctx.fill();

  // Iris base gradient (slightly darker toward top under brow)
  const irisGrad = ctx.createLinearGradient(
    ex,
    ey - outerRadius,
    ex,
    ey + outerRadius,
  );
  irisGrad.addColorStop(0.0, irisOuter);
  irisGrad.addColorStop(0.42, irisMid);
  irisGrad.addColorStop(1.0, irisInner);
  ctx.fillStyle = irisGrad;
  ctx.beginPath();
  ctx.arc(ex, ey, outerRadius, 0, Math.PI * 2);
  ctx.fill();

  // Fine radial iris fibers
  const fiberCount = 44;
  for (let i = 0; i < fiberCount; i++) {
    const ang = (i / fiberCount) * Math.PI * 2 + (rng() - 0.5) * 0.08;
    const r0 = outerRadius * (0.58 + rng() * 0.08);
    const r1 = outerRadius * (0.86 + rng() * 0.12);
    ctx.strokeStyle =
      rng() > 0.45 ? 'rgba(255, 250, 232, 0.22)' : 'rgba(20, 32, 42, 0.26)';
    ctx.lineWidth = 0.75 + rng() * 0.9;
    ctx.beginPath();
    ctx.moveTo(ex + Math.cos(ang) * r0, ey + Math.sin(ang) * r0);
    ctx.lineTo(ex + Math.cos(ang) * r1, ey + Math.sin(ang) * r1);
    ctx.stroke();
  }

  // Dark limbal ring around iris edge
  ctx.strokeStyle = 'rgba(12, 22, 32, 0.75)';
  ctx.lineWidth = outerRadius * 0.1;
  ctx.beginPath();
  ctx.arc(ex, ey, outerRadius * 0.96, 0, Math.PI * 2);
  ctx.stroke();

  // Crisp deep pupil (no fake painted white dot — real 3D dome catches scene lighting!)
  const pupilGrad = ctx.createRadialGradient(
    ex - outerRadius * 0.08,
    ey - outerRadius * 0.08,
    1,
    ex,
    ey,
    outerRadius * 0.62,
  );
  pupilGrad.addColorStop(0.0, '#040a10');
  pupilGrad.addColorStop(0.84, '#08131d');
  pupilGrad.addColorStop(1.0, '#182b3a');
  ctx.fillStyle = pupilGrad;
  ctx.beginPath();
  ctx.arc(ex, ey, outerRadius * 0.6, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function drawBranchingFinRays(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  strokeStyle: string,
  lineWidth: number,
  rayCount: number,
): void {
  ctx.save();
  ctx.strokeStyle = strokeStyle;
  for (let i = 0; i < rayCount; i++) {
    const frac = i / (rayCount - 1);
    const fy = frac * h;
    const sy = h * 0.5 + (fy - h * 0.5) * 0.22;
    const my = h * 0.5 + (fy - h * 0.5) * 0.62;

    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(w * 0.82, sy);
    ctx.quadraticCurveTo(w * 0.91, my, w * 0.945, h * 0.5 + (fy - h * 0.5) * 0.82);
    ctx.stroke();

    // Subtle secondary bifurcation toward fin margin
    ctx.lineWidth = lineWidth * 0.65;
    const bx = w * 0.94;
    const by = h * 0.5 + (fy - h * 0.5) * 0.8;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(w, fy - 4);
    ctx.moveTo(bx, by);
    ctx.lineTo(w, fy + 4);
    ctx.stroke();
  }
  ctx.restore();
}

function createSardineTextures(eyeU: number, eyeV: number): {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  metalnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} {
  const w = 1024;
  const h = 512;
  const ex = eyeU * w;
  const ey = (1 - eyeV) * h;
  const rng = createRng(40219);

  // 1. Albedo color map — authentic Japanese pilchard (Sardinops melanostictus)
  const { canvas: cColor, ctx } = createCanvasPair(w, h);
  const bodyGrad = ctx.createLinearGradient(0, 0, 0, h);
  bodyGrad.addColorStop(0.0, '#0f2d45'); // Deep marine indigo-teal dorsal
  bodyGrad.addColorStop(0.18, '#1c4f6d'); // Pelagic blue-green back
  bodyGrad.addColorStop(0.32, '#4a7f99'); // Soft steel-teal upper shoulder
  bodyGrad.addColorStop(0.45, '#9ec0cf'); // Natural muted silver-blue transition
  bodyGrad.addColorStop(0.62, '#cedce2'); // Organic pearlescent silver flank
  bodyGrad.addColorStop(0.84, '#dfe8ec'); // Soft cream-silver belly
  bodyGrad.addColorStop(1.0, '#bdd0d8');
  ctx.fillStyle = bodyGrad;
  ctx.fillRect(0, 0, w, h);

  // Organic pelagic camouflage mottling along dorsal ridge
  drawOrganicDorsalMottle(
    ctx,
    w,
    h,
    ['#0b2236', '#15445e', '#266179', '#10334d'],
    0.34,
    1071,
    46,
  );

  // Subtle biological guanine-iridescent cyan & pale-gold shoulder band
  const iridGrad = ctx.createLinearGradient(0, h * 0.27, 0, h * 0.49);
  iridGrad.addColorStop(0.0, 'rgba(34, 126, 152, 0.28)');
  iridGrad.addColorStop(0.48, 'rgba(130, 198, 212, 0.22)');
  iridGrad.addColorStop(0.76, 'rgba(202, 194, 156, 0.14)');
  iridGrad.addColorStop(1.0, 'rgba(202, 224, 232, 0)');
  ctx.fillStyle = iridGrad;
  ctx.fillRect(0, h * 0.27, w, h * 0.22);

  // Layered variable-size natural cycloid scales
  drawBiologicalScales(ctx, w, h, 15, 13, 'color', 8821, 0.85, 0.16);

  // Authentic Maiwashi row of soft-edged blue-slate lateral spots + smaller flecks
  for (let i = 0; i < 8; i++) {
    const sx = w * (0.25 + i * 0.058 + (rng() - 0.5) * 0.012);
    const sy = h * (0.315 + Math.sin(i * 0.72) * 0.014 + (rng() - 0.5) * 0.012);
    const rx = 7.5 + rng() * 5.0;
    const ry = 4.6 + rng() * 3.0;
    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate((rng() - 0.5) * 0.2);
    ctx.scale(1, ry / rx);
    const sg = ctx.createRadialGradient(0, 0, 1, 0, 0, rx);
    sg.addColorStop(0.0, 'rgba(18, 42, 64, 0.62)');
    sg.addColorStop(0.6, 'rgba(26, 56, 80, 0.34)');
    sg.addColorStop(1.0, 'rgba(26, 56, 80, 0)');
    ctx.fillStyle = sg;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Faint secondary fleck
    if (i % 2 === 0) {
      ctx.fillStyle = 'rgba(22, 48, 70, 0.28)';
      ctx.beginPath();
      ctx.ellipse(sx + 16, sy + 9, 4.2, 2.5, 0.1, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Head & layered operculum / preopercle shading
  const cheekGrad = ctx.createRadialGradient(
    w * 0.125,
    h * 0.5,
    6,
    w * 0.125,
    h * 0.52,
    h * 0.22,
  );
  cheekGrad.addColorStop(0.0, 'rgba(218, 232, 238, 0.42)');
  cheekGrad.addColorStop(0.65, 'rgba(164, 196, 208, 0.18)');
  cheekGrad.addColorStop(1.0, 'rgba(164, 196, 208, 0)');
  ctx.fillStyle = cheekGrad;
  ctx.fillRect(w * 0.05, h * 0.28, w * 0.14, h * 0.48);

  // Soft dark gill slit margin & layered operculum arc
  ctx.save();
  ctx.strokeStyle = 'rgba(14, 34, 52, 0.68)';
  ctx.lineWidth = 6.0;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(w * 0.132, h * 0.52, h * 0.225, -Math.PI * 0.36, Math.PI * 0.42);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(228, 240, 246, 0.52)';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.arc(w * 0.127, h * 0.52, h * 0.22, -Math.PI * 0.34, Math.PI * 0.4);
  ctx.stroke();

  // Subtle preopercle ridge
  ctx.strokeStyle = 'rgba(34, 62, 82, 0.34)';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.arc(w * 0.104, h * 0.51, h * 0.175, -Math.PI * 0.26, Math.PI * 0.34);
  ctx.stroke();
  ctx.restore();

  // Snout dorsal shading, nostril pit, sculpted maxilla & lower jaw line
  const snoutGrad = ctx.createLinearGradient(0, 0, w * 0.09, 0);
  snoutGrad.addColorStop(0, 'rgba(12, 32, 48, 0.62)');
  snoutGrad.addColorStop(1, 'rgba(12, 32, 48, 0)');
  ctx.fillStyle = snoutGrad;
  ctx.fillRect(0, 0, w * 0.09, h * 0.54);

  // Nostril pit
  ctx.fillStyle = 'rgba(14, 30, 44, 0.55)';
  ctx.beginPath();
  ctx.ellipse(ex - 42, ey - 10, 5.5, 3.0, -0.2, 0, Math.PI * 2);
  ctx.fill();

  // Mouth cleft & maxilla fold (slightly longer for sleek kamasu-leaning snout)
  ctx.strokeStyle = 'rgba(12, 26, 38, 0.8)';
  ctx.lineWidth = 3.8;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(w * 0.012, h * 0.555);
  ctx.quadraticCurveTo(w * 0.052, h * 0.578, w * 0.088, h * 0.602);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(218, 232, 238, 0.38)';
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(w * 0.016, h * 0.568);
  ctx.quadraticCurveTo(w * 0.052, h * 0.59, w * 0.084, h * 0.614);
  ctx.stroke();

  // Subtle biological lateral line
  ctx.strokeStyle = 'rgba(42, 74, 92, 0.24)';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(w * 0.19, h * 0.43);
  ctx.quadraticCurveTo(w * 0.5, h * 0.46, w * 0.82, h * 0.5);
  ctx.stroke();

  // Lifelike eye with radial silver-champagne iris (no fake painted highlight dot)
  drawRealisticEye(
    ctx,
    ex,
    ey,
    24,
    '#7c97a6',
    '#c8d8de',
    '#dae3e4',
    3091,
  );

  // Delicate translucent rayed tail fin region
  const tailGrad = ctx.createLinearGradient(w * 0.82, 0, w, 0);
  tailGrad.addColorStop(0.0, '#6a8e9f');
  tailGrad.addColorStop(0.45, '#4c6e81');
  tailGrad.addColorStop(1.0, '#2a4557');
  ctx.fillStyle = tailGrad;
  ctx.fillRect(w * 0.82, 0, w * 0.18, h);
  drawBranchingFinRays(ctx, w, h, 'rgba(220, 238, 246, 0.26)', 1.8, 24);
  drawBranchingFinRays(ctx, w, h, 'rgba(26, 48, 62, 0.28)', 0.9, 24);

  // 2. Calibrated Roughness map (material.roughness = 1.0 -> exact PBR values!)
  // Dorsal: ~0.44-0.54 (112-138), silver flank: ~0.28-0.38 (72-97), belly: ~0.36-0.44 (92-112), fins: ~0.66-0.78, eye: 0.08
  const { canvas: cRough, ctx: rCtx } = createCanvasPair(w, h);
  const rGrad = rCtx.createLinearGradient(0, 0, 0, h);
  rGrad.addColorStop(0.0, '#848484'); // 0.52 dorsal skin
  rGrad.addColorStop(0.24, '#6e6e6e'); // 0.43 upper shoulder
  rGrad.addColorStop(0.48, '#4e4e4e'); // 0.31 satin wet flank
  rGrad.addColorStop(0.68, '#545454'); // 0.33 mid-lower flank
  rGrad.addColorStop(0.88, '#686868'); // 0.41 belly
  rGrad.addColorStop(1.0, '#727272'); // 0.45 lower seam
  rCtx.fillStyle = rGrad;
  rCtx.fillRect(0, 0, w, h);
  drawBiologicalScales(rCtx, w, h, 15, 13, 'rough', 8821, 0.45, 0.16);
  // Translucent matte fins
  const finRough = rCtx.createLinearGradient(w * 0.82, 0, w, 0);
  finRough.addColorStop(0, '#9c9c9c');
  finRough.addColorStop(1, '#c6c6c6'); // 0.78
  rCtx.fillStyle = finRough;
  rCtx.fillRect(w * 0.82, 0, w * 0.18, h);
  // Glossy eye cornea
  rCtx.fillStyle = '#141414'; // 0.08
  rCtx.beginPath();
  rCtx.arc(ex, ey, 24, 0, Math.PI * 2);
  rCtx.fill();

  // 3. Calibrated Metalness map (material.metalness = 1.0 -> exact PBR values!)
  // Organic dorsal/head/fins: 0.06-0.12 (15-31), guanine silver mid-flank: 0.32-0.42 (82-107), belly: 0.22-0.28
  const { canvas: cMetal, ctx: mCtx } = createCanvasPair(w, h);
  const mGrad = mCtx.createLinearGradient(0, 0, 0, h);
  mGrad.addColorStop(0.0, '#141414'); // 0.08 organic dorsal
  mGrad.addColorStop(0.24, '#242424'); // 0.14
  mGrad.addColorStop(0.38, '#464646'); // 0.27 iridescent ramp
  mGrad.addColorStop(0.56, '#626262'); // 0.38 natural silver flank
  mGrad.addColorStop(0.76, '#505050'); // 0.31
  mGrad.addColorStop(0.92, '#3a3a3a'); // 0.23 belly
  mGrad.addColorStop(1.0, '#2c2c2c'); // 0.17
  mCtx.fillStyle = mGrad;
  mCtx.fillRect(0, 0, w, h);
  drawBiologicalScales(mCtx, w, h, 15, 13, 'metal', 8821, 0.38, 0.16);
  // Non-metallic head skin & fins
  mCtx.fillStyle = 'rgba(18, 18, 18, 0.52)';
  mCtx.fillRect(0, 0, w * 0.12, h * 0.5);
  mCtx.fillStyle = '#141414'; // 0.08 fins
  mCtx.fillRect(w * 0.82, 0, w * 0.18, h);
  // Dielectric glossy eye cornea
  mCtx.fillStyle = '#0a0a0a'; // 0.04
  mCtx.beginPath();
  mCtx.arc(ex, ey, 24, 0, Math.PI * 2);
  mCtx.fill();

  // 4. Refined Height canvas -> Sobel tangent-space Normal map
  const { canvas: cHeight, ctx: hCtx } = createCanvasPair(w, h);
  hCtx.fillStyle = '#808080';
  hCtx.fillRect(0, 0, w, h);
  drawBiologicalScales(hCtx, w, h, 15, 13, 'height', 8821, 0.58, 0.16);

  // Operculum groove, preopercle ridge, jaw seam & lateral line
  hCtx.strokeStyle = '#303030';
  hCtx.lineWidth = 5.5;
  hCtx.beginPath();
  hCtx.arc(w * 0.132, h * 0.52, h * 0.225, -Math.PI * 0.36, Math.PI * 0.42);
  hCtx.stroke();
  hCtx.strokeStyle = '#606060';
  hCtx.lineWidth = 2.6;
  hCtx.beginPath();
  hCtx.arc(w * 0.104, h * 0.51, h * 0.175, -Math.PI * 0.26, Math.PI * 0.34);
  hCtx.stroke();
  hCtx.strokeStyle = '#383838';
  hCtx.lineWidth = 3.2;
  hCtx.beginPath();
  hCtx.moveTo(w * 0.014, h * 0.555);
  hCtx.quadraticCurveTo(w * 0.044, h * 0.578, w * 0.074, h * 0.602);
  hCtx.stroke();
  drawBranchingFinRays(hCtx, w, h, 'rgba(205, 205, 205, 0.62)', 2.4, 24);

  return {
    map: configureTexture(cColor, true),
    roughnessMap: configureTexture(cRough, false),
    metalnessMap: configureTexture(cMetal, false),
    normalMap: buildNormalMapFromHeightCanvas(cHeight, 1.35),
  };
}

function createKampachiTextures(eyeU: number, eyeV: number): {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  metalnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} {
  const w = 1024;
  const h = 512;
  const ex = eyeU * w;
  const ey = (1 - eyeV) * h;

  // 1. Albedo color map — authentic greater amberjack (Seriola dumerili)
  const { canvas: cColor, ctx } = createCanvasPair(w, h);
  const bodyGrad = ctx.createLinearGradient(0, 0, 0, h);
  bodyGrad.addColorStop(0.0, '#182f40'); // Deep slate-blue/olive dorsal
  bodyGrad.addColorStop(0.2, '#335466'); // Steel-blue upper shoulder
  bodyGrad.addColorStop(0.38, '#7394a1'); // Satin cool upper flank
  bodyGrad.addColorStop(0.56, '#b8cad2'); // Organic pearly silver mid-body
  bodyGrad.addColorStop(0.82, '#dae4e8'); // Pale pearl belly
  bodyGrad.addColorStop(1.0, '#9cb2bc');
  ctx.fillStyle = bodyGrad;
  ctx.fillRect(0, 0, w, h);

  // Subtle organic pelagic dorsal mottling
  drawOrganicDorsalMottle(
    ctx,
    w,
    h,
    ['#102330', '#23404e', '#3a555e', '#1c3844'],
    0.34,
    5519,
    40,
  );

  // Ultra-fine amberjack micro-scales
  drawBiologicalScales(ctx, w, h, 11, 9.5, 'color', 3319, 0.56, 0.165);

  // Iconic pale golden-amber horizontal lateral band from gill cover to caudal peduncle
  const stripeGrad = ctx.createLinearGradient(0, h * 0.35, 0, h * 0.6);
  stripeGrad.addColorStop(0.0, 'rgba(192, 168, 92, 0.0)');
  stripeGrad.addColorStop(0.28, 'rgba(194, 170, 96, 0.58)');
  stripeGrad.addColorStop(0.5, 'rgba(216, 190, 110, 0.72)');
  stripeGrad.addColorStop(0.76, 'rgba(176, 154, 86, 0.38)');
  stripeGrad.addColorStop(1.0, 'rgba(176, 154, 86, 0.0)');
  ctx.fillStyle = stripeGrad;
  ctx.beginPath();
  ctx.moveTo(w * 0.04, h * 0.44);
  ctx.quadraticCurveTo(w * 0.35, h * 0.38, w * 0.84, h * 0.47);
  ctx.lineTo(w * 0.84, h * 0.57);
  ctx.quadraticCurveTo(w * 0.35, h * 0.54, w * 0.04, h * 0.52);
  ctx.closePath();
  ctx.fill();

  // Signature Kampachi diagonal bronze-amber eye chevron (hachimaki band)
  ctx.save();
  const barGrad = ctx.createLinearGradient(w * 0.03, h * 0.04, w * 0.14, h * 0.5);
  barGrad.addColorStop(0.0, 'rgba(64, 52, 24, 0.72)');
  barGrad.addColorStop(0.55, 'rgba(116, 94, 44, 0.56)');
  barGrad.addColorStop(1.0, 'rgba(116, 94, 44, 0)');
  ctx.strokeStyle = barGrad;
  ctx.lineWidth = 34;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(w * 0.142, h * 0.105);
  ctx.lineTo(ex - 16, ey + 15);
  ctx.stroke();
  ctx.restore();

  // Layered operculum & preopercle gill creases
  ctx.save();
  ctx.strokeStyle = 'rgba(14, 30, 42, 0.76)';
  ctx.lineWidth = 7.0;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(w * 0.158, h * 0.54, h * 0.245, -Math.PI * 0.42, Math.PI * 0.44);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(218, 232, 238, 0.54)';
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.arc(w * 0.153, h * 0.54, h * 0.24, -Math.PI * 0.4, Math.PI * 0.42);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(22, 44, 58, 0.48)';
  ctx.lineWidth = 3.8;
  ctx.beginPath();
  ctx.arc(w * 0.118, h * 0.52, h * 0.195, -Math.PI * 0.28, Math.PI * 0.34);
  ctx.stroke();
  ctx.restore();

  // Nostril pit & muscular mouth/jaw line
  ctx.fillStyle = 'rgba(14, 28, 38, 0.6)';
  ctx.beginPath();
  ctx.ellipse(ex - 42, ey - 10, 6.2, 3.2, -0.22, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(10, 20, 30, 0.85)';
  ctx.lineWidth = 5.4;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(w * 0.01, h * 0.59);
  ctx.quadraticCurveTo(w * 0.056, h * 0.615, w * 0.105, h * 0.64);
  ctx.stroke();

  // Lateral line curve & subtle caudal peduncle keel shading
  ctx.strokeStyle = 'rgba(32, 58, 74, 0.42)';
  ctx.lineWidth = 2.8;
  ctx.beginPath();
  ctx.moveTo(w * 0.21, h * 0.4);
  ctx.bezierCurveTo(w * 0.36, h * 0.34, w * 0.5, h * 0.49, w * 0.83, h * 0.5);
  ctx.stroke();

  const keelGrad = ctx.createLinearGradient(w * 0.72, 0, w * 0.83, 0);
  keelGrad.addColorStop(0.0, 'rgba(22, 42, 56, 0)');
  keelGrad.addColorStop(1.0, 'rgba(22, 42, 56, 0.34)');
  ctx.fillStyle = keelGrad;
  ctx.fillRect(w * 0.72, h * 0.45, w * 0.11, h * 0.1);

  // Realistic golden-iris amberjack eye
  drawRealisticEye(
    ctx,
    ex,
    ey,
    22,
    '#7d6f3d',
    '#c8b36b',
    '#dbd09a',
    7219,
  );

  // Dark slate-blue lunate tail fin region with branching rays
  const tailGrad = ctx.createLinearGradient(w * 0.82, 0, w, 0);
  tailGrad.addColorStop(0.0, '#446273');
  tailGrad.addColorStop(0.6, '#2a4252');
  tailGrad.addColorStop(1.0, '#162632');
  ctx.fillStyle = tailGrad;
  ctx.fillRect(w * 0.82, 0, w * 0.18, h);
  drawBranchingFinRays(ctx, w, h, 'rgba(210, 230, 240, 0.22)', 2.2, 28);
  drawBranchingFinRays(ctx, w, h, 'rgba(18, 34, 46, 0.32)', 1.0, 28);

  // 2. Calibrated Roughness map (material.roughness = 1.0)
  // Dorsal: 0.48-0.58 (122-148), flanks: 0.34-0.44 (87-112), fins: 0.68-0.80, eye: 0.08
  const { canvas: cRough, ctx: rCtx } = createCanvasPair(w, h);
  const rGrad = rCtx.createLinearGradient(0, 0, 0, h);
  rGrad.addColorStop(0.0, '#929292'); // 0.57 dorsal
  rGrad.addColorStop(0.28, '#7a7a7a'); // 0.48 upper shoulder
  rGrad.addColorStop(0.54, '#5e5e5e'); // 0.37 satin flank
  rGrad.addColorStop(0.82, '#6a6a6a'); // 0.42 lower flank
  rGrad.addColorStop(1.0, '#7c7c7c'); // 0.49
  rCtx.fillStyle = rGrad;
  rCtx.fillRect(0, 0, w, h);
  drawBiologicalScales(rCtx, w, h, 11, 9.5, 'rough', 3319, 0.38, 0.165);
  const finRough = rCtx.createLinearGradient(w * 0.82, 0, w, 0);
  finRough.addColorStop(0, '#a6a6a6');
  finRough.addColorStop(1, '#cccccc'); // 0.80
  rCtx.fillStyle = finRough;
  rCtx.fillRect(w * 0.82, 0, w * 0.18, h);
  rCtx.fillStyle = '#141414'; // 0.08 cornea
  rCtx.beginPath();
  rCtx.arc(ex, ey, 22, 0, Math.PI * 2);
  rCtx.fill();

  // 3. Calibrated Metalness map (material.metalness = 1.0)
  // Dorsal/head/fins: 0.04-0.10, satin silver-steel flank: 0.20-0.30, belly: 0.14-0.22
  const { canvas: cMetal, ctx: mCtx } = createCanvasPair(w, h);
  const mGrad = mCtx.createLinearGradient(0, 0, 0, h);
  mGrad.addColorStop(0.0, '#101010'); // 0.06 dorsal
  mGrad.addColorStop(0.26, '#1c1c1c'); // 0.11
  mGrad.addColorStop(0.42, '#343434'); // 0.20
  mGrad.addColorStop(0.6, '#484848'); // 0.28 satin flank
  mGrad.addColorStop(0.84, '#303030'); // 0.19 belly
  mGrad.addColorStop(1.0, '#222222'); // 0.13
  mCtx.fillStyle = mGrad;
  mCtx.fillRect(0, 0, w, h);
  drawBiologicalScales(mCtx, w, h, 11, 9.5, 'metal', 3319, 0.3, 0.165);
  mCtx.fillStyle = 'rgba(14, 14, 14, 0.52)';
  mCtx.fillRect(0, 0, w * 0.12, h * 0.52);
  mCtx.fillStyle = '#121212'; // 0.07 fins
  mCtx.fillRect(w * 0.82, 0, w * 0.18, h);
  mCtx.fillStyle = '#0a0a0a'; // 0.04 eye cornea
  mCtx.beginPath();
  mCtx.arc(ex, ey, 22, 0, Math.PI * 2);
  mCtx.fill();

  // 4. Refined Height canvas -> Sobel tangent-space Normal map
  const { canvas: cHeight, ctx: hCtx } = createCanvasPair(w, h);
  hCtx.fillStyle = '#808080';
  hCtx.fillRect(0, 0, w, h);
  drawBiologicalScales(hCtx, w, h, 11, 9.5, 'height', 3319, 0.42, 0.165);

  hCtx.strokeStyle = '#242424';
  hCtx.lineWidth = 7.5;
  hCtx.beginPath();
  hCtx.arc(w * 0.158, h * 0.54, h * 0.245, -Math.PI * 0.42, Math.PI * 0.44);
  hCtx.stroke();
  hCtx.strokeStyle = '#505050';
  hCtx.lineWidth = 4.2;
  hCtx.beginPath();
  hCtx.arc(w * 0.118, h * 0.52, h * 0.195, -Math.PI * 0.28, Math.PI * 0.34);
  hCtx.stroke();
  hCtx.strokeStyle = '#a8a8a8';
  hCtx.lineWidth = 3.2;
  hCtx.beginPath();
  hCtx.moveTo(w * 0.21, h * 0.4);
  hCtx.bezierCurveTo(w * 0.36, h * 0.34, w * 0.5, h * 0.49, w * 0.83, h * 0.5);
  hCtx.stroke();
  drawBranchingFinRays(hCtx, w, h, 'rgba(205, 205, 205, 0.65)', 2.6, 28);

  return {
    map: configureTexture(cColor, true),
    roughnessMap: configureTexture(cRough, false),
    metalnessMap: configureTexture(cMetal, false),
    normalMap: buildNormalMapFromHeightCanvas(cHeight, 1.45),
  };
}

function attachSwimShaderToMaterial(
  material: THREE.MeshStandardMaterial,
  uniforms: FishSwimUniforms,
  cacheKey: string,
): void {
  material.customProgramCacheKey = () => cacheKey;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = uniforms.uTime;
    shader.uniforms.uSwimAmp = uniforms.uSwimAmp;
    shader.uniforms.uTurnAmp = uniforms.uTurnAmp;
    shader.uniforms.uWaveNum = uniforms.uWaveNum;
    shader.uniforms.uHalfLen = uniforms.uHalfLen;
    shader.uniforms.uSunIntensity = uniforms.uSunIntensity;
    shader.uniforms.uClarity = uniforms.uClarity;
    shader.uniforms.uFogDensity = uniforms.uFogDensity;
    shader.uniforms.uBlueTint = uniforms.uBlueTint;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `#include <common>
        attribute float aPhase;
        attribute float aSwimAmp;
        attribute float aTurnBend;
        uniform float uSwimAmp;
        uniform float uTurnAmp;
        uniform float uWaveNum;
        uniform float uHalfLen;
        varying vec3 vWorldPosFish;
        varying vec3 vWorldNormFish;`,
      )
      .replace(
        '#include <beginnormal_vertex>',
        /* glsl */ `#include <beginnormal_vertex>
        float lenTotal = max(uHalfLen * 2.0, 0.001);
        float htN = clamp((uHalfLen - position.z) / lenTotal, 0.0, 1.0);
        float ampN = uSwimAmp * aSwimAmp;
        // Fast quadratic swim envelope replaces expensive pow(ht, 1.65) / pow(ht, 0.65)
        float bendEnvN = htN * htN;
        float dBendEnvDt = 2.0 * htN;
        float waveArgN = aPhase - htN * uWaveNum;

        // Exact trig identity replaces atan + cos + sin with a single inversesqrt
        float dWaveDt = ampN * (dBendEnvDt * sin(waveArgN) - bendEnvN * uWaveNum * cos(waveArgN));
        float dTurnDt = aTurnBend * uTurnAmp * 2.0 * htN;
        float dxdz = -(dWaveDt + dTurnDt) / lenTotal;
        float invHyp = inversesqrt(1.0 + dxdz * dxdz);
        float cYaw = invHyp;
        float sYaw = dxdz * invHyp;
        objectNormal = normalize(vec3(
          objectNormal.x * cYaw - objectNormal.z * sYaw,
          objectNormal.y,
          objectNormal.x * sYaw + objectNormal.z * cYaw
        ));`,
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `#include <begin_vertex>
        float htV = clamp((uHalfLen - transformed.z) / max(uHalfLen * 2.0, 0.001), 0.0, 1.0);
        float ampV = uSwimAmp * aSwimAmp;
        float bendEnvV = htV * htV;
        float waveArgV = aPhase - htV * uWaveNum;

        float swimOffset = sin(waveArgV) * ampV * bendEnvV;
        float headCounter = -sin(aPhase) * ampV * 0.075 * (1.0 - htV);
        float turnOffset = aTurnBend * uTurnAmp * htV * htV;
        transformed.x += swimOffset + headCounter + turnOffset;`,
      )
      .replace(
        '#include <worldpos_vertex>',
        /* glsl */ `#include <worldpos_vertex>
        vec4 wpFish = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          wpFish = instanceMatrix * wpFish;
        #endif
        wpFish = modelMatrix * wpFish;
        vWorldPosFish = wpFish.xyz;
        vec3 wnFish = objectNormal;
        #ifdef USE_INSTANCING
          wnFish = mat3(instanceMatrix) * wnFish;
        #endif
        vWorldNormFish = normalize(mat3(modelMatrix) * wnFish);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `#include <common>
        ${UNDERWATER_OPTICS_GLSL}
        uniform float uTime;
        uniform float uSunIntensity;
        uniform float uClarity;
        uniform float uFogDensity;
        uniform float uBlueTint;
        varying vec3 vWorldPosFish;
        varying vec3 vWorldNormFish;`,
      )
      .replace(
        '#include <fog_fragment>',
        /* glsl */ `// Underwater caustics + iridescent Fresnel rim sheen applied BEFORE scattering
        float tintAmt = clamp(uBlueTint, 0.0, 1.0);
        vec3 fishN = normalize(vWorldNormFish);
        vec3 fishV = normalize(cameraPosition - vWorldPosFish);
        float upFacing = clamp(fishN.y * 0.58 + 0.42, 0.0, 1.0);
        float surfaceProx = smoothstep(-28.0, 26.0, vWorldPosFish.y);

        vec2 cUv = vWorldPosFish.xz * 0.22 + vWorldPosFish.y * 0.04;
        float ca = sin(cUv.x * 1.7 + cUv.y * 0.9 + uTime * 1.15);
        float cb = cos(cUv.y * 1.9 - cUv.x * 0.8 - uTime * 0.92);
        float cc = sin((cUv.x * 0.95 - cUv.y * 1.45) + uTime * 1.38);
        float caustic = pow(clamp((ca * cb + cc * 0.6) * 0.5 + 0.35, 0.0, 1.0), 3.4);
        vec3 causticTint = mix(vec3(0.95, 0.98, 1.0), vec3(0.46, 0.86, 0.98), tintAmt);
        gl_FragColor.rgb += causticTint * caustic * upFacing * surfaceProx * 0.22 * uSunIntensity;

        // Subtle natural underwater grazing edge sheen (preserves organic skin tone)
        float rim = pow(1.0 - max(dot(fishN, fishV), 0.0), 3.4);
        vec3 rimTint = mix(vec3(0.84, 0.90, 0.94), vec3(0.32, 0.76, 0.90), tintAmt);
        gl_FragColor.rgb += rimTint * rim * (0.11 + 0.09 * upFacing) * uSunIntensity;

        // White-balance recovery lets natural silver & amber colors emerge when blueTint approaches 0
        vec3 whiteBalance = mix(vec3(1.26, 1.06, 0.82), vec3(1.0, 1.0, 1.0), tintAmt);
        gl_FragColor.rgb *= whiteBalance;

        // Seamless optical underwater absorption & backdrop scattering (zero floating silhouettes!)
        gl_FragColor.rgb = applyUnderwaterScattering(
          gl_FragColor.rgb,
          vWorldPosFish,
          cameraPosition,
          uFogDensity,
          uSunIntensity,
          uClarity,
          tintAmt
        );`,
      );
  };
}

function createFishDepthMaterial(
  uniforms: FishSwimUniforms,
  cacheKey: string,
): THREE.MeshDepthMaterial {
  const depthMat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
  });
  depthMat.customProgramCacheKey = () => cacheKey;
  depthMat.onBeforeCompile = (shader) => {
    shader.uniforms.uSwimAmp = uniforms.uSwimAmp;
    shader.uniforms.uTurnAmp = uniforms.uTurnAmp;
    shader.uniforms.uWaveNum = uniforms.uWaveNum;
    shader.uniforms.uHalfLen = uniforms.uHalfLen;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `#include <common>
        attribute float aPhase;
        attribute float aSwimAmp;
        attribute float aTurnBend;
        uniform float uSwimAmp;
        uniform float uTurnAmp;
        uniform float uWaveNum;
        uniform float uHalfLen;`,
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `#include <begin_vertex>
        float htV = clamp((uHalfLen - transformed.z) / max(uHalfLen * 2.0, 0.001), 0.0, 1.0);
        float ampV = uSwimAmp * aSwimAmp;
        float bendEnvV = htV * htV;
        float waveArgV = aPhase - htV * uWaveNum;
        transformed.x += sin(waveArgV) * ampV * bendEnvV - sin(aPhase) * ampV * 0.075 * (1.0 - htV) + aTurnBend * uTurnAmp * htV * htV;`,
      );
  };
  return depthMat;
}

export interface FishTextureSet {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  metalnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
}

export interface FishGeometryAndTextures {
  geometry: THREE.BufferGeometry;
  halfLen: number;
  textures: FishTextureSet;
  disposeTextures: () => void;
}

export interface SardineGeometriesAndTextures {
  swarmGeometry: THREE.BufferGeometry;
  lowGeometry: THREE.BufferGeometry;
  highGeometry: THREE.BufferGeometry;
  halfLen: number;
  textures: FishTextureSet;
  disposeTextures: () => void;
}

function buildSardineMesh(detail: FishDetail): {
  geometry: THREE.BufferGeometry;
  halfLen: number;
} {
  const eyeT = 0.088;
  const eyeYOffsetFrac = 0.14;
  const isSwarm = detail === 'swarm';
  const isLow = detail === 'low';

  return buildFishGeometry({
    // Sleeker kamasu-leaning pelagic silhouette — High (~380t), Low (~148t), Swarm (~52t)
    length: 3.45,
    lengthSegs: isSwarm ? 5 : isLow ? 9 : 14,
    radialSegs: isSwarm ? 4 : isLow ? 6 : 10,
    heightAt: (t) => smoothProfile(t, 0.012, 0.34, 0.195, 0.036, 0.74, 1.52),
    widthAt: (t) => smoothProfile(t, 0.01, 0.31, 0.088, 0.018, 0.76, 1.44),
    spineYAt: (t) => Math.sin(t * Math.PI) * 0.012 - t * 0.005,
    tailLength: 0.74,
    tailHalfSpan: 0.32,
    tailForkDepth: 0.68,
    dorsalStart: 0.42,
    dorsalEnd: 0.56,
    dorsalHeight: 0.165,
    analStart: 0.7,
    analEnd: 0.83,
    analHeight: 0.09,
    pectoralPos: 0.22,
    pectoralLength: 0.44,
    pectoralSpan: 0.2,
    pelvicPos: 0.46,
    pelvicLength: 0.18,
    pelvicHeight: 0.085,
    eyeT,
    eyeYOffsetFrac,
    eyeRadius: 0.048,
    includeEyeDomes: false,
    thinFins: true,
    finSegScale: isSwarm ? 0.25 : isLow ? 0.3 : 0.45,
    skipMinorFins: isSwarm,
  });
}

export function createSardineGeometriesAndTextures(): SardineGeometriesAndTextures {
  const eyeT = 0.088;
  const eyeYOffsetFrac = 0.14;

  const high = buildSardineMesh('high');
  const low = buildSardineMesh('low');
  const swarm = buildSardineMesh('swarm');

  const eyeU = 0.02 + eyeT * 0.8;
  const eyeV = 0.5 + eyeYOffsetFrac * 0.48;
  const textures = createSardineTextures(eyeU, eyeV);

  return {
    swarmGeometry: swarm.geometry,
    lowGeometry: low.geometry,
    highGeometry: high.geometry,
    halfLen: high.halfLen,
    textures,
    disposeTextures: () => {
      textures.map.dispose();
      textures.roughnessMap.dispose();
      textures.metalnessMap.dispose();
      textures.normalMap.dispose();
    },
  };
}

export function createSardineGeometryAndTextures(
  ultraLight = false,
): FishGeometryAndTextures {
  const eyeT = 0.088;
  const eyeYOffsetFrac = 0.14;

  const { geometry, halfLen } = buildSardineMesh(ultraLight ? 'low' : 'high');

  const eyeU = 0.02 + eyeT * 0.8;
  const eyeV = 0.5 + eyeYOffsetFrac * 0.48;
  const textures = createSardineTextures(eyeU, eyeV);

  return {
    geometry,
    halfLen,
    textures,
    disposeTextures: () => {
      textures.map.dispose();
      textures.roughnessMap.dispose();
      textures.metalnessMap.dispose();
      textures.normalMap.dispose();
    },
  };
}

export function createKampachiGeometryAndTextures(): FishGeometryAndTextures {
  const eyeT = 0.092;
  const eyeYOffsetFrac = 0.14;

  const { geometry, halfLen } = buildFishGeometry({
    // Muscular greater amberjack (Seriola dumerili) scaled to realistic half-size proportion
    length: 4.6,
    lengthSegs: 40,
    radialSegs: 28,
    heightAt: (t) => smoothProfile(t, 0.07, 0.36, 0.78, 0.12, 0.88, 1.4),
    widthAt: (t) => smoothProfile(t, 0.045, 0.32, 0.4, 0.07, 0.88, 1.34),
    spineYAt: (t) => Math.sin(t * Math.PI) * 0.07 - t * 0.025,
    tailLength: 1.275,
    tailHalfSpan: 1.09,
    tailForkDepth: 0.68,
    dorsalStart: 0.28,
    dorsalEnd: 0.44,
    dorsalHeight: 0.43,
    secondDorsal: { start: 0.46, end: 0.84, height: 0.36 },
    analStart: 0.57,
    analEnd: 0.84,
    analHeight: 0.31,
    pectoralPos: 0.23,
    pectoralLength: 1.025,
    pectoralSpan: 0.64,
    pelvicPos: 0.32,
    pelvicLength: 0.51,
    pelvicHeight: 0.33,
    eyeT,
    eyeYOffsetFrac,
    eyeRadius: 0.105,
  });

  const eyeU = 0.02 + eyeT * 0.8;
  const eyeV = 0.5 + eyeYOffsetFrac * 0.48;
  const textures = createKampachiTextures(eyeU, eyeV);

  return {
    geometry,
    halfLen,
    textures,
    disposeTextures: () => {
      textures.map.dispose();
      textures.roughnessMap.dispose();
      textures.metalnessMap.dispose();
      textures.normalMap.dispose();
    },
  };
}

function createFastSardineMaterial(
  map: THREE.CanvasTexture,
  uniforms: FishSwimUniforms,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMap: { value: map },
      uTime: uniforms.uTime,
      uSwimAmp: uniforms.uSwimAmp,
      uTurnAmp: uniforms.uTurnAmp,
      uWaveNum: uniforms.uWaveNum,
      uHalfLen: uniforms.uHalfLen,
      uSunIntensity: uniforms.uSunIntensity,
      uClarity: uniforms.uClarity,
      uFogDensity: uniforms.uFogDensity,
      uBlueTint: uniforms.uBlueTint,
    },
    vertexShader: /* glsl */ `
      attribute float aPhase;
      attribute float aSwimAmp;
      attribute float aTurnBend;
      uniform float uSwimAmp;
      uniform float uTurnAmp;
      uniform float uWaveNum;
      uniform float uHalfLen;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNorm;

      void main() {
        vUv = uv;
        float lenTotal = max(uHalfLen * 2.0, 0.001);
        float ht = clamp((uHalfLen - position.z) / lenTotal, 0.0, 1.0);
        float amp = uSwimAmp * aSwimAmp;
        float bendEnv = ht * ht;
        float dBendDt = 2.0 * ht;
        float waveArg = aPhase - ht * uWaveNum;

        float dWaveDt = amp * (dBendDt * sin(waveArg) - bendEnv * uWaveNum * cos(waveArg));
        float dTurnDt = aTurnBend * uTurnAmp * 2.0 * ht;
        float dxdz = -(dWaveDt + dTurnDt) / lenTotal;
        float invHyp = inversesqrt(1.0 + dxdz * dxdz);
        float cYaw = invHyp;
        float sYaw = dxdz * invHyp;
        vec3 n = vec3(
          normal.x * cYaw - normal.z * sYaw,
          normal.y,
          normal.x * sYaw + normal.z * cYaw
        );

        vec3 p = position;
        p.x += sin(waveArg) * amp * bendEnv - sin(aPhase) * amp * 0.075 * (1.0 - ht) + aTurnBend * uTurnAmp * ht * ht;

        vec4 wp = vec4(p, 1.0);
        #ifdef USE_INSTANCING
          wp = instanceMatrix * wp;
          n = mat3(instanceMatrix) * n;
        #endif
        wp = modelMatrix * wp;
        vWorldPos = wp.xyz;
        vWorldNorm = normalize(mat3(modelMatrix) * n);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      ${UNDERWATER_OPTICS_GLSL}
      uniform sampler2D uMap;
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uFogDensity;
      uniform float uBlueTint;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNorm;

      void main() {
        float tintAmt = clamp(uBlueTint, 0.0, 1.0);
        vec3 albedo = texture2D(uMap, vUv).rgb;
        vec3 N = normalize(vWorldNorm);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 sunDir = normalize(vec3(0.22, 0.92, 0.30));

        // Analytical hemisphere + sun diffuse + Blinn-Phong silver flank glints (1 texture fetch!)
        float ndl = max(dot(N, sunDir), 0.0);
        vec3 H = normalize(sunDir + V);
        float spec = pow(max(dot(N, H), 0.0), 22.0);
        float hemiMix = N.y * 0.5 + 0.5;
        vec3 hemi = mix(
          mix(vec3(0.10, 0.14, 0.18), vec3(0.03, 0.13, 0.22), tintAmt),
          mix(vec3(0.76, 0.80, 0.84), vec3(0.46, 0.78, 0.90), tintAmt),
          hemiMix
        );
        vec3 sunCol = mix(vec3(1.0, 0.98, 0.95), vec3(0.82, 0.96, 1.0), tintAmt);
        vec3 col = albedo * (hemi * (0.48 + 0.22 * uSunIntensity) + sunCol * ndl * 0.72 * uSunIntensity);
        col += mix(vec3(0.95, 0.98, 1.0), vec3(0.72, 0.94, 1.0), tintAmt) * spec * 0.72 * uSunIntensity;

        // Grazing Fresnel rim glint for crisp pelagic silhouettes
        float ndv = max(dot(N, V), 0.0);
        float rim = (1.0 - ndv);
        rim = rim * rim * rim;
        vec3 rimTint = mix(vec3(0.84, 0.90, 0.94), vec3(0.32, 0.76, 0.90), tintAmt);
        col += rimTint * rim * (0.12 + 0.08 * hemiMix) * uSunIntensity;

        vec3 whiteBalance = mix(vec3(1.26, 1.06, 0.82), vec3(1.0, 1.0, 1.0), tintAmt);
        col *= whiteBalance;

        col = applyUnderwaterScattering(
          col,
          vWorldPos,
          cameraPosition,
          uFogDensity,
          uSunIntensity,
          uClarity,
          tintAmt
        );
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

export function createSardineAsset(): SardineAssetBundle {
  const {
    swarmGeometry,
    lowGeometry,
    highGeometry,
    halfLen,
    textures,
    disposeTextures,
  } = createSardineGeometriesAndTextures();

  const uniforms: FishSwimUniforms = {
    uTime: { value: 0 },
    uSwimAmp: { value: 0.34 },
    uTurnAmp: { value: 0.54 },
    uWaveNum: { value: 5.0 },
    uHalfLen: { value: halfLen },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uFogDensity: { value: 0.0135 },
    uBlueTint: { value: 0.75 },
  };

  // Lv.1: MeshStandardMaterial skips expensive clearcoat/iridescence BRDF passes for high FPS
  const material = new THREE.MeshStandardMaterial({
    map: textures.map,
    roughnessMap: textures.roughnessMap,
    metalnessMap: textures.metalnessMap,
    normalMap: textures.normalMap,
    normalScale: new THREE.Vector2(0.28, 0.28),
    metalness: 1.0,
    roughness: 1.0,
    envMapIntensity: 1.12,
  });
  attachSwimShaderToMaterial(material, uniforms, 'sardine-std-v6');
  const fastMaterial = createFastSardineMaterial(textures.map, uniforms);
  const depthMaterial = createFishDepthMaterial(uniforms, 'sardine-depth-v5');

  return {
    geometry: highGeometry,
    swarmGeometry,
    lowGeometry,
    highGeometry,
    material,
    fastMaterial,
    depthMaterial,
    uniforms,
    dispose: () => {
      swarmGeometry.dispose();
      lowGeometry.dispose();
      highGeometry.dispose();
      material.dispose();
      fastMaterial.dispose();
      depthMaterial.dispose();
      disposeTextures();
    },
  };
}

export function createKampachiAsset(): FishAssetBundle {
  const { geometry, halfLen, textures, disposeTextures } =
    createKampachiGeometryAndTextures();

  const uniforms: FishSwimUniforms = {
    uTime: { value: 0 },
    uSwimAmp: { value: 0.48 },
    uTurnAmp: { value: 0.725 },
    uWaveNum: { value: 4.1 },
    uHalfLen: { value: halfLen },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uFogDensity: { value: 0.0135 },
    uBlueTint: { value: 0.75 },
  };

  // roughness=1.0 & metalness=1.0 so roughnessMap / metalnessMap carry exact calibrated PBR values
  const material = new THREE.MeshPhysicalMaterial({
    map: textures.map,
    roughnessMap: textures.roughnessMap,
    metalnessMap: textures.metalnessMap,
    normalMap: textures.normalMap,
    normalScale: new THREE.Vector2(0.34, 0.34),
    metalness: 1.0,
    roughness: 1.0,
    clearcoat: 0.28,
    clearcoatRoughness: 0.26,
    iridescence: 0.22,
    iridescenceIOR: 1.36,
    iridescenceThicknessRange: [200, 380],
    envMapIntensity: 0.98,
  });
  attachSwimShaderToMaterial(material, uniforms, 'kampachi-phys-v4');
  const depthMaterial = createFishDepthMaterial(uniforms, 'kampachi-depth-v4');

  return {
    geometry,
    material,
    depthMaterial,
    uniforms,
    dispose: () => {
      geometry.dispose();
      material.dispose();
      depthMaterial.dispose();
      disposeTextures();
    },
  };
}
