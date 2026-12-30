import * as THREE from 'three';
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
}

export interface FishAssetBundle {
  geometry: THREE.BufferGeometry;
  material: THREE.MeshPhysicalMaterial;
  depthMaterial: THREE.MeshDepthMaterial;
  uniforms: FishSwimUniforms;
  dispose: () => void;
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

  // 3D Sculpted Eyeballs embedded flush on both sides of the head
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

  // Sculpted 3D forked lunate caudal (tail) fin
  const tailBaseZ = bodyZ(0.95);
  const tailBaseY = spineYAt(0.95);
  const tailBaseH = heightAt(0.95) * 0.88;
  const forkZ = tailBaseZ - profile.tailLength * (1 - profile.tailForkDepth);
  const tipZ = tailBaseZ - profile.tailLength;
  const tailThick = widthAt(0.96) * 0.34;

  for (const side of [1, -1]) {
    builder.addSculptedFinStrip(
      9,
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

  // Sculpted dorsal fin(s)
  const buildDorsal = (startT: number, endT: number, peakH: number, segs: number) => {
    const finThick = widthAt((startT + endT) * 0.5) * 0.07;
    builder.addSculptedFinStrip(
      segs,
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

  // Anal fin
  {
    const finThick = widthAt(0.7) * 0.06;
    builder.addSculptedFinStrip(
      5,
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
      builder.addSculptedFinStrip(
        6,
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
      builder.addSculptedFinStrip(
        4,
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

function drawOverlappingScales(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  scaleW: number,
  scaleH: number,
  fillMode: 'height' | 'color',
  alpha: number,
): void {
  ctx.save();
  ctx.globalAlpha = alpha;
  const startX = Math.floor(w * 0.17);
  const endX = Math.floor(w * 0.84);

  for (let row = -1; row < h / scaleH + 2; row++) {
    const y = row * scaleH;
    const offset = row % 2 === 0 ? 0 : scaleW * 0.5;
    for (let x = startX; x < endX; x += scaleW) {
      const cx = x + offset;
      if (fillMode === 'height') {
        const g = ctx.createRadialGradient(
          cx - scaleW * 0.18,
          y,
          1,
          cx,
          y,
          scaleH * 0.72,
        );
        g.addColorStop(0.0, 'rgba(220,220,220,0.85)');
        g.addColorStop(0.7, 'rgba(145,145,145,0.5)');
        g.addColorStop(1.0, 'rgba(65,65,65,0.85)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(cx, y, scaleH * 0.65, -Math.PI * 0.5, Math.PI * 0.5);
        ctx.fill();
      } else {
        ctx.strokeStyle = 'rgba(28, 56, 78, 0.55)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(cx, y, scaleH * 0.64, -Math.PI * 0.48, Math.PI * 0.48);
        ctx.stroke();

        ctx.strokeStyle = 'rgba(235, 250, 255, 0.48)';
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.arc(cx - 1.5, y, scaleH * 0.6, -Math.PI * 0.44, Math.PI * 0.44);
        ctx.stroke();
      }
    }
  }
  ctx.restore();
}

function drawFinRays(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  strokeStyle: string,
  lineWidth: number,
  rayCount: number,
): void {
  ctx.save();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  for (let i = 0; i < rayCount; i++) {
    const frac = i / (rayCount - 1);
    const fy = frac * h;
    ctx.beginPath();
    ctx.moveTo(w * 0.82, h * 0.5 + (fy - h * 0.5) * 0.24);
    ctx.quadraticCurveTo(w * 0.91, h * 0.5 + (fy - h * 0.5) * 0.68, w, fy);
    ctx.stroke();
  }
  ctx.restore();
}

function createSardineTextures(eyeU: number, eyeV: number): {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} {
  const w = 1024;
  const h = 512;
  const ex = eyeU * w;
  const ey = (1 - eyeV) * h;

  // 1. Albedo color map
  const { canvas: cColor, ctx } = createCanvasPair(w, h);
  const bodyGrad = ctx.createLinearGradient(0, 0, 0, h);
  bodyGrad.addColorStop(0.0, '#0d2e4a');
  bodyGrad.addColorStop(0.2, '#1f5e84');
  bodyGrad.addColorStop(0.36, '#6caac6');
  bodyGrad.addColorStop(0.48, '#d4e8f2');
  bodyGrad.addColorStop(0.68, '#ebf4f8');
  bodyGrad.addColorStop(0.88, '#dcebf2');
  bodyGrad.addColorStop(1.0, '#b9d4e2');
  ctx.fillStyle = bodyGrad;
  ctx.fillRect(0, 0, w, h);

  // Subtle iridescent cyan-blue stripe along upper shoulder
  const iridGrad = ctx.createLinearGradient(0, h * 0.24, 0, h * 0.48);
  iridGrad.addColorStop(0.0, 'rgba(32, 138, 178, 0.42)');
  iridGrad.addColorStop(0.55, 'rgba(135, 212, 236, 0.28)');
  iridGrad.addColorStop(1.0, 'rgba(200, 236, 248, 0)');
  ctx.fillStyle = iridGrad;
  ctx.fillRect(0, h * 0.24, w, h * 0.24);

  drawOverlappingScales(ctx, w, h, 18, 15, 'color', 0.34);

  // Subtle characteristic sardine spots along upper flank
  ctx.fillStyle = 'rgba(18, 44, 68, 0.56)';
  for (let i = 0; i < 9; i++) {
    const sx = w * (0.26 + i * 0.056);
    const sy = h * (0.315 + Math.sin(i * 0.65) * 0.01);
    ctx.beginPath();
    ctx.ellipse(sx, sy, 8.5, 5.2, 0.08, 0, Math.PI * 2);
    ctx.fill();
  }

  // Sculpted operculum (gill cover) & preopercle creases
  ctx.save();
  ctx.strokeStyle = 'rgba(18, 42, 62, 0.72)';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.arc(w * 0.145, h * 0.52, h * 0.24, -Math.PI * 0.38, Math.PI * 0.44);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(236, 250, 255, 0.78)';
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.arc(w * 0.141, h * 0.52, h * 0.236, -Math.PI * 0.36, Math.PI * 0.42);
  ctx.stroke();
  ctx.restore();

  // Snout shading & dark mouth line
  const snoutGrad = ctx.createLinearGradient(0, 0, w * 0.1, 0);
  snoutGrad.addColorStop(0, 'rgba(12, 34, 56, 0.68)');
  snoutGrad.addColorStop(1, 'rgba(12, 34, 56, 0)');
  ctx.fillStyle = snoutGrad;
  ctx.fillRect(0, 0, w * 0.1, h);

  ctx.strokeStyle = 'rgba(10, 24, 38, 0.85)';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(w * 0.012, h * 0.56);
  ctx.quadraticCurveTo(w * 0.048, h * 0.58, w * 0.082, h * 0.6);
  ctx.stroke();

  // Glossy eye matching 3D eyeball dome position
  ctx.fillStyle = '#0e2436';
  ctx.beginPath();
  ctx.arc(ex, ey, 30, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#dceef6';
  ctx.beginPath();
  ctx.arc(ex, ey, 26, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#060f18';
  ctx.beginPath();
  ctx.arc(ex, ey, 17, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = 'rgba(230, 248, 255, 0.92)';
  ctx.beginPath();
  ctx.arc(ex - 6, ey - 6, 5.2, 0, Math.PI * 2);
  ctx.fill();

  // Translucent blue-slate tail fin region with crisp rays
  const tailGrad = ctx.createLinearGradient(w * 0.82, 0, w, 0);
  tailGrad.addColorStop(0, '#5a88a4');
  tailGrad.addColorStop(0.55, '#3b627b');
  tailGrad.addColorStop(1, '#203c52');
  ctx.fillStyle = tailGrad;
  ctx.fillRect(w * 0.82, 0, w * 0.18, h);
  drawFinRays(ctx, w, h, 'rgba(220, 244, 255, 0.28)', 2.0, 26);

  // 2. Roughness map (mirror-bright silver flanks, matte fins, glossy eye)
  const { canvas: cRough, ctx: rCtx } = createCanvasPair(w, h);
  const rGrad = rCtx.createLinearGradient(0, 0, 0, h);
  rGrad.addColorStop(0.0, '#626262');
  rGrad.addColorStop(0.28, '#383838');
  rGrad.addColorStop(0.56, '#242424');
  rGrad.addColorStop(0.84, '#2c2c2c');
  rGrad.addColorStop(1.0, '#444444');
  rCtx.fillStyle = rGrad;
  rCtx.fillRect(0, 0, w, h);
  rCtx.fillStyle = '#9a9a9a';
  rCtx.fillRect(w * 0.82, 0, w * 0.18, h);
  rCtx.fillStyle = '#141414';
  rCtx.beginPath();
  rCtx.arc(ex, ey, 26, 0, Math.PI * 2);
  rCtx.fill();

  // 3. Height canvas -> Sobel tangent-space Normal map
  const { canvas: cHeight, ctx: hCtx } = createCanvasPair(w, h);
  hCtx.fillStyle = '#808080';
  hCtx.fillRect(0, 0, w, h);
  drawOverlappingScales(hCtx, w, h, 18, 15, 'height', 0.65);

  // Gill plate groove in heightmap
  hCtx.strokeStyle = '#202020';
  hCtx.lineWidth = 7;
  hCtx.beginPath();
  hCtx.arc(w * 0.145, h * 0.52, h * 0.24, -Math.PI * 0.38, Math.PI * 0.44);
  hCtx.stroke();
  drawFinRays(hCtx, w, h, 'rgba(225, 225, 225, 0.72)', 3.0, 26);

  return {
    map: configureTexture(cColor, true),
    roughnessMap: configureTexture(cRough, false),
    normalMap: buildNormalMapFromHeightCanvas(cHeight, 2.2),
  };
}

function createKampachiTextures(eyeU: number, eyeV: number): {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
} {
  const w = 1024;
  const h = 512;
  const ex = eyeU * w;
  const ey = (1 - eyeV) * h;

  // 1. Albedo color map
  const { canvas: cColor, ctx } = createCanvasPair(w, h);
  const bodyGrad = ctx.createLinearGradient(0, 0, 0, h);
  bodyGrad.addColorStop(0.0, '#162f42'); // Deep steel-slate dorsal
  bodyGrad.addColorStop(0.2, '#2f556c'); // Blue-grey upper shoulder
  bodyGrad.addColorStop(0.38, '#739aa8'); // Cool metallic upper flank
  bodyGrad.addColorStop(0.55, '#bdd0d8'); // Satin silver mid-body
  bodyGrad.addColorStop(0.82, '#dfe9ee'); // Pearlescent white belly
  bodyGrad.addColorStop(1.0, '#9fb6c2');
  ctx.fillStyle = bodyGrad;
  ctx.fillRect(0, 0, w, h);

  drawOverlappingScales(ctx, w, h, 14, 12, 'color', 0.2);

  // Iconic pale golden-amber horizontal lateral band from snout/eye to tail base
  const stripeGrad = ctx.createLinearGradient(0, h * 0.35, 0, h * 0.59);
  stripeGrad.addColorStop(0.0, 'rgba(196, 174, 98, 0.0)');
  stripeGrad.addColorStop(0.28, 'rgba(198, 176, 102, 0.64)');
  stripeGrad.addColorStop(0.5, 'rgba(222, 198, 118, 0.78)');
  stripeGrad.addColorStop(0.76, 'rgba(182, 160, 92, 0.45)');
  stripeGrad.addColorStop(1.0, 'rgba(182, 160, 92, 0.0)');
  ctx.fillStyle = stripeGrad;
  ctx.beginPath();
  ctx.moveTo(w * 0.04, h * 0.44);
  ctx.quadraticCurveTo(w * 0.35, h * 0.38, w * 0.84, h * 0.47);
  ctx.lineTo(w * 0.84, h * 0.57);
  ctx.quadraticCurveTo(w * 0.35, h * 0.54, w * 0.04, h * 0.52);
  ctx.closePath();
  ctx.fill();

  // Signature Kampachi dark amber diagonal eye-bar
  ctx.save();
  const barGrad = ctx.createLinearGradient(w * 0.03, h * 0.04, w * 0.14, h * 0.5);
  barGrad.addColorStop(0.0, 'rgba(66, 56, 28, 0.75)');
  barGrad.addColorStop(0.55, 'rgba(116, 98, 48, 0.58)');
  barGrad.addColorStop(1.0, 'rgba(116, 98, 48, 0)');
  ctx.strokeStyle = barGrad;
  ctx.lineWidth = 34;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(w * 0.14, h * 0.11);
  ctx.lineTo(ex - 16, ey + 14);
  ctx.stroke();
  ctx.restore();

  // Sculpted operculum & preopercle gill creases
  ctx.save();
  ctx.strokeStyle = 'rgba(14, 30, 42, 0.82)';
  ctx.lineWidth = 7.5;
  ctx.beginPath();
  ctx.arc(w * 0.16, h * 0.54, h * 0.25, -Math.PI * 0.42, Math.PI * 0.44);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(220, 236, 244, 0.65)';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.arc(w * 0.155, h * 0.54, h * 0.246, -Math.PI * 0.4, Math.PI * 0.42);
  ctx.stroke();
  // Preopercle curve
  ctx.strokeStyle = 'rgba(24, 48, 62, 0.55)';
  ctx.lineWidth = 4.2;
  ctx.beginPath();
  ctx.arc(w * 0.12, h * 0.52, h * 0.2, -Math.PI * 0.28, Math.PI * 0.34);
  ctx.stroke();
  ctx.restore();

  // Muscular mouth/jaw contour
  ctx.strokeStyle = 'rgba(10, 20, 30, 0.88)';
  ctx.lineWidth = 6.0;
  ctx.beginPath();
  ctx.moveTo(w * 0.01, h * 0.59);
  ctx.quadraticCurveTo(w * 0.056, h * 0.615, w * 0.105, h * 0.64);
  ctx.stroke();

  // Crisp lateral line curve
  ctx.strokeStyle = 'rgba(32, 62, 78, 0.48)';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.moveTo(w * 0.21, h * 0.4);
  ctx.bezierCurveTo(w * 0.36, h * 0.34, w * 0.5, h * 0.49, w * 0.83, h * 0.5);
  ctx.stroke();

  // Crisp golden-rimmed glossy eye aligned to 3D eyeball dome
  ctx.fillStyle = '#152530';
  ctx.beginPath();
  ctx.arc(ex, ey, 26, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#d8c57e';
  ctx.beginPath();
  ctx.arc(ex, ey, 22, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#081118';
  ctx.beginPath();
  ctx.arc(ex, ey, 14, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = 'rgba(235, 248, 255, 0.9)';
  ctx.beginPath();
  ctx.arc(ex - 4.5, ey - 4.5, 4.4, 0, Math.PI * 2);
  ctx.fill();

  // Dark slate-edged lunate tail fin region
  const tailGrad = ctx.createLinearGradient(w * 0.82, 0, w, 0);
  tailGrad.addColorStop(0.0, '#446273');
  tailGrad.addColorStop(0.6, '#2a4252');
  tailGrad.addColorStop(1.0, '#162632');
  ctx.fillStyle = tailGrad;
  ctx.fillRect(w * 0.82, 0, w * 0.18, h);
  drawFinRays(ctx, w, h, 'rgba(210, 232, 242, 0.24)', 2.4, 30);

  // 2. Roughness map
  const { canvas: cRough, ctx: rCtx } = createCanvasPair(w, h);
  const rGrad = rCtx.createLinearGradient(0, 0, 0, h);
  rGrad.addColorStop(0.0, '#6a6a6a');
  rGrad.addColorStop(0.32, '#424242');
  rGrad.addColorStop(0.62, '#2d2d2d');
  rGrad.addColorStop(1.0, '#4a4a4a');
  rCtx.fillStyle = rGrad;
  rCtx.fillRect(0, 0, w, h);
  rCtx.fillStyle = '#9e9e9e';
  rCtx.fillRect(w * 0.82, 0, w * 0.18, h);
  rCtx.fillStyle = '#121212';
  rCtx.beginPath();
  rCtx.arc(ex, ey, 22, 0, Math.PI * 2);
  rCtx.fill();

  // 3. Height canvas -> Sobel tangent-space Normal map
  const { canvas: cHeight, ctx: hCtx } = createCanvasPair(w, h);
  hCtx.fillStyle = '#808080';
  hCtx.fillRect(0, 0, w, h);
  drawOverlappingScales(hCtx, w, h, 14, 12, 'height', 0.48);

  // Operculum & lateral line grooves in heightmap
  hCtx.strokeStyle = '#181818';
  hCtx.lineWidth = 9;
  hCtx.beginPath();
  hCtx.arc(w * 0.16, h * 0.54, h * 0.25, -Math.PI * 0.42, Math.PI * 0.44);
  hCtx.stroke();
  hCtx.strokeStyle = '#484848';
  hCtx.lineWidth = 5;
  hCtx.beginPath();
  hCtx.arc(w * 0.12, h * 0.52, h * 0.2, -Math.PI * 0.28, Math.PI * 0.34);
  hCtx.stroke();
  hCtx.strokeStyle = '#b8b8b8';
  hCtx.lineWidth = 4;
  hCtx.beginPath();
  hCtx.moveTo(w * 0.21, h * 0.4);
  hCtx.bezierCurveTo(w * 0.36, h * 0.34, w * 0.5, h * 0.49, w * 0.83, h * 0.5);
  hCtx.stroke();
  drawFinRays(hCtx, w, h, 'rgba(225, 225, 225, 0.72)', 3.2, 30);

  return {
    map: configureTexture(cColor, true),
    roughnessMap: configureTexture(cRough, false),
    normalMap: buildNormalMapFromHeightCanvas(cHeight, 2.4),
  };
}

function attachSwimShaderToPhysicalMaterial(
  material: THREE.MeshPhysicalMaterial,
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
        float bendEnvN = pow(htN, 1.65);
        float dBendEnvDt = 1.65 * pow(max(htN, 0.0001), 0.65);
        float waveArgN = aPhase - htN * uWaveNum;

        // Analytical lateral slope dx/dz rotates surface normal so metallic highlights ripple smoothly!
        float dWaveDt = ampN * (dBendEnvDt * sin(waveArgN) - bendEnvN * uWaveNum * cos(waveArgN));
        float dTurnDt = aTurnBend * uTurnAmp * 2.0 * htN;
        float dxdz = -(dWaveDt + dTurnDt) / lenTotal;
        float yawAngle = atan(dxdz);
        float cYaw = cos(yawAngle);
        float sYaw = sin(yawAngle);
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
        float bendEnvV = pow(htV, 1.65);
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
        varying vec3 vWorldPosFish;
        varying vec3 vWorldNormFish;`,
      )
      .replace(
        '#include <fog_fragment>',
        /* glsl */ `// Underwater caustics + iridescent Fresnel rim sheen applied BEFORE scattering
        vec3 fishN = normalize(vWorldNormFish);
        vec3 fishV = normalize(cameraPosition - vWorldPosFish);
        float upFacing = clamp(fishN.y * 0.58 + 0.42, 0.0, 1.0);
        float surfaceProx = smoothstep(-28.0, 26.0, vWorldPosFish.y);

        vec2 cUv = vWorldPosFish.xz * 0.22 + vWorldPosFish.y * 0.04;
        float ca = sin(cUv.x * 1.7 + cUv.y * 0.9 + uTime * 1.15);
        float cb = cos(cUv.y * 1.9 - cUv.x * 0.8 - uTime * 0.92);
        float cc = sin((cUv.x * 0.95 - cUv.y * 1.45) + uTime * 1.38);
        float caustic = pow(clamp((ca * cb + cc * 0.6) * 0.5 + 0.35, 0.0, 1.0), 3.4);
        gl_FragColor.rgb += vec3(0.46, 0.86, 0.98) * caustic * upFacing * surfaceProx * 0.22 * uSunIntensity;

        // Crisp underwater cyan-silver grazing edge sheen
        float rim = pow(1.0 - max(dot(fishN, fishV), 0.0), 3.2);
        gl_FragColor.rgb += vec3(0.32, 0.78, 0.94) * rim * (0.16 + 0.14 * upFacing) * uSunIntensity;

        // Seamless optical underwater absorption & backdrop scattering (zero floating silhouettes!)
        gl_FragColor.rgb = applyUnderwaterScattering(
          gl_FragColor.rgb,
          vWorldPosFish,
          cameraPosition,
          uFogDensity,
          uSunIntensity,
          uClarity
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
        float bendEnvV = pow(htV, 1.65);
        float waveArgV = aPhase - htV * uWaveNum;
        transformed.x += sin(waveArgV) * ampV * bendEnvV - sin(aPhase) * ampV * 0.075 * (1.0 - htV) + aTurnBend * uTurnAmp * htV * htV;`,
      );
  };
  return depthMat;
}

export function createSardineAsset(): FishAssetBundle {
  const eyeT = 0.092;
  const eyeYOffsetFrac = 0.14;

  const { geometry, halfLen } = buildFishGeometry({
    length: 2.55,
    lengthSegs: 28,
    radialSegs: 20,
    heightAt: (t) => {
      if (t < 0.32) {
        return Math.max(0.025, Math.sin((t / 0.32) * Math.PI * 0.5) * 0.31);
      }
      const k = (t - 0.32) / 0.68;
      return Math.max(0.058, (1 - Math.pow(k, 1.42)) * 0.31 + 0.058);
    },
    widthAt: (t) => {
      if (t < 0.28) {
        return Math.max(0.02, Math.sin((t / 0.28) * Math.PI * 0.5) * 0.145);
      }
      const k = (t - 0.28) / 0.72;
      return Math.max(0.028, (1 - Math.pow(k, 1.32)) * 0.145 + 0.028);
    },
    spineYAt: (t) => Math.sin(t * Math.PI) * 0.03,
    tailLength: 0.68,
    tailHalfSpan: 0.4,
    tailForkDepth: 0.62,
    dorsalStart: 0.37,
    dorsalEnd: 0.56,
    dorsalHeight: 0.25,
    analStart: 0.66,
    analEnd: 0.81,
    analHeight: 0.13,
    pectoralPos: 0.22,
    pectoralLength: 0.46,
    pectoralSpan: 0.28,
    pelvicPos: 0.44,
    pelvicLength: 0.22,
    pelvicHeight: 0.13,
    eyeT,
    eyeYOffsetFrac,
    eyeRadius: 0.068,
  });

  const eyeU = 0.02 + eyeT * 0.8;
  const eyeV = 0.5 + eyeYOffsetFrac * 0.48;
  const textures = createSardineTextures(eyeU, eyeV);

  const uniforms: FishSwimUniforms = {
    uTime: { value: 0 },
    uSwimAmp: { value: 0.3 },
    uTurnAmp: { value: 0.48 },
    uWaveNum: { value: 4.6 },
    uHalfLen: { value: halfLen },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uFogDensity: { value: 0.0135 },
  };

  const material = new THREE.MeshPhysicalMaterial({
    map: textures.map,
    roughnessMap: textures.roughnessMap,
    normalMap: textures.normalMap,
    normalScale: new THREE.Vector2(0.45, 0.45),
    metalness: 0.82,
    roughness: 0.24,
    clearcoat: 0.55,
    clearcoatRoughness: 0.14,
    envMapIntensity: 1.75,
  });
  attachSwimShaderToPhysicalMaterial(material, uniforms, 'sardine-phys-v2');
  const depthMaterial = createFishDepthMaterial(uniforms, 'sardine-depth-v2');

  return {
    geometry,
    material,
    depthMaterial,
    uniforms,
    dispose: () => {
      geometry.dispose();
      material.dispose();
      depthMaterial.dispose();
      textures.map.dispose();
      textures.roughnessMap.dispose();
      textures.normalMap.dispose();
    },
  };
}

export function createKampachiAsset(): FishAssetBundle {
  const eyeT = 0.092;
  const eyeYOffsetFrac = 0.14;

  const { geometry, halfLen } = buildFishGeometry({
    length: 9.2,
    lengthSegs: 40,
    radialSegs: 28,
    heightAt: (t) => {
      // Muscular torpedo with smooth arched forehead sloping to pointed snout
      if (t < 0.36) {
        return Math.max(0.15, Math.sin((t / 0.36) * Math.PI * 0.5) * 1.62);
      }
      const k = (t - 0.36) / 0.64;
      return Math.max(0.25, (1 - Math.pow(k, 1.38)) * 1.62 + 0.25);
    },
    widthAt: (t) => {
      if (t < 0.32) {
        return Math.max(0.1, Math.sin((t / 0.32) * Math.PI * 0.5) * 0.84);
      }
      const k = (t - 0.32) / 0.68;
      return Math.max(0.14, (1 - Math.pow(k, 1.34)) * 0.84 + 0.14);
    },
    spineYAt: (t) => Math.sin(t * Math.PI) * 0.14 - t * 0.05,
    tailLength: 2.55,
    tailHalfSpan: 2.18,
    tailForkDepth: 0.68,
    dorsalStart: 0.28,
    dorsalEnd: 0.44,
    dorsalHeight: 0.86,
    secondDorsal: { start: 0.46, end: 0.84, height: 0.72 },
    analStart: 0.57,
    analEnd: 0.84,
    analHeight: 0.62,
    pectoralPos: 0.23,
    pectoralLength: 2.05,
    pectoralSpan: 1.28,
    pelvicPos: 0.32,
    pelvicLength: 1.02,
    pelvicHeight: 0.66,
    eyeT,
    eyeYOffsetFrac,
    eyeRadius: 0.21,
  });

  const eyeU = 0.02 + eyeT * 0.8;
  const eyeV = 0.5 + eyeYOffsetFrac * 0.48;
  const textures = createKampachiTextures(eyeU, eyeV);

  const uniforms: FishSwimUniforms = {
    uTime: { value: 0 },
    uSwimAmp: { value: 0.96 },
    uTurnAmp: { value: 1.45 },
    uWaveNum: { value: 4.1 },
    uHalfLen: { value: halfLen },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uFogDensity: { value: 0.0135 },
  };

  const material = new THREE.MeshPhysicalMaterial({
    map: textures.map,
    roughnessMap: textures.roughnessMap,
    normalMap: textures.normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    metalness: 0.62,
    roughness: 0.3,
    clearcoat: 0.48,
    clearcoatRoughness: 0.18,
    envMapIntensity: 1.55,
  });
  attachSwimShaderToPhysicalMaterial(material, uniforms, 'kampachi-phys-v2');
  const depthMaterial = createFishDepthMaterial(uniforms, 'kampachi-depth-v2');

  return {
    geometry,
    material,
    depthMaterial,
    uniforms,
    dispose: () => {
      geometry.dispose();
      material.dispose();
      depthMaterial.dispose();
      textures.map.dispose();
      textures.roughnessMap.dispose();
      textures.normalMap.dispose();
    },
  };
}
