import * as THREE from 'three';
import {
  Fn,
  clamp,
  dot,
  exp,
  float,
  length,
  max,
  mix,
  normalize,
  pow,
  smoothstep,
  vec3,
} from 'three/tsl';

/**
 * TSL equivalent of sampleUnderwaterBackdrop used identically by Sky Dome,
 * Water Surface, and scene.fogNode so distant fish blend 100% seamlessly.
 */
export const sampleUnderwaterBackdropTSL = Fn(
  ([
    dir,
    sunIntensity,
    clarity,
    blueTint,
  ]: [
    ReturnType<typeof vec3>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
  ]) => {
    const d = normalize(dir);
    const y = d.y;

    const abyss = vec3(0.006, 0.038, 0.082);
    const deepBlue = vec3(0.016, 0.132, 0.238);
    const midCyan = vec3(0.052, 0.295, 0.442);
    const upperGlow = vec3(0.215, 0.625, 0.745);

    const clarityShift = mix(float(0.76), float(1.14), clamp(clarity, 0.0, 1.0));
    const col1 = mix(abyss, deepBlue, smoothstep(-0.68, -0.06, y));
    const col2 = mix(col1, midCyan.mul(clarityShift), smoothstep(-0.1, 0.34, y));
    const col3 = mix(
      col2,
      upperGlow.mul(mix(float(0.78), float(1.05), sunIntensity.mul(0.75))),
      smoothstep(0.3, 0.9, y),
    );

    const sunDir = normalize(vec3(0.05, 0.98, 0.04));
    const sunDot = max(dot(d, sunDir), 0.0);
    const halo = pow(sunDot, 6.5).mul(0.48).add(pow(sunDot, 24.0).mul(0.78));
    const haloTint = mix(
      vec3(0.95, 0.97, 0.99),
      vec3(0.64, 0.93, 1.0),
      blueTint,
    );
    const lit = col3.add(haloTint.mul(halo).mul(sunIntensity));

    const luma = dot(lit, vec3(0.299, 0.587, 0.114));
    const neutralWater = vec3(luma.mul(0.88), luma.mul(0.98), luma.mul(1.04));
    return mix(neutralWater, lit, mix(float(0.28), float(1.0), clamp(blueTint, 0.0, 1.0)));
  },
);

/**
 * TSL equivalent of applyUnderwaterScattering (Beer-Lambert absorption + exact backdrop mix).
 */
export const applyUnderwaterScatteringTSL = Fn(
  ([
    surfaceColor,
    worldPos,
    camPos,
    fogDensity,
    sunIntensity,
    clarity,
    blueTint,
  ]: [
    ReturnType<typeof vec3>,
    ReturnType<typeof vec3>,
    ReturnType<typeof vec3>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
  ]) => {
    const toFrag = worldPos.sub(camPos);
    const dist = length(toFrag);
    const viewDir = toFrag.div(max(dist, 0.0001));

    const tint = clamp(blueTint, 0.0, 1.0);
    const absorption = mix(
      vec3(1.12, 1.12, 1.12),
      vec3(2.25, 1.18, 0.78),
      tint,
    );
    const transmittance = exp(absorption.mul(dist.mul(fogDensity).negate()));
    const vis = exp(pow(dist.mul(fogDensity).mul(0.94), 1.18).negate());

    const inScatter = sampleUnderwaterBackdropTSL(
      viewDir,
      sunIntensity,
      clarity,
      tint,
    );

    const absorbed = surfaceColor
      .mul(transmittance)
      .add(inScatter.mul(vec3(1.0, 1.0, 1.0).sub(transmittance)).mul(0.88));
    return mix(inScatter, absorbed, vis);
  },
);

/**
 * Builds a high-contrast equirectangular underwater environment texture (512×256)
 * for WebGPURenderer IBL reflections without needing a GLSL PMREM shader pass.
 */
export function createUnderwaterEnvTexture(
  width = 512,
  height = 256,
): THREE.DataTexture {
  const data = new Uint8Array(width * height * 4);
  const smoothstep = (e0: number, e1: number, x: number): number => {
    const t = THREE.MathUtils.clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  for (let y = 0; y < height; y++) {
    // v = 1 -> zenith (+Y), v = 0 -> nadir (-Y)
    const v = 1 - (y + 0.5) / height;
    const theta = (1 - v) * Math.PI;
    const dy = Math.cos(theta);
    const sinTheta = Math.sin(theta);

    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const phi = u * Math.PI * 2;
      const dx = sinTheta * Math.cos(phi);
      const dz = sinTheta * Math.sin(phi);

      const tDeep = smoothstep(-0.75, 0.02, dy);
      const tUpper = smoothstep(0.02, 0.52, dy);
      const tZenith = smoothstep(0.56, 0.96, dy);

      let r = THREE.MathUtils.lerp(0.02, 0.05, tDeep);
      let g = THREE.MathUtils.lerp(0.09, 0.25, tDeep);
      let b = THREE.MathUtils.lerp(0.18, 0.42, tDeep);

      r = THREE.MathUtils.lerp(r, 0.24, tUpper);
      g = THREE.MathUtils.lerp(g, 0.64, tUpper);
      b = THREE.MathUtils.lerp(b, 0.78, tUpper);

      r = THREE.MathUtils.lerp(r, 0.78, tZenith);
      g = THREE.MathUtils.lerp(g, 0.95, tZenith);
      b = THREE.MathUtils.lerp(b, 1.0, tZenith);

      // Irregular caustic light patches overhead for organic scale glints
      if (dy > 0.15) {
        const px = (dx / Math.max(dy + 0.18, 0.25)) * 2.8;
        const pz = (dz / Math.max(dy + 0.18, 0.25)) * 2.8;
        const n =
          Math.sin(px * 1.4 + pz * 0.9) * Math.cos(pz * 1.6 - px * 0.7) * 0.5 +
          Math.sin(px * 2.7 - pz * 2.1 + 1.4) * 0.35;
        const patch = smoothstep(0.08, 0.65, n + 0.35) * smoothstep(0.15, 0.7, dy);
        r += patch * 0.42;
        g += patch * 0.48;
        b += patch * 0.5;
      }

      // Soft sun spot near top-right
      const sunDot = Math.max(dx * 0.12 + dy * 0.96 + dz * 0.08, 0);
      const sunGlow = Math.pow(sunDot, 14) * 0.9;
      r += sunGlow;
      g += sunGlow * 1.02;
      b += sunGlow * 1.04;

      // Cool side-fill horizon band
      const horizon = Math.exp(-Math.abs(dy + 0.05) * 4.5) * 0.22;
      r += horizon * 0.3;
      g += horizon * 0.75;
      b += horizon;

      const idx = (y * width + x) * 4;
      data[idx] = THREE.MathUtils.clamp(Math.round(r * 255), 0, 255);
      data[idx + 1] = THREE.MathUtils.clamp(Math.round(g * 255), 0, 255);
      data[idx + 2] = THREE.MathUtils.clamp(Math.round(b * 255), 0, 255);
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}
