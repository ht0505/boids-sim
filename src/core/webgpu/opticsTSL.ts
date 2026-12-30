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
 * Direct Linear-HDR underwater backdrop matching WebGL2's deep ocean gradient & sun glow
 * without any per-pixel ACES roundtrip conversion overhead.
 * Constants are pre-inverted from WebGL2 sRGB targets under ACESFilmic(exposure=1.12).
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

    const abyss = vec3(0.0037, 0.0102, 0.0193);
    const deepBlue = vec3(0.009, 0.0293, 0.0603);
    const midCyan = vec3(0.0196, 0.075, 0.1391);
    const upperGlow = vec3(0.0305, 0.2498, 0.4107);

    const clarityShift = mix(float(0.62), float(1.32), clamp(clarity, 0.0, 1.0));
    const col1 = mix(abyss, deepBlue, smoothstep(-0.68, -0.06, y));
    const col2 = mix(col1, midCyan.mul(clarityShift), smoothstep(-0.1, 0.34, y));
    const col3 = mix(
      col2,
      upperGlow.mul(mix(float(0.66), float(1.12), sunIntensity.mul(0.75))),
      smoothstep(0.3, 0.9, y),
    );

    const sunDir = normalize(vec3(0.05, 0.98, 0.04));
    const sunDot = max(dot(d, sunDir), 0.0);
    // Keep zenith halo within controlled HDR range so Bloom stays silky (no blowout)
    const halo = pow(sunDot, 6.5).mul(0.34).add(pow(sunDot, 24.0).mul(0.48));
    const haloTint = mix(
      vec3(0.72, 0.78, 0.84),
      vec3(0.28, 0.66, 0.82),
      blueTint,
    );
    const lit = col3.add(haloTint.mul(halo).mul(sunIntensity));

    const luma = dot(lit, vec3(0.2126, 0.7152, 0.0722));
    const neutralWater = vec3(luma.mul(0.84), luma.mul(0.98), luma.mul(1.08));
    return mix(
      neutralWater,
      lit,
      mix(float(0.28), float(1.0), clamp(blueTint, 0.0, 1.0)),
    );
  },
);

/**
 * Direct Linear-space Beer-Lambert absorption & exact backdrop scattering.
 * Runs directly in scene.fogNode with zero per-pixel ACES forward/inverse overhead.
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
      vec3(2.2, 2.2, 2.2),
      vec3(4.5, 2.35, 1.55),
      tint,
    );
    const transmittance = exp(absorption.mul(dist.mul(fogDensity).negate()));
    const vis = exp(pow(dist.mul(fogDensity).mul(1.05), 1.22).negate());

    const inScatter = sampleUnderwaterBackdropTSL(
      viewDir,
      sunIntensity,
      clarity,
      tint,
    );

    const absorbed = surfaceColor
      .mul(transmittance)
      .add(inScatter.mul(vec3(1.0, 1.0, 1.0).sub(transmittance)).mul(0.92));
    return mix(inScatter, absorbed, vis);
  },
);
