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
 * Underwater backdrop supporting both:
 *   bloomMode = 0: Direct Linear-HDR deep-navy constants (zero ACES roundtrip overhead).
 *   bloomMode = 1: Exact WebGL2 EffectComposer/UnrealBloomPass input targets so Bloom ON
 *                  produces the identical luminous turquoise-aqua atmosphere as WebGL2.
 */
export const sampleUnderwaterBackdropTSL = Fn(
  ([
    dir,
    sunIntensity,
    clarity,
    blueTint,
    bloomMode,
  ]: [
    ReturnType<typeof vec3>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
  ]) => {
    const d = normalize(dir);
    const y = d.y;
    const bm = clamp(bloomMode, 0.0, 1.0);

    const abyss = mix(
      vec3(0.0037, 0.0102, 0.0193),
      vec3(0.006, 0.038, 0.082),
      bm,
    );
    const deepBlue = mix(
      vec3(0.009, 0.0293, 0.0603),
      vec3(0.016, 0.132, 0.238),
      bm,
    );
    const midCyan = mix(
      vec3(0.0196, 0.075, 0.1391),
      vec3(0.052, 0.295, 0.442),
      bm,
    );
    const upperGlow = mix(
      vec3(0.0305, 0.2498, 0.4107),
      vec3(0.215, 0.625, 0.745),
      bm,
    );

    const clarityShift = mix(
      mix(float(0.62), float(1.32), clamp(clarity, 0.0, 1.0)),
      mix(float(0.76), float(1.14), clamp(clarity, 0.0, 1.0)),
      bm,
    );
    const upperSun = mix(
      mix(float(0.66), float(1.12), sunIntensity.mul(0.75)),
      mix(float(0.78), float(1.05), sunIntensity.mul(0.75)),
      bm,
    );

    const col1 = mix(abyss, deepBlue, smoothstep(-0.68, -0.06, y));
    const col2 = mix(col1, midCyan.mul(clarityShift), smoothstep(-0.1, 0.34, y));
    const col3 = mix(col2, upperGlow.mul(upperSun), smoothstep(0.3, 0.9, y));

    const sunDir = normalize(vec3(0.05, 0.98, 0.04));
    const sunDot = max(dot(d, sunDir), 0.0);
    const halo = mix(
      pow(sunDot, 6.5).mul(0.34).add(pow(sunDot, 24.0).mul(0.48)),
      pow(sunDot, 6.5).mul(0.48).add(pow(sunDot, 24.0).mul(0.78)),
      bm,
    );
    const haloTint = mix(
      mix(vec3(0.72, 0.78, 0.84), vec3(0.28, 0.66, 0.82), blueTint),
      mix(vec3(0.95, 0.97, 0.99), vec3(0.64, 0.93, 1.0), blueTint),
      bm,
    );
    const lit = col3.add(haloTint.mul(halo).mul(sunIntensity));

    const luma = dot(
      lit,
      mix(vec3(0.2126, 0.7152, 0.0722), vec3(0.299, 0.587, 0.114), bm),
    );
    const neutralWater = mix(
      vec3(luma.mul(0.84), luma.mul(0.98), luma.mul(1.08)),
      vec3(luma.mul(0.88), luma.mul(0.98), luma.mul(1.04)),
      bm,
    );
    return mix(
      neutralWater,
      lit,
      mix(float(0.28), float(1.0), clamp(blueTint, 0.0, 1.0)),
    );
  },
);

/**
 * Beer-Lambert absorption & exact backdrop scattering matched to WebGL2.
 * Runs directly in scene.fogNode with zero per-pixel ACES roundtrip overhead.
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
    bloomMode,
  ]: [
    ReturnType<typeof vec3>,
    ReturnType<typeof vec3>,
    ReturnType<typeof vec3>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
    ReturnType<typeof float>,
  ]) => {
    const toFrag = worldPos.sub(camPos);
    const dist = length(toFrag);
    const viewDir = toFrag.div(max(dist, 0.0001));

    const tint = clamp(blueTint, 0.0, 1.0);
    const bm = clamp(bloomMode, 0.0, 1.0);

    const absorption = mix(
      mix(vec3(2.2, 2.2, 2.2), vec3(4.5, 2.35, 1.55), tint),
      mix(vec3(1.12, 1.12, 1.12), vec3(2.25, 1.18, 0.78), tint),
      bm,
    );
    const transmittance = exp(absorption.mul(dist.mul(fogDensity).negate()));
    const vis = mix(
      exp(pow(dist.mul(fogDensity).mul(1.05), 1.22).negate()),
      exp(pow(dist.mul(fogDensity).mul(0.94), 1.18).negate()),
      bm,
    );

    const inScatter = sampleUnderwaterBackdropTSL(
      viewDir,
      sunIntensity,
      clarity,
      tint,
      bm,
    );

    const inScatterWeight = mix(float(0.92), float(0.88), bm);
    const absorbed = surfaceColor
      .mul(transmittance)
      .add(
        inScatter
          .mul(vec3(1.0, 1.0, 1.0).sub(transmittance))
          .mul(inScatterWeight),
      );
    return mix(inScatter, absorbed, vis);
  },
);
