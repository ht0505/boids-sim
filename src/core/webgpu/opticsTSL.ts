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
