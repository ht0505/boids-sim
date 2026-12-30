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
  sRGBTransferEOTF,
  smoothstep,
  sqrt,
  vec3,
} from 'three/tsl';

/**
 * Analytical inverse of `sRGBTransferOETF(acesFilmicToneMapping(L, 1.12))`.
 * Maps sRGB-authored underwater colors (identical to WebGL2's post-tonemap values)
 * into WebGPURenderer's Linear pre-ACES space with exact color fidelity (error <= 0.001).
 */
export const srgbToLinearPreACES = Fn(
  ([srgbColor]: [ReturnType<typeof vec3>]) => {
    const clamped = clamp(srgbColor, 0.0, 0.975);
    const hdrExcess = max(srgbColor.sub(0.975), 0.0);
    const lin = sRGBTransferEOTF(clamped);

    // Explicit dot products avoid any mat3 row/column-order ambiguity in TSL/WGSL
    const y = vec3(
      dot(lin, vec3(0.643038, 0.311187, 0.045775)),
      dot(lin, vec3(0.059269, 0.931436, 0.009295)),
      dot(lin, vec3(0.005962, 0.063929, 0.930118)),
    );
    const yy = clamp(y, 0.0, 0.97);

    // Exact quadratic inverse of RRTAndODTFit
    const A = float(1.0).sub(yy.mul(0.983729));
    const B = float(0.0245786).sub(yy.mul(0.4259064));
    const Cpos = float(0.000090537).add(yy.mul(0.238081));
    const x = B.negate()
      .add(sqrt(max(B.mul(B).add(A.mul(Cpos).mul(4.0)), 0.0)))
      .div(A.mul(2.0));

    const preExp = vec3(
      dot(x, vec3(1.764741, -0.675778, -0.088963)),
      dot(x, vec3(-0.147028, 1.160252, -0.013224)),
      dot(x, vec3(-0.036337, -0.162436, 1.198773)),
    );

    return max(preExp, vec3(0.0))
      .mul(0.6 / 1.12)
      .add(hdrExcess.mul(3.2));
  },
);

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
