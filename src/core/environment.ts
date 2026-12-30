import * as THREE from 'three';
import type {
  EnvironmentParams,
  GodRayQuality,
  GraphicsSettings,
} from '../types/simulation';

export interface UnderwaterEnvironment {
  update: (
    elapsed: number,
    envParams: EnvironmentParams,
    graphics: GraphicsSettings,
  ) => void;
  applySettings: (
    envParams: EnvironmentParams,
    graphics: GraphicsSettings,
  ) => void;
  dispose: () => void;
}

const RAY_COUNTS: Record<GodRayQuality, number> = {
  off: 0,
  low: 10,
  medium: 18,
  high: 30,
};

/**
 * Consistent optical fog density mapping shared across sky, fog, and fish shaders.
 * 0.0 -> murky coastal water (0.036)
 * 0.65 -> natural open-ocean depth (~0.0135)
 * 1.0 -> crystal-clear tropical water (0.0055)
 */
export function getFogDensity(waterClarity: number): number {
  const c = THREE.MathUtils.clamp(waterClarity, 0, 1);
  return 0.036 * Math.pow(0.0055 / 0.036, c);
}

/**
 * Shared GLSL optical underwater backdrop & Beer-Lambert scattering functions.
 * Used identically by skyDome, waterSurface, and fish materials so distant objects
 * vanish seamlessly into the exact ocean gradient behind them with zero floating silhouettes.
 */
export const UNDERWATER_OPTICS_GLSL = /* glsl */ `
vec3 sampleUnderwaterBackdrop(vec3 dir, float sunIntensity, float clarity, float blueTint) {
  vec3 d = normalize(dir);
  float y = d.y;

  vec3 abyss    = vec3(0.006, 0.038, 0.082);
  vec3 deepBlue = vec3(0.016, 0.132, 0.238);
  vec3 midCyan  = vec3(0.052, 0.295, 0.442);
  vec3 upperGlow = vec3(0.215, 0.625, 0.745);

  float clarityShift = mix(0.76, 1.14, clamp(clarity, 0.0, 1.0));
  vec3 col = mix(abyss, deepBlue, smoothstep(-0.68, -0.06, y));
  col = mix(col, midCyan * clarityShift, smoothstep(-0.10, 0.34, y));
  col = mix(col, upperGlow * mix(0.78, 1.05, sunIntensity * 0.75), smoothstep(0.30, 0.90, y));

  // Overhead Snell's window atmospheric sun glow
  vec3 sunDir = normalize(vec3(0.05, 0.98, 0.04));
  float sunDot = max(dot(d, sunDir), 0.0);
  float halo = pow(sunDot, 6.5) * 0.48 + pow(sunDot, 24.0) * 0.78;
  vec3 haloTint = mix(vec3(0.95, 0.97, 0.99), vec3(0.64, 0.93, 1.0), blueTint);
  col += haloTint * halo * sunIntensity;

  // Blue-cast adjustment: 0.0 = neutral clear marine tone, 1.0 = deep ocean blue
  float luma = dot(col, vec3(0.299, 0.587, 0.114));
  vec3 neutralWater = vec3(luma * 0.88, luma * 0.98, luma * 1.04);
  col = mix(neutralWater, col, mix(0.28, 1.0, clamp(blueTint, 0.0, 1.0)));

  return col;
}

vec3 applyUnderwaterScattering(
  vec3 surfaceColor,
  vec3 worldPos,
  vec3 camPos,
  float fogDensity,
  float sunIntensity,
  float clarity,
  float blueTint
) {
  vec3 toFrag = worldPos - camPos;
  float dist = length(toFrag);
  vec3 viewDir = dist > 0.0001 ? toFrag / dist : vec3(0.0, 0.0, -1.0);

  // Neutral achromatic attenuation at blueTint=0 -> strong red-absorbing blue shift at blueTint=1
  float tint = clamp(blueTint, 0.0, 1.0);
  vec3 absorption = mix(vec3(1.12, 1.12, 1.12), vec3(2.25, 1.18, 0.78), tint);
  vec3 transmittance = exp(-dist * fogDensity * absorption);

  // Unified visibility fade guarantees distant fish blend 100% into the backdrop
  float vis = exp(-pow(dist * fogDensity * 0.94, 1.18));

  vec3 inScatter = sampleUnderwaterBackdrop(viewDir, sunIntensity, clarity, tint);

  vec3 absorbed = surfaceColor * transmittance + inScatter * (1.0 - transmittance) * 0.88;
  return mix(inScatter, absorbed, vis);
}
`;

/**
 * Pre-bakes a seamless tileable 256×256 RGBA wave & noise texture once at startup:
 *   R: dH/dx slope (0..255 centered at 128)
 *   G: dH/dy slope (0..255 centered at 128)
 *   B: normalized height H (0..255)
 *   A: organic caustic ridge net (0..255)
 * Replaces ~25 per-pixel FBM evaluations on the water surface and god rays with fast lookups.
 */
export function createTileableWaveTexture(size = 256): THREE.DataTexture {
  const heights = new Float32Array(size * size);

  const hashGrad = (ix: number, iy: number, period: number): [number, number] => {
    const wx = ((ix % period) + period) % period;
    const wy = ((iy % period) + period) % period;
    const h = Math.sin(wx * 127.1 + wy * 311.7) * 43758.5453123;
    const ang = (h - Math.floor(h)) * Math.PI * 2;
    return [Math.cos(ang), Math.sin(ang)];
  };

  const smooth = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);

  const periodicNoise = (u: number, v: number, period: number): number => {
    const x = u * period;
    const y = v * period;
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const sx = smooth(fx);
    const sy = smooth(fy);

    const g00 = hashGrad(ix, iy, period);
    const g10 = hashGrad(ix + 1, iy, period);
    const g01 = hashGrad(ix, iy + 1, period);
    const g11 = hashGrad(ix + 1, iy + 1, period);

    const d00 = g00[0] * fx + g00[1] * fy;
    const d10 = g10[0] * (fx - 1) + g10[1] * fy;
    const d01 = g01[0] * fx + g01[1] * (fy - 1);
    const d11 = g11[0] * (fx - 1) + g11[1] * (fy - 1);

    const nx0 = d00 + (d10 - d00) * sx;
    const nx1 = d01 + (d11 - d01) * sx;
    return nx0 + (nx1 - nx0) * sy;
  };

  let minH = Infinity;
  let maxH = -Infinity;
  const octaves: ReadonlyArray<[number, number]> = [
    [4, 0.5],
    [8, 0.28],
    [16, 0.14],
    [32, 0.08],
  ];

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      let val = 0;
      for (const [period, amp] of octaves) {
        val += periodicNoise(u, v, period) * amp;
      }
      heights[y * size + x] = val;
      if (val < minH) minH = val;
      if (val > maxH) maxH = val;
    }
  }

  const invRange = 1 / Math.max(maxH - minH, 0.0001);
  for (let i = 0; i < heights.length; i++) {
    heights[i] = (heights[i] - minH) * invRange;
  }

  const data = new Uint8Array(size * size * 4);
  const slopeGain = size * 0.045;
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const hC = heights[y * size + x];
      const dX = (heights[y * size + xp] - heights[y * size + xm]) * slopeGain;
      const dY = (heights[yp * size + x] - heights[ym * size + x]) * slopeGain;
      const caustic = Math.pow(Math.max(0, 1 - Math.abs(hC * 2 - 1)), 2.8);

      const idx = (y * size + x) * 4;
      data[idx] = THREE.MathUtils.clamp(Math.round((dX * 0.5 + 0.5) * 255), 0, 255);
      data[idx + 1] = THREE.MathUtils.clamp(Math.round((dY * 0.5 + 0.5) * 255), 0, 255);
      data[idx + 2] = THREE.MathUtils.clamp(Math.round(hC * 255), 0, 255);
      data[idx + 3] = THREE.MathUtils.clamp(Math.round(caustic * 255), 0, 255);
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds a high-contrast equirectangular underwater environment texture (512×256)
 * shared identically by WebGL2 and WebGPU so PMREM IBL reflections match 1:1.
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

      let r = THREE.MathUtils.lerp(0.008, 0.025, tDeep);
      let g = THREE.MathUtils.lerp(0.042, 0.165, tDeep);
      let b = THREE.MathUtils.lerp(0.095, 0.285, tDeep);

      r = THREE.MathUtils.lerp(r, 0.145, tUpper);
      g = THREE.MathUtils.lerp(g, 0.565, tUpper);
      b = THREE.MathUtils.lerp(b, 0.72, tUpper);

      r = THREE.MathUtils.lerp(r, 0.68, tZenith);
      g = THREE.MathUtils.lerp(g, 0.94, tZenith);
      b = THREE.MathUtils.lerp(b, 1.0, tZenith);

      // Irregular bright caustic light patches overhead for organic scale glints
      if (dy > 0.15) {
        const px = (dx / Math.max(dy + 0.18, 0.25)) * 3.1;
        const pz = (dz / Math.max(dy + 0.18, 0.25)) * 3.1;
        const n =
          Math.sin(px * 1.4 + pz * 0.9) * Math.cos(pz * 1.6 - px * 0.7) * 0.5 +
          Math.sin(px * 2.7 - pz * 2.1 + 1.4) * 0.35;
        const patch = smoothstep(0.08, 0.62, n + 0.36) * smoothstep(0.15, 0.72, dy);
        r += patch * 0.44;
        g += patch * 0.49;
        b += patch * 0.52;
      }

      // Soft sun spot near top-right
      const sunDot = Math.max(dx * 0.12 + dy * 0.96 + dz * 0.08, 0);
      const sunGlow = Math.pow(sunDot, 14) * 0.95;
      r += sunGlow;
      g += sunGlow * 1.03;
      b += sunGlow * 1.06;

      // Cool side-fill horizon band
      const horizon = Math.exp(-Math.abs(dy + 0.05) * 4.5) * 0.24;
      r += horizon * 0.25;
      g += horizon * 0.78;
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

/**
 * High-contrast underwater PMREM cubemap baked from the shared equirectangular
 * environment texture so WebGL2 and WebGPU reflections match 1:1.
 */
function createPmremEnvironment(
  renderer: THREE.WebGLRenderer,
): THREE.WebGLRenderTarget {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envSrcTex = createUnderwaterEnvTexture(512, 256);
  const envRT = pmrem.fromEquirectangular(envSrcTex);
  envSrcTex.dispose();
  pmrem.dispose();
  return envRT;
}

function createGodRayRibbonGeometry(
  topWidth: number,
  bottomWidth: number,
  height: number,
): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const ht = topWidth * 0.5;
  const hb = bottomWidth * 0.5;

  const positions = new Float32Array([
    -ht, 0, 0,
    ht, 0, 0,
    hb, -height, 0,
    -hb, -height, 0,
  ]);
  const uvs = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]);
  const indices = [0, 2, 1, 0, 3, 2];

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

export function createUnderwaterEnvironment(
  scene: THREE.Scene,
  renderer: THREE.WebGLRenderer,
): UnderwaterEnvironment {
  // Exponential underwater fog (kept in sync with fish optical scattering)
  const fog = new THREE.FogExp2('#052a45', getFogDensity(0.65));
  scene.fog = fog;
  scene.background = new THREE.Color('#031b30');

  // High-contrast underwater PMREM cubemap for metallic silver fish reflections
  const envRT = createPmremEnvironment(renderer);
  scene.environment = envRT.texture;

  // Lighting setup tuned for crisp underwater metallic shading
  const hemiLight = new THREE.HemisphereLight('#8ce4f8', '#021222', 1.15);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight('#e4f9ff', 2.4);
  sunLight.position.set(12, 62, 16);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(1024, 1024);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 135;
  sunLight.shadow.camera.left = -48;
  sunLight.shadow.camera.right = 48;
  sunLight.shadow.camera.top = 48;
  sunLight.shadow.camera.bottom = -48;
  sunLight.shadow.bias = -0.0005;
  sunLight.shadow.normalBias = 0.03;
  sunLight.shadow.radius = 2.5;
  scene.add(sunLight);

  // Upward pelagic bounce fill so silver bellies stay luminous
  const bounceLight = new THREE.DirectionalLight('#2c8cb5', 0.65);
  bounceLight.position.set(-22, -18, 28);
  scene.add(bounceLight);

  // Cool rim backlight to carve crisp fish silhouettes against deep ocean
  const rimLight = new THREE.DirectionalLight('#5dc2e2', 0.85);
  rimLight.position.set(-18, 22, -34);
  scene.add(rimLight);

  // Shared pre-baked seamless wave/noise texture for fast sky shafts, water surface & god rays
  const waveTex = createTileableWaveTexture(256);

  // Underwater gradient sky dome (identical sampleUnderwaterBackdrop as fish scattering)
  // renderOrder = 1000 lets opaque fish fill the depth buffer first (hardware Early-Z rejection)
  const skyGeo = new THREE.SphereGeometry(280, 24, 16);
  const skyUniforms = {
    uTime: { value: 0 },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uBlueTint: { value: 0.75 },
    uWaveMap: { value: waveTex },
  };
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: skyUniforms,
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      ${UNDERWATER_OPTICS_GLSL}
      varying vec3 vWorldDir;
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uBlueTint;
      uniform sampler2D uWaveMap;

      void main() {
        vec3 dir = normalize(vWorldDir);
        vec3 col = sampleUnderwaterBackdrop(dir, uSunIntensity, uClarity, uBlueTint);

        // Soft organic distant haze shafts matched 1:1 with WebGPU sky dome
        float azim = atan(dir.x, dir.z);
        float n1 = texture2D(uWaveMap, vec2(azim * 0.28 + dir.y * 0.14, uTime * 0.012)).b;
        float shaft = pow(clamp(n1, 0.0, 1.0), 2.4);
        float mask = smoothstep(-0.18, 0.48, dir.y) * (1.0 - smoothstep(0.72, 0.98, dir.y));
        vec3 shaftTint = mix(vec3(0.78, 0.84, 0.88), vec3(0.28, 0.72, 0.86), uBlueTint);
        col += shaftTint * shaft * mask * 0.09 * uSunIntensity;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  skyDome.renderOrder = 1000;
  scene.add(skyDome);

  // Organic non-grid ocean surface overhead (Snell's Window) — 3 texture lookups/px
  const surfaceGeo = new THREE.PlaneGeometry(380, 380, 32, 32);
  surfaceGeo.rotateX(Math.PI / 2);
  const surfaceUniforms = {
    uTime: { value: 0 },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uBlueTint: { value: 0.75 },
    uWaveMap: { value: waveTex },
  };
  const surfaceMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    fog: false,
    uniforms: surfaceUniforms,
    vertexShader: /* glsl */ `
      uniform float uTime;
      varying vec2 vUv;
      varying vec3 vWorldPos;

      float vertexWave(vec2 xz, float t) {
        float h = 0.0;
        // 5 non-orthogonal wave directions to eliminate any grid/checkerboard pattern
        h += sin(dot(xz, vec2(0.086, 0.051)) + t * 1.05) * 0.72;
        h += sin(dot(xz, vec2(-0.042, 0.091)) + t * 1.32 + 1.4) * 0.54;
        h += sin(dot(xz, vec2(0.029, -0.096)) + t * 0.88 + 3.1) * 0.42;
        h += sin(dot(xz, vec2(-0.143, -0.057)) + t * 1.72 + 2.2) * 0.24;
        h += sin(dot(xz, vec2(0.118, -0.142)) + t * 1.95 + 0.7) * 0.18;
        return h;
      }

      void main() {
        vUv = uv;
        vec3 p = position;
        p.y += vertexWave(p.xz, uTime);
        vec4 wp = modelMatrix * vec4(p, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      ${UNDERWATER_OPTICS_GLSL}
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uBlueTint;
      uniform sampler2D uWaveMap;
      varying vec2 vUv;
      varying vec3 vWorldPos;

      const mat2 ROT_A = mat2(0.7986, -0.6018, 0.6018, 0.7986); // ~37 deg
      const mat2 ROT_B = mat2(0.8746, 0.4848, -0.4848, 0.8746); // ~-29 deg

      void main() {
        vec2 baseUv = vWorldPos.xz * 0.011;

        // 3 rotated, non-commensurate scrolling samples eliminate all visible tiling or grid lines
        vec4 w0 = texture2D(uWaveMap, baseUv + vec2(uTime * 0.018, -uTime * 0.012));
        vec4 w1 = texture2D(uWaveMap, ROT_A * baseUv * 1.63 + vec2(-uTime * 0.022, uTime * 0.016));
        vec4 w2 = texture2D(uWaveMap, ROT_B * baseUv * 2.71 + vec2(uTime * 0.028, uTime * 0.024));

        vec2 slope = (w0.rg * 2.0 - 1.0) * 0.52
                   + (w1.rg * 2.0 - 1.0) * 0.34
                   + (w2.rg * 2.0 - 1.0) * 0.22;
        float crest = w0.b * 0.5 + w1.b * 0.32 + w2.b * 0.18;
        float causticNet = pow(clamp(w0.a * 0.42 + w1.a * 0.36 + w2.a * 0.22, 0.0, 1.0), 1.6);

        vec3 N = normalize(vec3(slope.x * 1.45, -1.0, slope.y * 1.45));
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 viewDir = -V;
        vec3 sunDir = normalize(vec3(0.08, 0.96, 0.04));

        float cosTheta = clamp(dot(N, V), 0.0, 1.0);
        float snellWindow = smoothstep(0.26, 0.74, cosTheta);

        vec3 R = reflect(viewDir, N);
        float specBroad = pow(max(dot(R, -sunDir), 0.0), 6.0);
        float specSharp = pow(max(dot(R, -sunDir), 0.0), 26.0);

        float brightCenter = smoothstep(105.0, 10.0, length(vWorldPos.xz));

        vec3 backdrop = sampleUnderwaterBackdrop(viewDir, uSunIntensity, uClarity, uBlueTint);
        vec3 deepWater = mix(vec3(0.18, 0.25, 0.29), vec3(0.04, 0.28, 0.42), uBlueTint);
        vec3 deepTIR = mix(backdrop * 0.92, deepWater, 0.35);
        vec3 refractLow = mix(vec3(0.42, 0.52, 0.56), vec3(0.14, 0.56, 0.72), uBlueTint);
        vec3 skyRefract = mix(refractLow, vec3(0.76, 0.96, 1.0), smoothstep(0.22, 0.82, crest) * 0.65 + brightCenter * 0.35);

        vec3 col = mix(deepTIR, skyRefract, snellWindow);
        col += vec3(0.92, 0.99, 1.0) * (causticNet * 0.45 + specBroad * 0.48) * snellWindow * (0.45 + brightCenter * 0.65);
        col += vec3(1.1, 1.15, 1.18) * specSharp * (0.55 + brightCenter * 0.75);
        col *= mix(0.65, 1.18, uSunIntensity * 0.75);

        float distFromCenter = length((vUv - 0.5) * 2.0);
        float edgeFade = smoothstep(0.98, 0.16, distFromCenter);
        float dist = length(vWorldPos - cameraPosition);
        float clarityFade = mix(0.72, 1.0, uClarity) * exp(-dist * 0.0022);
        float alpha = edgeFade * clarityFade * (0.24 + snellWindow * 0.64);

        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
  const waterSurface = new THREE.Mesh(surfaceGeo, surfaceMat);
  waterSurface.position.set(0, 42, 0);
  scene.add(waterSurface);

  // Volumetric god rays group (rebuilt smoothly when quality tier changes)
  const rayGroup = new THREE.Group();
  scene.add(rayGroup);
  const rayUniforms = {
    uTime: { value: 0 },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uBlueTint: { value: 0.75 },
    uOpacity: { value: 0.14 },
    uWaveMap: { value: waveTex },
  };
  const rayMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    fog: false,
    uniforms: rayUniforms,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      varying float vSeed;
      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormalWorld = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        vSeed = modelMatrix[3].x * 0.37 + modelMatrix[3].z * 0.53;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uBlueTint;
      uniform float uOpacity;
      uniform sampler2D uWaveMap;
      varying vec2 vUv;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      varying float vSeed;

      void main() {
        float e = clamp(sin(vUv.x * 3.14159265), 0.0, 1.0);
        float edgeFade = e * e;

        float vertFade = smoothstep(0.0, 0.62, vUv.y) * smoothstep(1.0, 0.86, vUv.y);
        float ndv = abs(dot(normalize(vNormalWorld), normalize(vViewDir)));
        float fresnel = ndv * sqrt(ndv);

        // Fast pre-baked noise texture lookups replace per-pixel gradient noise on overlapping beams
        float n1 = texture2D(uWaveMap, vec2(vUv.x * 0.42 + vSeed * 0.11, uTime * 0.018 + vUv.y * 0.08)).b;
        float n2 = texture2D(uWaveMap, vec2(vUv.x * 0.86 - vSeed * 0.07, -uTime * 0.014 + vUv.y * 0.06 + 0.37)).b;
        float organicStreak = smoothstep(0.22, 0.82, n1 * 0.62 + n2 * 0.38);
        float pulse = 0.84 + 0.16 * n1;

        float clarityFactor = mix(0.65, 1.15, uClarity);
        float alpha = edgeFade * vertFade * fresnel * (0.35 + organicStreak * 0.65) * pulse * uOpacity * uSunIntensity * clarityFactor;
        vec3 rayDeep = mix(vec3(0.58, 0.66, 0.70), vec3(0.16, 0.58, 0.74), uBlueTint);
        vec3 rayTop = mix(vec3(0.98, 0.99, 1.0), vec3(0.76, 0.96, 1.0), uBlueTint);
        vec3 col = mix(rayDeep, rayTop, vUv.y);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  let currentRayQuality: GodRayQuality | null = null;
  const rayGeometries: THREE.BufferGeometry[] = [];

  const rebuildGodRays = (quality: GodRayQuality) => {
    if (currentRayQuality === quality) return;
    currentRayQuality = quality;

    while (rayGroup.children.length > 0) {
      rayGroup.remove(rayGroup.children[0]);
    }
    for (const g of rayGeometries) g.dispose();
    rayGeometries.length = 0;

    const count = RAY_COUNTS[quality];
    if (count === 0) {
      rayGroup.visible = false;
      return;
    }

    rayGroup.visible = true;
    rayUniforms.uOpacity.value =
      quality === 'low' ? 0.14 : quality === 'medium' ? 0.098 : 0.072;

    for (let i = 0; i < count; i++) {
      const seed = i * 2.3999632;
      const radial = Math.sqrt((i + 0.4) / count) * 26;
      const x = Math.cos(seed) * radial;
      const z = Math.sin(seed) * radial * 0.6 - 7;

      const topW = 2.8 + (i % 4) * 1.4;
      const bottomW = topW * (2.9 + (i % 3) * 0.75);
      const height = 68 + (i % 5) * 8;

      const geo = createGodRayRibbonGeometry(topW, bottomW, height);
      rayGeometries.push(geo);

      const mesh = new THREE.Mesh(geo, rayMat);
      mesh.position.set(x, 42.5, z);
      mesh.rotation.z = -x * 0.019 + (i % 2 === 0 ? 0.04 : -0.04);
      mesh.rotation.x = 0.07 + Math.sin(seed * 0.5) * 0.05;
      mesh.rotation.y = (i / count) * Math.PI;
      rayGroup.add(mesh);
    }
  };

  // Marine snow particles — 100% GPU vertex shader animation (zero CPU loop & zero upload)
  const particleCount = 650;
  const particlePositions = new Float32Array(particleCount * 3);
  const particleSeeds = new Float32Array(particleCount);
  for (let i = 0; i < particleCount; i++) {
    particlePositions[i * 3] = (Math.random() - 0.5) * 130;
    particlePositions[i * 3 + 1] = Math.random() * 72 - 32;
    particlePositions[i * 3 + 2] = (Math.random() - 0.5) * 120;
    particleSeeds[i] = Math.random() * Math.PI * 2;
  }

  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute(
    'position',
    new THREE.BufferAttribute(particlePositions, 3),
  );
  particleGeo.setAttribute(
    'aSeed',
    new THREE.BufferAttribute(particleSeeds, 1),
  );
  const particleUniforms = {
    uTime: { value: 0 },
    uPixelRatio: { value: renderer.getPixelRatio() },
    uColor: { value: new THREE.Color('#9ce4f8') },
    uFogDensity: { value: getFogDensity(0.65) },
  };
  const particleMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: particleUniforms,
    vertexShader: /* glsl */ `
      attribute float aSeed;
      uniform float uTime;
      uniform float uPixelRatio;
      varying float vViewDist;
      void main() {
        vec3 p = position;
        p.x += sin(uTime * 0.28 + aSeed) * 1.4;
        p.z += cos(uTime * 0.21 + aSeed * 1.3) * 0.9;
        float speed = 0.42 + fract(aSeed * 0.618) * 0.35;
        p.y = mod(p.y - uTime * speed + 32.0, 72.0) - 32.0;

        vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
        vViewDist = -mvPosition.z;
        gl_PointSize = clamp((13.0 * uPixelRatio) / max(vViewDist, 1.0), 1.0, 6.0);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uFogDensity;
      varying float vViewDist;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5)) * 2.0;
        if (d > 1.0) discard;
        float s = 1.0 - d;
        float soft = s * s;
        float fogFade = exp(-vViewDist * uFogDensity * 1.15);
        gl_FragColor = vec4(uColor, soft * 0.36 * fogFade);
      }
    `,
  });
  const marineSnow = new THREE.Points(particleGeo, particleMat);
  scene.add(marineSnow);

  let currentShadowSize: number = 1024;
  let lastClarity = -1;
  let lastSun = -1;
  let lastBlueTint = -1;
  let lastShadows: boolean | null = null;

  // Reusable color pairs for zero-allocation Blue Tint white-balance adjustment
  const sunNeutral = new THREE.Color('#fffdf7');
  const sunBlue = new THREE.Color('#e0f7ff');
  const hemiSkyNeutral = new THREE.Color('#edf3f6');
  const hemiSkyBlue = new THREE.Color('#8ce4f8');
  const hemiGroundNeutral = new THREE.Color('#1c2933');
  const hemiGroundBlue = new THREE.Color('#021222');
  const bounceNeutral = new THREE.Color('#b0c0c8');
  const bounceBlue = new THREE.Color('#2c8cb5');
  const rimNeutral = new THREE.Color('#e2ecf0');
  const rimBlue = new THREE.Color('#5dc2e2');
  const snowNeutral = new THREE.Color('#e6f0f5');
  const snowBlue = new THREE.Color('#9ce4f8');
  const fogNeutral = new THREE.Color('#163345');
  const fogBlue = new THREE.Color('#052a45');

  const applySettings = (
    envParams: EnvironmentParams,
    graphics: GraphicsSettings,
  ) => {
    const clarity = THREE.MathUtils.clamp(envParams.waterClarity, 0, 1);
    const blueTint = THREE.MathUtils.clamp(envParams.blueTint, 0, 1);
    const sun = envParams.sunlightIntensity;

    const clarityChanged = Math.abs(clarity - lastClarity) > 0.0005;
    const blueChanged = Math.abs(blueTint - lastBlueTint) > 0.0005;
    const sunChanged = Math.abs(sun - lastSun) > 0.0005;

    if (clarityChanged) {
      lastClarity = clarity;
      const density = getFogDensity(clarity);
      fog.density = density;
      skyUniforms.uClarity.value = clarity;
      surfaceUniforms.uClarity.value = clarity;
      rayUniforms.uClarity.value = clarity;
      particleUniforms.uFogDensity.value = density;
    }

    if (blueChanged) {
      lastBlueTint = blueTint;
      fog.color.lerpColors(fogNeutral, fogBlue, blueTint);
      skyUniforms.uBlueTint.value = blueTint;
      surfaceUniforms.uBlueTint.value = blueTint;
      rayUniforms.uBlueTint.value = blueTint;

      sunLight.color.lerpColors(sunNeutral, sunBlue, blueTint);
      hemiLight.color.lerpColors(hemiSkyNeutral, hemiSkyBlue, blueTint);
      hemiLight.groundColor.lerpColors(hemiGroundNeutral, hemiGroundBlue, blueTint);
      bounceLight.color.lerpColors(bounceNeutral, bounceBlue, blueTint);
      rimLight.color.lerpColors(rimNeutral, rimBlue, blueTint);
      particleUniforms.uColor.value.lerpColors(snowNeutral, snowBlue, blueTint);
    }

    if (sunChanged) {
      lastSun = sun;
      sunLight.intensity = 2.4 * sun;
      hemiLight.intensity = 0.72 + sun * 0.42;
      skyUniforms.uSunIntensity.value = sun;
      surfaceUniforms.uSunIntensity.value = sun;
      rayUniforms.uSunIntensity.value = sun;
    }

    if (lastShadows !== graphics.shadows) {
      lastShadows = graphics.shadows;
      renderer.shadowMap.enabled = graphics.shadows;
      sunLight.castShadow = graphics.shadows;
    }

    if (graphics.shadowMapSize !== currentShadowSize) {
      currentShadowSize = graphics.shadowMapSize;
      sunLight.shadow.mapSize.set(currentShadowSize, currentShadowSize);
      if (sunLight.shadow.map) {
        sunLight.shadow.map.dispose();
        sunLight.shadow.map = null;
      }
    }

    rebuildGodRays(graphics.godRays);
  };

  const update = (
    elapsed: number,
    envParams: EnvironmentParams,
    graphics: GraphicsSettings,
  ) => {
    skyUniforms.uTime.value = elapsed;
    surfaceUniforms.uTime.value = elapsed;
    rayUniforms.uTime.value = elapsed;
    particleUniforms.uTime.value = elapsed;
    particleUniforms.uPixelRatio.value = renderer.getPixelRatio();

    applySettings(envParams, graphics);
  };

  const dispose = () => {
    scene.environment = null;
    envRT.dispose();

    waveTex.dispose();

    skyGeo.dispose();
    skyMat.dispose();

    surfaceGeo.dispose();
    surfaceMat.dispose();

    for (const g of rayGeometries) g.dispose();
    rayMat.dispose();

    particleGeo.dispose();
    particleMat.dispose();

    if (sunLight.shadow.map) {
      sunLight.shadow.map.dispose();
    }

    scene.remove(
      hemiLight,
      sunLight,
      bounceLight,
      rimLight,
      skyDome,
      waterSurface,
      rayGroup,
      marineSnow,
    );
  };

  return { update, applySettings, dispose };
}
