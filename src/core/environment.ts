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

const NOISE_GLSL = /* glsl */ `
vec2 uwHash22(vec2 p) {
  p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return -1.0 + 2.0 * fract(sin(p) * 43758.5453123);
}

float uwGradNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  float a = dot(uwHash22(i + vec2(0.0, 0.0)), f - vec2(0.0, 0.0));
  float b = dot(uwHash22(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0));
  float c = dot(uwHash22(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0));
  float d = dot(uwHash22(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0));

  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

const mat2 UW_ROT = mat2(0.80, -0.60, 0.60, 0.80);

float uwFbm(vec2 p) {
  float value = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 5; i++) {
    value += amp * uwGradNoise(p);
    p = UW_ROT * p * 2.03 + vec2(11.3, 7.1);
    amp *= 0.5;
  }
  return value;
}
`;

function createSoftParticleTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(
      size / 2,
      size / 2,
      0,
      size / 2,
      size / 2,
      size / 2,
    );
    grad.addColorStop(0.0, 'rgba(215, 246, 255, 0.95)');
    grad.addColorStop(0.32, 'rgba(130, 210, 238, 0.42)');
    grad.addColorStop(1.0, 'rgba(30, 110, 155, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

/**
 * High-contrast underwater PMREM cubemap with organic bright caustic patches overhead,
 * turquoise upper scatter ring, ocean-blue horizon, and deep navy nadir so silver fish
 * scales catch sparkling natural underwater reflections.
 */
function createPmremEnvironment(
  renderer: THREE.WebGLRenderer,
): THREE.WebGLRenderTarget {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  const domeGeo = new THREE.SphereGeometry(20, 48, 32);
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: {},
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      ${NOISE_GLSL}
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float h = d.y;

        vec3 nadir = vec3(0.008, 0.042, 0.095);
        vec3 deep  = vec3(0.025, 0.165, 0.285);
        vec3 upper = vec3(0.145, 0.565, 0.720);
        vec3 zenith = vec3(0.68, 0.94, 1.0);

        vec3 col = mix(nadir, deep, smoothstep(-0.75, 0.02, h));
        col = mix(col, upper, smoothstep(0.02, 0.52, h));
        col = mix(col, zenith, smoothstep(0.56, 0.96, h));

        if (h > 0.15) {
          vec2 p = d.xz / max(h + 0.18, 0.25) * 3.2;
          float n1 = uwFbm(p + vec2(1.7, -2.3));
          float n2 = uwFbm(p * 1.9 - vec2(3.1, 4.4));
          float patch = smoothstep(0.08, 0.58, n1 * 0.65 + n2 * 0.55);
          col += vec3(0.88, 0.98, 1.0) * patch * smoothstep(0.15, 0.72, h) * 1.35;
        }

        float sunGlow = pow(max(dot(d, normalize(vec3(0.12, 0.96, 0.08))), 0.0), 14.0);
        col += vec3(1.15, 1.25, 1.3) * sunGlow * 1.85;

        float horizonBand = exp(-abs(h + 0.05) * 4.5);
        col += vec3(0.06, 0.26, 0.38) * horizonBand * 0.55;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const dome = new THREE.Mesh(domeGeo, domeMat);
  envScene.add(dome);

  const envRT = pmrem.fromScene(envScene, 0.035);
  domeGeo.dispose();
  domeMat.dispose();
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

  const sunLight = new THREE.DirectionalLight('#e4f9ff', 2.8);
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

  // Underwater gradient sky dome (identical sampleUnderwaterBackdrop as fish scattering)
  const skyGeo = new THREE.SphereGeometry(280, 48, 32);
  const skyUniforms = {
    uTime: { value: 0 },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uBlueTint: { value: 0.75 },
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
      ${NOISE_GLSL}
      varying vec3 vWorldDir;
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uBlueTint;

      void main() {
        vec3 dir = normalize(vWorldDir);
        vec3 col = sampleUnderwaterBackdrop(dir, uSunIntensity, uClarity, uBlueTint);

        // Soft organic distant haze shafts (no periodic stripes)
        if (dir.y > -0.18) {
          float azim = atan(dir.x, dir.z);
          float n = uwGradNoise(vec2(azim * 2.4 + dir.y * 1.1, uTime * 0.08));
          float n2 = uwGradNoise(vec2(azim * 5.1 - dir.y * 1.8, -uTime * 0.06 + 5.2));
          float shaft = pow(clamp((n * 0.6 + n2 * 0.4) * 0.5 + 0.5, 0.0, 1.0), 3.2);
          float mask = smoothstep(-0.18, 0.48, dir.y) * (1.0 - smoothstep(0.72, 0.98, dir.y));
          vec3 shaftTint = mix(vec3(0.78, 0.84, 0.88), vec3(0.28, 0.72, 0.86), uBlueTint);
          col += shaftTint * shaft * mask * 0.085 * uSunIntensity;
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  scene.add(skyDome);

  // Organic non-grid ocean surface overhead (Snell's Window)
  const surfaceGeo = new THREE.PlaneGeometry(380, 380, 96, 96);
  surfaceGeo.rotateX(Math.PI / 2);
  const surfaceUniforms = {
    uTime: { value: 0 },
    uSunIntensity: { value: 1.15 },
    uClarity: { value: 0.65 },
    uBlueTint: { value: 0.75 },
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
      ${NOISE_GLSL}
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uBlueTint;
      varying vec2 vUv;
      varying vec3 vWorldPos;

      // Domain-warped rotated FBM + non-axial Gerstner ripples
      float waveHeight(vec2 p, float t) {
        vec2 warp = vec2(
          uwGradNoise(p * 0.42 + vec2(t * 0.16, -t * 0.12)),
          uwGradNoise(p * 0.42 + vec2(-t * 0.13 + 5.7, t * 0.18 - 3.2))
        );
        vec2 q = p + warp * 0.85;

        float h = 0.0;
        h += uwFbm(q * 0.55 + vec2(t * 0.18, t * 0.09)) * 0.78;
        h += sin(dot(q, vec2(1.48, 0.88)) + t * 1.45) * 0.11;
        h += sin(dot(q, vec2(-0.74, 1.62)) + t * 1.78 + 1.9) * 0.085;
        h += sin(dot(q, vec2(0.52, -1.74)) + t * 1.24 + 4.1) * 0.068;
        h += sin(dot(q, vec2(-2.25, -0.92)) + t * 2.25 + 2.7) * 0.042;
        h += uwGradNoise(q * 2.6 - vec2(t * 0.42, -t * 0.35)) * 0.14;

        return h;
      }

      void main() {
        vec2 p = vWorldPos.xz * 0.095;
        float eps = 0.085;
        float hC = waveHeight(p, uTime);
        float hX = waveHeight(p + vec2(eps, 0.0), uTime);
        float hZ = waveHeight(p + vec2(0.0, eps), uTime);

        vec3 N = normalize(vec3((hC - hX) * 2.6, -1.0, (hC - hZ) * 2.6));
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 viewDir = -V;
        vec3 sunDir = normalize(vec3(0.08, 0.96, 0.04));

        // Snell's window critical-angle transition from underneath the water surface
        float cosTheta = clamp(dot(N, V), 0.0, 1.0);
        float snellWindow = smoothstep(0.26, 0.74, cosTheta);

        vec3 R = reflect(viewDir, N);
        float specBroad = pow(max(dot(R, -sunDir), 0.0), 6.0);
        float specSharp = pow(max(dot(R, -sunDir), 0.0), 26.0);

        float crest = smoothstep(-0.18, 0.56, hC);
        float causticNet = pow(clamp(1.0 - abs(uwGradNoise(p * 1.9 + vec2(uTime * 0.25, -uTime * 0.2))), 0.0, 1.0), 4.0);
        float brightCenter = smoothstep(105.0, 10.0, length(vWorldPos.xz));

        vec3 backdrop = sampleUnderwaterBackdrop(viewDir, uSunIntensity, uClarity, uBlueTint);
        vec3 deepWater = mix(vec3(0.18, 0.25, 0.29), vec3(0.04, 0.28, 0.42), uBlueTint);
        vec3 deepTIR = mix(backdrop * 0.92, deepWater, 0.35);
        vec3 refractLow = mix(vec3(0.42, 0.52, 0.56), vec3(0.14, 0.56, 0.72), uBlueTint);
        vec3 skyRefract = mix(refractLow, vec3(0.76, 0.96, 1.0), crest * 0.65 + brightCenter * 0.35);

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
      ${NOISE_GLSL}
      uniform float uTime;
      uniform float uSunIntensity;
      uniform float uClarity;
      uniform float uBlueTint;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      varying float vSeed;

      void main() {
        float edgeFade = sin(vUv.x * 3.14159265);
        edgeFade = pow(clamp(edgeFade, 0.0, 1.0), 2.1);

        float vertFade = smoothstep(0.0, 0.62, vUv.y) * smoothstep(1.0, 0.86, vUv.y);
        float fresnel = pow(abs(dot(normalize(vNormalWorld), normalize(vViewDir))), 1.35);

        // Organic noise streaks synced to gentle overhead motion (zero periodic stripes)
        float n1 = uwGradNoise(vec2(vUv.x * 4.8 + vSeed, uTime * 0.18 + vUv.y * 0.35));
        float n2 = uwGradNoise(vec2(vUv.x * 9.6 - vSeed * 0.7, -uTime * 0.14 + vUv.y * 0.25 + 4.3));
        float organicStreak = smoothstep(-0.55, 0.65, n1 * 0.65 + n2 * 0.45);
        float pulse = 0.84 + 0.16 * uwGradNoise(vec2(vSeed, uTime * 0.28));

        float clarityFactor = mix(0.65, 1.15, uClarity);
        float alpha = edgeFade * vertFade * fresnel * (0.35 + organicStreak * 0.65) * pulse * uOpacity * uSunIntensity * clarityFactor;
        vec3 rayDeep = mix(vec3(0.58, 0.66, 0.70), vec3(0.16, 0.58, 0.74), uBlueTint);
        vec3 rayTop = mix(vec3(0.98, 0.99, 1.0), vec3(0.76, 0.96, 1.0), uBlueTint);
        vec3 col = mix(rayDeep, rayTop, pow(vUv.y, 0.8));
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

  // Marine snow particles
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
  const particleTex = createSoftParticleTexture();
  const particleMat = new THREE.PointsMaterial({
    size: 0.36,
    map: particleTex,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    color: '#9ce4f8',
  });
  const marineSnow = new THREE.Points(particleGeo, particleMat);
  scene.add(marineSnow);

  let currentShadowSize: number = 1024;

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

    fog.density = getFogDensity(clarity);
    fog.color.lerpColors(fogNeutral, fogBlue, blueTint);
    skyUniforms.uClarity.value = clarity;
    surfaceUniforms.uClarity.value = clarity;
    rayUniforms.uClarity.value = clarity;

    skyUniforms.uBlueTint.value = blueTint;
    surfaceUniforms.uBlueTint.value = blueTint;
    rayUniforms.uBlueTint.value = blueTint;

    const sun = envParams.sunlightIntensity;
    sunLight.intensity = 2.4 * sun;
    sunLight.color.lerpColors(sunNeutral, sunBlue, blueTint);
    hemiLight.intensity = 0.72 + sun * 0.42;
    hemiLight.color.lerpColors(hemiSkyNeutral, hemiSkyBlue, blueTint);
    hemiLight.groundColor.lerpColors(hemiGroundNeutral, hemiGroundBlue, blueTint);
    bounceLight.color.lerpColors(bounceNeutral, bounceBlue, blueTint);
    rimLight.color.lerpColors(rimNeutral, rimBlue, blueTint);
    particleMat.color.lerpColors(snowNeutral, snowBlue, blueTint);

    skyUniforms.uSunIntensity.value = sun;
    surfaceUniforms.uSunIntensity.value = sun;
    rayUniforms.uSunIntensity.value = sun;

    renderer.shadowMap.enabled = graphics.shadows;
    sunLight.castShadow = graphics.shadows;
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

    const posAttr = particleGeo.getAttribute(
      'position',
    ) as THREE.BufferAttribute;
    const arr = posAttr.array as Float32Array;
    for (let i = 0; i < particleCount; i++) {
      const idx = i * 3;
      const seed = particleSeeds[i];
      arr[idx] += Math.sin(elapsed * 0.28 + seed) * 0.007;
      arr[idx + 1] -= 0.005 + (i % 5) * 0.001;
      if (arr[idx + 1] < -32) arr[idx + 1] = 40;
    }
    posAttr.needsUpdate = true;

    applySettings(envParams, graphics);
  };

  const dispose = () => {
    scene.environment = null;
    envRT.dispose();

    skyGeo.dispose();
    skyMat.dispose();

    surfaceGeo.dispose();
    surfaceMat.dispose();

    for (const g of rayGeometries) g.dispose();
    rayMat.dispose();

    particleGeo.dispose();
    particleMat.dispose();
    particleTex.dispose();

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
