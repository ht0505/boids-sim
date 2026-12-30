import * as THREE from 'three';
import {
  MeshBasicNodeMaterial,
  SpriteNodeMaterial,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  abs,
  atan,
  cameraPosition,
  clamp,
  cos,
  dot,
  exp,
  float,
  fract,
  instancedBufferAttribute,
  length,
  max,
  mix,
  mod,
  normalize,
  normalWorld,
  output,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  sRGBTransferEOTF,
  sin,
  smoothstep,
  sqrt,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type {
  EnvironmentParams,
  GodRayQuality,
  GraphicsSettings,
} from '../../types/simulation';
import {
  createTileableWaveTexture,
  createUnderwaterEnvTexture,
  getFogDensity,
} from '../environment';
import {
  applyUnderwaterScatteringTSL,
  sampleUnderwaterBackdropTSL,
} from './opticsTSL';

export interface WebGPUOpticsUniforms {
  uTime: ReturnType<typeof uniform<number>>;
  uSunIntensity: ReturnType<typeof uniform<number>>;
  uClarity: ReturnType<typeof uniform<number>>;
  uFogDensity: ReturnType<typeof uniform<number>>;
  uBlueTint: ReturnType<typeof uniform<number>>;
  uBloomMode: ReturnType<typeof uniform<number>>;
}

export interface UnderwaterEnvironmentWebGPU {
  opticsUniforms: WebGPUOpticsUniforms;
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

export function createUnderwaterEnvironmentWebGPU(
  scene: THREE.Scene,
  renderer: WebGPURenderer,
): UnderwaterEnvironmentWebGPU {
  scene.background = new THREE.Color('#031b30');

  const envTex = createUnderwaterEnvTexture(512, 256);
  scene.environment = envTex;

  const waveTex = createTileableWaveTexture(256);

  const opticsUniforms: WebGPUOpticsUniforms = {
    uTime: uniform(0),
    uSunIntensity: uniform(1.15),
    uClarity: uniform(0.65),
    uFogDensity: uniform(getFogDensity(0.65)),
    uBlueTint: uniform(0.75),
    uBloomMode: uniform(0),
  };

  const bm = opticsUniforms.uBloomMode;

  // Beer-Lambert fogNode matching WebGL2 (direct Linear when Bloom OFF, exact EffectComposer values when Bloom ON)
  const wbLinear = mix(
    vec3(1.55, 1.12, 0.68),
    vec3(1.0, 1.0, 1.0),
    clamp(opticsUniforms.uBlueTint, 0.0, 1.0),
  );
  const wbBloom = mix(
    vec3(1.26, 1.06, 0.82),
    vec3(1.0, 1.0, 1.0),
    clamp(opticsUniforms.uBlueTint, 0.0, 1.0),
  );
  const wb = mix(wbLinear, wbBloom, bm);
  const scattered = applyUnderwaterScatteringTSL(
    output.rgb.mul(wb),
    positionWorld,
    cameraPosition,
    opticsUniforms.uFogDensity,
    opticsUniforms.uSunIntensity,
    opticsUniforms.uClarity,
    opticsUniforms.uBlueTint,
    bm,
  );
  (scene as THREE.Scene & { fogNode?: unknown }).fogNode = vec4(
    scattered,
    output.a,
  );

  // Lights matched to WebGL2 environment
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

  const bounceLight = new THREE.DirectionalLight('#2c8cb5', 0.65);
  bounceLight.position.set(-22, -18, 28);
  scene.add(bounceLight);

  const rimLight = new THREE.DirectionalLight('#5dc2e2', 0.85);
  rimLight.position.set(-18, 22, -34);
  scene.add(rimLight);

  // Underwater gradient sky dome (TSL) — renderOrder = 1000 enables hardware Early-Z rejection
  const skyGeo = new THREE.SphereGeometry(280, 24, 16);
  const skyMat = new MeshBasicNodeMaterial();
  skyMat.side = THREE.BackSide;
  skyMat.depthWrite = false;
  skyMat.fog = false;
  {
    const dir = normalize(positionLocal);
    const baseCol = sampleUnderwaterBackdropTSL(
      dir,
      opticsUniforms.uSunIntensity,
      opticsUniforms.uClarity,
      opticsUniforms.uBlueTint,
      bm,
    );
    const azim = atan(dir.x, dir.z);
    const n1 = texture(
      waveTex,
      vec2(
        azim.mul(0.28).add(dir.y.mul(0.14)),
        opticsUniforms.uTime.mul(0.012),
      ),
    ).b;
    const shaft = pow(clamp(n1, 0.0, 1.0), 2.4);
    const mask = smoothstep(-0.18, 0.48, dir.y).mul(
      float(1.0).sub(smoothstep(0.72, 0.98, dir.y)),
    );
    const shaftTintLinear = mix(
      vec3(0.55, 0.65, 0.72),
      vec3(0.08, 0.44, 0.64),
      opticsUniforms.uBlueTint,
    );
    const shaftTintBloom = mix(
      vec3(0.78, 0.84, 0.88),
      vec3(0.28, 0.72, 0.86),
      opticsUniforms.uBlueTint,
    );
    skyMat.colorNode = baseCol.add(
      mix(shaftTintLinear.mul(0.032), shaftTintBloom.mul(0.09), bm)
        .mul(shaft)
        .mul(mask)
        .mul(opticsUniforms.uSunIntensity),
    );
  }
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  skyDome.renderOrder = 1000;
  scene.add(skyDome);

  // Organic non-grid ocean surface overhead (Snell's Window) — 3 texture lookups
  const surfaceGeo = new THREE.PlaneGeometry(380, 380, 32, 32);
  surfaceGeo.rotateX(Math.PI / 2);
  const surfaceMat = new MeshBasicNodeMaterial();
  surfaceMat.transparent = true;
  surfaceMat.depthWrite = false;
  surfaceMat.side = THREE.DoubleSide;
  surfaceMat.fog = false;
  {
    const xz = positionLocal.xz;
    const t = opticsUniforms.uTime;
    const h = sin(dot(xz, vec2(0.086, 0.051)).add(t.mul(1.05)))
      .mul(0.72)
      .add(sin(dot(xz, vec2(-0.042, 0.091)).add(t.mul(1.32)).add(1.4)).mul(0.54))
      .add(sin(dot(xz, vec2(0.029, -0.096)).add(t.mul(0.88)).add(3.1)).mul(0.42))
      .add(sin(dot(xz, vec2(-0.143, -0.057)).add(t.mul(1.72)).add(2.2)).mul(0.24))
      .add(sin(dot(xz, vec2(0.118, -0.142)).add(t.mul(1.95)).add(0.7)).mul(0.18));
    surfaceMat.positionNode = positionLocal.add(vec3(float(0), h, float(0)));

    const baseUv = positionWorld.xz.mul(0.011);
    const uv1 = vec2(
      baseUv.x.mul(0.7986).sub(baseUv.y.mul(0.6018)),
      baseUv.x.mul(0.6018).add(baseUv.y.mul(0.7986)),
    )
      .mul(1.63)
      .add(vec2(t.mul(-0.022), t.mul(0.016)));
    const uv2 = vec2(
      baseUv.x.mul(0.8746).add(baseUv.y.mul(0.4848)),
      baseUv.x.mul(-0.4848).add(baseUv.y.mul(0.8746)),
    )
      .mul(2.71)
      .add(vec2(t.mul(0.028), t.mul(0.024)));

    const w0 = texture(waveTex, baseUv.add(vec2(t.mul(0.018), t.mul(-0.012))));
    const w1 = texture(waveTex, uv1);
    const w2 = texture(waveTex, uv2);

    const slope = w0.rg
      .mul(2.0)
      .sub(1.0)
      .mul(0.52)
      .add(w1.rg.mul(2.0).sub(1.0).mul(0.34))
      .add(w2.rg.mul(2.0).sub(1.0).mul(0.22));
    const crest = w0.b.mul(0.5).add(w1.b.mul(0.32)).add(w2.b.mul(0.18));
    const causticNet = pow(
      clamp(w0.a.mul(0.42).add(w1.a.mul(0.36)).add(w2.a.mul(0.22)), 0.0, 1.0),
      1.6,
    );

    const N = normalize(vec3(slope.x.mul(1.45), float(-1.0), slope.y.mul(1.45)));
    const V = normalize(cameraPosition.sub(positionWorld));
    const viewDir = V.negate();
    const sunDir = normalize(vec3(0.08, 0.96, 0.04));

    const cosTheta = clamp(dot(N, V), 0.0, 1.0);
    const snellWindow = smoothstep(0.26, 0.74, cosTheta);

    const R = reflect(viewDir, N);
    const specBroad = pow(max(dot(R, sunDir.negate()), 0.0), 6.0);
    const specSharp = pow(max(dot(R, sunDir.negate()), 0.0), 26.0);
    const brightCenter = smoothstep(105.0, 10.0, length(positionWorld.xz));

    const backdrop = sampleUnderwaterBackdropTSL(
      viewDir,
      opticsUniforms.uSunIntensity,
      opticsUniforms.uClarity,
      opticsUniforms.uBlueTint,
      bm,
    );
    const deepWater = mix(
      mix(
        vec3(0.04, 0.06, 0.074),
        vec3(0.018, 0.07, 0.129),
        opticsUniforms.uBlueTint,
      ),
      mix(
        vec3(0.18, 0.25, 0.29),
        vec3(0.04, 0.28, 0.42),
        opticsUniforms.uBlueTint,
      ),
      bm,
    );
    const deepTIR = mix(backdrop.mul(0.92), deepWater, 0.35);
    const refractLow = mix(
      mix(
        vec3(0.116, 0.173, 0.202),
        vec3(0.026, 0.2, 0.372),
        opticsUniforms.uBlueTint,
      ),
      mix(
        vec3(0.42, 0.52, 0.56),
        vec3(0.14, 0.56, 0.72),
        opticsUniforms.uBlueTint,
      ),
      bm,
    );
    const refractHigh = mix(
      vec3(0.46, 0.74, 0.86),
      vec3(0.76, 0.96, 1.0),
      bm,
    );
    const skyRefract = mix(
      refractLow,
      refractHigh,
      smoothstep(0.22, 0.82, crest).mul(0.65).add(brightCenter.mul(0.35)),
    );

    const causticTint = mix(
      vec3(0.62, 0.78, 0.86),
      vec3(0.92, 0.99, 1.0),
      bm,
    );
    const causticAmt = mix(
      causticNet.mul(0.32).add(specBroad.mul(0.36)),
      causticNet.mul(0.45).add(specBroad.mul(0.48)),
      bm,
    );
    const specTint = mix(
      vec3(0.95, 1.08, 1.16),
      vec3(1.1, 1.15, 1.18),
      bm,
    );
    const sunMul = mix(
      mix(float(0.62), float(1.16), opticsUniforms.uSunIntensity.mul(0.75)),
      mix(float(0.65), float(1.18), opticsUniforms.uSunIntensity.mul(0.75)),
      bm,
    );

    const col = mix(deepTIR, skyRefract, snellWindow)
      .add(
        causticTint
          .mul(causticAmt)
          .mul(snellWindow)
          .mul(float(0.45).add(brightCenter.mul(0.65))),
      )
      .add(
        specTint
          .mul(specSharp)
          .mul(float(0.55).add(brightCenter.mul(0.75))),
      )
      .mul(sunMul);

    const distFromCenter = length(uv().sub(0.5).mul(2.0));
    const edgeFade = smoothstep(0.98, 0.16, distFromCenter);
    const dist = length(positionWorld.sub(cameraPosition));
    const clarityFade = mix(
      float(0.72),
      float(1.0),
      opticsUniforms.uClarity,
    ).mul(exp(dist.mul(-0.0022)));
    surfaceMat.colorNode = col;
    surfaceMat.opacityNode = edgeFade
      .mul(clarityFade)
      .mul(float(0.24).add(snellWindow.mul(0.64)));
  }
  const waterSurface = new THREE.Mesh(surfaceGeo, surfaceMat);
  waterSurface.position.set(0, 42, 0);
  scene.add(waterSurface);

  // Volumetric god rays (TSL + pre-baked noise texture)
  const rayGroup = new THREE.Group();
  scene.add(rayGroup);
  const rayOpacity = uniform(0.098);
  const rayMat = new MeshBasicNodeMaterial();
  rayMat.transparent = true;
  rayMat.depthWrite = false;
  rayMat.blending = THREE.AdditiveBlending;
  rayMat.side = THREE.DoubleSide;
  rayMat.fog = false;
  {
    const vUv = uv();
    const e = clamp(sin(vUv.x.mul(Math.PI)), 0.0, 1.0);
    const edgeFade = e.mul(e);
    const vertFade = smoothstep(0.0, 0.62, vUv.y).mul(
      smoothstep(1.0, 0.86, vUv.y),
    );
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndv = abs(dot(normalize(normalWorld), viewDir));
    const fresnel = ndv.mul(sqrt(ndv));

    const seed = positionWorld.x.mul(0.037).add(positionWorld.z.mul(0.053));
    const n1 = texture(
      waveTex,
      vec2(
        vUv.x.mul(0.42).add(seed),
        opticsUniforms.uTime.mul(0.018).add(vUv.y.mul(0.08)),
      ),
    ).b;
    const n2 = texture(
      waveTex,
      vec2(
        vUv.x.mul(0.86).sub(seed.mul(0.7)),
        opticsUniforms.uTime.mul(-0.014).add(vUv.y.mul(0.06)).add(0.37),
      ),
    ).b;
    const streak = smoothstep(0.22, 0.82, n1.mul(0.62).add(n2.mul(0.38)));
    const pulse = float(0.84).add(n1.mul(0.16));

    const clarityFactor = mix(float(0.65), float(1.15), opticsUniforms.uClarity);
    const rayDeep = mix(
      vec3(0.58, 0.66, 0.7),
      vec3(0.16, 0.58, 0.74),
      opticsUniforms.uBlueTint,
    );
    const rayTop = mix(
      vec3(0.98, 0.99, 1.0),
      vec3(0.76, 0.96, 1.0),
      opticsUniforms.uBlueTint,
    );
    const rayCol = mix(rayDeep, rayTop, vUv.y);
    rayMat.colorNode = mix(sRGBTransferEOTF(rayCol).mul(0.62), rayCol, bm);
    rayMat.opacityNode = edgeFade
      .mul(vertFade)
      .mul(fresnel)
      .mul(float(0.35).add(streak.mul(0.65)))
      .mul(pulse)
      .mul(rayOpacity)
      .mul(opticsUniforms.uSunIntensity)
      .mul(clarityFactor);
  }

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
    rayOpacity.value =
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

  // GPU Marine Snow (SpriteNodeMaterial + uv() — 100% WGSL compatible, zero GLSL gl_PointCoord!)
  const particleCount = 650;
  const snowData = new Float32Array(particleCount * 4);
  for (let i = 0; i < particleCount; i++) {
    const i4 = i * 4;
    snowData[i4] = (Math.random() - 0.5) * 130;
    snowData[i4 + 1] = Math.random() * 72 - 32;
    snowData[i4 + 2] = (Math.random() - 0.5) * 120;
    snowData[i4 + 3] = Math.random() * Math.PI * 2;
  }

  const snowAttr = new THREE.InstancedBufferAttribute(snowData, 4);
  const snowColor = uniform(new THREE.Color('#9ce4f8'));
  const particleMat = new SpriteNodeMaterial();
  particleMat.transparent = true;
  particleMat.depthWrite = false;
  particleMat.blending = THREE.AdditiveBlending;
  particleMat.fog = false;
  {
    const pData = instancedBufferAttribute(snowAttr);
    const aSeed = pData.w;
    const t = opticsUniforms.uTime;
    const px = pData.x.add(sin(t.mul(0.28).add(aSeed)).mul(1.4));
    const pz = pData.z.add(cos(t.mul(0.21).add(aSeed.mul(1.3))).mul(0.9));
    const speed = float(0.42).add(fract(aSeed.mul(0.618)).mul(0.35));
    const py = mod(pData.y.sub(t.mul(speed)).add(32.0), 72.0).sub(32.0);
    particleMat.positionNode = vec3(px, py, pz);
    particleMat.scaleNode = float(0.28);
    particleMat.colorNode = snowColor;
    const d = length(uv().sub(0.5)).mul(2.0);
    const s = max(float(1.0).sub(d), 0.0);
    const soft = s.mul(s);
    const viewDist = length(positionWorld.sub(cameraPosition));
    const fogFade = exp(
      viewDist.mul(opticsUniforms.uFogDensity).mul(-1.15),
    );
    particleMat.opacityNode = soft
      .mul(mix(float(0.24), float(0.36), bm))
      .mul(fogFade);
  }
  const marineSnow = new THREE.Sprite(particleMat) as THREE.Sprite & {
    count: number;
  };
  marineSnow.count = particleCount;
  marineSnow.frustumCulled = false;
  scene.add(marineSnow);

  let currentShadowSize = 1024;
  let lastClarity = -1;
  let lastSun = -1;
  let lastBlueTint = -1;
  let lastShadows: boolean | null = null;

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

  const applySettings = (
    envParams: EnvironmentParams,
    graphics: GraphicsSettings,
  ) => {
    const clarity = THREE.MathUtils.clamp(envParams.waterClarity, 0, 1);
    const blueTint = THREE.MathUtils.clamp(envParams.blueTint, 0, 1);
    const sun = envParams.sunlightIntensity;

    opticsUniforms.uBloomMode.value = graphics.bloom ? 1 : 0;

    if (Math.abs(clarity - lastClarity) > 0.0005) {
      lastClarity = clarity;
      opticsUniforms.uClarity.value = clarity;
      opticsUniforms.uFogDensity.value = getFogDensity(clarity);
    }

    if (Math.abs(blueTint - lastBlueTint) > 0.0005) {
      lastBlueTint = blueTint;
      opticsUniforms.uBlueTint.value = blueTint;
      sunLight.color.lerpColors(sunNeutral, sunBlue, blueTint);
      hemiLight.color.lerpColors(hemiSkyNeutral, hemiSkyBlue, blueTint);
      hemiLight.groundColor.lerpColors(hemiGroundNeutral, hemiGroundBlue, blueTint);
      bounceLight.color.lerpColors(bounceNeutral, bounceBlue, blueTint);
      rimLight.color.lerpColors(rimNeutral, rimBlue, blueTint);
      snowColor.value.lerpColors(snowNeutral, snowBlue, blueTint);
    }

    if (Math.abs(sun - lastSun) > 0.0005) {
      lastSun = sun;
      sunLight.intensity = 2.4 * sun;
      hemiLight.intensity = 0.72 + sun * 0.42;
      opticsUniforms.uSunIntensity.value = sun;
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
    opticsUniforms.uTime.value = elapsed;
    applySettings(envParams, graphics);
  };

  const dispose = () => {
    scene.environment = null;
    (scene as THREE.Scene & { fogNode?: unknown }).fogNode = null;
    envTex.dispose();
    waveTex.dispose();
    skyGeo.dispose();
    skyMat.dispose();
    surfaceGeo.dispose();
    surfaceMat.dispose();
    for (const g of rayGeometries) g.dispose();
    rayMat.dispose();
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

  return { opticsUniforms, update, applySettings, dispose };
}
