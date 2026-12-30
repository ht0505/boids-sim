import * as THREE from 'three';
import {
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
} from 'three/webgpu';
import {
  Fn,
  If,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  float,
  instanceIndex,
  inversesqrt,
  max,
  mix,
  normalize,
  normalLocal,
  normalWorld,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  texture,
  uint,
  uniformArray,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { MAX_PREDATORS } from '../../constants/presets';
import {
  createKampachiGeometryAndTextures,
  createSardineGeometriesAndTextures,
} from '../fishGeometry';
import type { FishDetail, FishShading } from '../../types/simulation';
import { BOID_STRIDE, type WebGPUBoidsCompute } from './boidsCompute';
import type { WebGPUOpticsUniforms } from './environmentWebGPU';

export interface WebGPUSardineBundle {
  swarmMesh: THREE.Mesh;
  lowMesh: THREE.Mesh;
  highMesh: THREE.Mesh;
  swarmGeometry: THREE.InstancedBufferGeometry;
  lowGeometry: THREE.InstancedBufferGeometry;
  highGeometry: THREE.InstancedBufferGeometry;
  setDetail: (detail: FishDetail) => void;
  setShading: (shading: FishShading, receiveShadow: boolean) => void;
  setActiveCount: (count: number) => void;
  setReceiveShadow: (enabled: boolean) => void;
  dispose: () => void;
}

function buildCausticsAndRimNode(optics: WebGPUOpticsUniforms) {
  const tintAmt = clamp(optics.uBlueTint, 0.0, 1.0);
  const fishN = normalize(normalWorld);
  const fishV = normalize(cameraPosition.sub(positionWorld));
  const upFacing = clamp(fishN.y.mul(0.58).add(0.42), 0.0, 1.0);
  const surfaceProx = smoothstep(-28.0, 26.0, positionWorld.y);

  const cUv = positionWorld.xz.mul(0.22).add(positionWorld.y.mul(0.04));
  const ca = sin(cUv.x.mul(1.7).add(cUv.y.mul(0.9)).add(optics.uTime.mul(1.15)));
  const cb = cos(cUv.y.mul(1.9).sub(cUv.x.mul(0.8)).sub(optics.uTime.mul(0.92)));
  const cc = sin(cUv.x.mul(0.95).sub(cUv.y.mul(1.45)).add(optics.uTime.mul(1.38)));
  const caustic = pow(
    clamp(ca.mul(cb).add(cc.mul(0.6)).mul(0.5).add(0.35), 0.0, 1.0),
    3.4,
  );
  const causticTint = mix(
    vec3(0.95, 0.98, 1.0),
    vec3(0.46, 0.86, 0.98),
    tintAmt,
  );
  const causticGlow = causticTint
    .mul(caustic)
    .mul(upFacing)
    .mul(surfaceProx)
    .mul(0.22)
    .mul(optics.uSunIntensity);

  const ndv = max(dot(fishN, fishV), 0.0);
  const r = float(1.0).sub(ndv);
  const rim = r.mul(r).mul(r);
  const rimTint = mix(vec3(0.84, 0.9, 0.94), vec3(0.32, 0.76, 0.9), tintAmt);
  const rimGlow = rimTint
    .mul(rim)
    .mul(float(0.11).add(upFacing.mul(0.09)))
    .mul(optics.uSunIntensity);

  return causticGlow
    .add(rimGlow)
    .mul(mix(float(0.48), float(1.0), optics.uBloomMode));
}

function toInstancedGeometry(
  baseGeo: THREE.BufferGeometry,
  initialCount: number,
): THREE.InstancedBufferGeometry {
  const instancedGeo = new THREE.InstancedBufferGeometry();
  instancedGeo.index = baseGeo.index;
  instancedGeo.setAttribute('position', baseGeo.getAttribute('position'));
  instancedGeo.setAttribute('normal', baseGeo.getAttribute('normal'));
  instancedGeo.setAttribute('uv', baseGeo.getAttribute('uv'));
  instancedGeo.instanceCount = initialCount;
  baseGeo.dispose();
  return instancedGeo;
}

/**
 * 100,000-capable WebGPU sardine bundle driven directly by GPU ping-pong storage buffers.
 * Supports 3 mesh tiers (Swarm 52t / Low 148t / High 380t) and 2 shading tiers (PBR / Fast).
 */
export function createWebGPUSardineMesh(
  computeState: WebGPUBoidsCompute,
  optics: WebGPUOpticsUniforms,
): WebGPUSardineBundle {
  const {
    swarmGeometry,
    lowGeometry,
    highGeometry,
    halfLen,
    textures,
    disposeTextures,
  } = createSardineGeometriesAndTextures();

  const swarmGeo = toInstancedGeometry(swarmGeometry, computeState.activeCount);
  const lowGeo = toInstancedGeometry(lowGeometry, computeState.activeCount);
  const highGeo = toInstancedGeometry(highGeometry, computeState.activeCount);

  const uSwimAmp = float(0.34);
  const uTurnAmp = float(0.54);
  const uWaveNum = float(5.0);
  const uHalfLen = float(halfLen);
  const lenTotal = float(Math.max(halfLen * 2, 0.001));

  // Shared optimized GPU vertex node: quadratic swim envelope + inversesqrt normal rotation
  // + precomputed ping-pong quaternion (skips velocity buffer +1 and redundant normalize).
  const swimPositionNode = Fn(() => {
    const base = uint(instanceIndex).mul(uint(BOID_STRIDE));
    const posScale = vec4(0, 0, 0, 1).toVar();
    const instQuat = vec4(0, 0, 0, 1).toVar();
    const st = vec4(0, 1, 0, 1).toVar();

    If(computeState.uReadB.equal(1), () => {
      posScale.assign(computeState.boidNodeB.element(base));
      instQuat.assign(computeState.boidNodeB.element(base.add(uint(2))));
      st.assign(computeState.boidNodeB.element(base.add(uint(3))));
    }).Else(() => {
      posScale.assign(computeState.boidNodeA.element(base));
      instQuat.assign(computeState.boidNodeA.element(base.add(uint(2))));
      st.assign(computeState.boidNodeA.element(base.add(uint(3))));
    });

    const instPos = posScale.xyz;
    const instScale = posScale.w;
    const aPhase = st.x;
    const aSwimAmp = st.y;
    const aTurnBend = st.z;

    const ht = clamp(uHalfLen.sub(positionLocal.z).div(lenTotal), 0.0, 1.0);
    const amp = uSwimAmp.mul(aSwimAmp);
    const bendEnv = ht.mul(ht);
    const dBendDt = ht.mul(2.0);
    const waveArg = aPhase.sub(ht.mul(uWaveNum));

    const swimOff = sin(waveArg).mul(amp).mul(bendEnv);
    const headOff = sin(aPhase)
      .negate()
      .mul(amp)
      .mul(0.075)
      .mul(float(1.0).sub(ht));
    const turnOff = aTurnBend.mul(uTurnAmp).mul(ht).mul(ht);
    const localPos = vec3(
      positionLocal.x.add(swimOff).add(headOff).add(turnOff),
      positionLocal.y,
      positionLocal.z,
    ).mul(instScale);

    // Exact trig identity replaces atan + cos + sin with inversesqrt
    const dWaveDt = amp.mul(
      dBendDt.mul(sin(waveArg)).sub(bendEnv.mul(uWaveNum).mul(cos(waveArg))),
    );
    const dTurnDt = aTurnBend.mul(uTurnAmp).mul(2.0).mul(ht);
    const dxdz = dWaveDt.add(dTurnDt).negate().div(lenTotal);
    const invHyp = inversesqrt(float(1.0).add(dxdz.mul(dxdz)));
    const cYaw = invHyp;
    const sYaw = dxdz.mul(invHyp);
    const bentNormal = vec3(
      normalLocal.x.mul(cYaw).sub(normalLocal.z.mul(sYaw)),
      normalLocal.y,
      normalLocal.x.mul(sYaw).add(normalLocal.z.mul(cYaw)),
    );

    const qv = instQuat.xyz;
    const qw = instQuat.w;
    const tPos = cross(qv, localPos).mul(2.0);
    const rotPos = localPos.add(tPos.mul(qw)).add(cross(qv, tPos));

    const tNorm = cross(qv, bentNormal).mul(2.0);
    const rotNorm = bentNormal.add(tNorm.mul(qw)).add(cross(qv, tNorm));
    normalLocal.assign(rotNorm);

    return instPos.add(rotPos);
  })();

  // PBR shading material (4 textures + PMREM IBL + shadows)
  const pbrMaterial = new MeshStandardNodeMaterial();
  pbrMaterial.map = textures.map;
  pbrMaterial.roughnessMap = textures.roughnessMap;
  pbrMaterial.metalnessMap = textures.metalnessMap;
  pbrMaterial.normalMap = textures.normalMap;
  pbrMaterial.normalScale = new THREE.Vector2(0.28, 0.28);
  pbrMaterial.metalness = 1.0;
  pbrMaterial.roughness = 1.0;
  pbrMaterial.envMapIntensity = 1.12;
  pbrMaterial.fog = true;
  pbrMaterial.positionNode = swimPositionNode;
  pbrMaterial.emissiveNode = buildCausticsAndRimNode(optics);

  // Fast analytical metallic shading material (1 texture only, zero normalMap/IBL/shadow lookup!)
  const fastMaterial = new MeshBasicNodeMaterial();
  fastMaterial.fog = true;
  fastMaterial.positionNode = swimPositionNode;
  {
    const tintAmt = clamp(optics.uBlueTint, 0.0, 1.0);
    const bm = clamp(optics.uBloomMode, 0.0, 1.0);
    const albedo = texture(textures.map, uv()).rgb;
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const sunDir = normalize(vec3(0.22, 0.92, 0.3));

    const ndl = max(dot(N, sunDir), 0.0);
    const H = normalize(sunDir.add(V));
    const spec = pow(max(dot(N, H), 0.0), 22.0);
    const hemiMix = N.y.mul(0.5).add(0.5);

    const hemiDark = mix(
      mix(vec3(0.012, 0.022, 0.032), vec3(0.004, 0.02, 0.042), tintAmt),
      mix(vec3(0.1, 0.14, 0.18), vec3(0.03, 0.13, 0.22), tintAmt),
      bm,
    );
    const hemiLight = mix(
      mix(vec3(0.52, 0.58, 0.64), vec3(0.18, 0.54, 0.72), tintAmt),
      mix(vec3(0.76, 0.8, 0.84), vec3(0.46, 0.78, 0.9), tintAmt),
      bm,
    );
    const hemi = mix(hemiDark, hemiLight, hemiMix);
    const sunCol = mix(
      vec3(1.0, 0.98, 0.95),
      vec3(0.82, 0.96, 1.0),
      tintAmt,
    );

    const lit = albedo
      .mul(
        hemi
          .mul(float(0.48).add(optics.uSunIntensity.mul(0.22)))
          .add(sunCol.mul(ndl).mul(0.72).mul(optics.uSunIntensity)),
      )
      .add(
        mix(vec3(0.95, 0.98, 1.0), vec3(0.72, 0.94, 1.0), tintAmt)
          .mul(spec)
          .mul(mix(float(0.52), float(0.72), bm))
          .mul(optics.uSunIntensity),
      );

    const ndv = max(dot(N, V), 0.0);
    const r = float(1.0).sub(ndv);
    const rim = r.mul(r).mul(r);
    const rimTint = mix(vec3(0.84, 0.9, 0.94), vec3(0.32, 0.76, 0.9), tintAmt);
    const rimCol = rimTint
      .mul(rim)
      .mul(float(0.12).add(hemiMix.mul(0.08)))
      .mul(optics.uSunIntensity)
      .mul(mix(float(0.55), float(1.0), bm));

    fastMaterial.colorNode = lit.add(rimCol);
  }

  const swarmMesh = new THREE.Mesh(swarmGeo, pbrMaterial);
  swarmMesh.frustumCulled = false;
  swarmMesh.castShadow = false;
  swarmMesh.receiveShadow = false;

  const lowMesh = new THREE.Mesh(lowGeo, pbrMaterial);
  lowMesh.frustumCulled = false;
  lowMesh.castShadow = false;
  lowMesh.receiveShadow = false;

  const highMesh = new THREE.Mesh(highGeo, pbrMaterial);
  highMesh.frustumCulled = false;
  highMesh.castShadow = false;
  highMesh.receiveShadow = false;

  const allMeshes: THREE.Mesh[] = [swarmMesh, lowMesh, highMesh];

  return {
    swarmMesh,
    lowMesh,
    highMesh,
    swarmGeometry: swarmGeo,
    lowGeometry: lowGeo,
    highGeometry: highGeo,
    setDetail: (detail: FishDetail) => {
      swarmMesh.visible = detail === 'swarm';
      lowMesh.visible = detail === 'low';
      highMesh.visible = detail === 'high';
    },
    setShading: (shading: FishShading, receiveShadow: boolean) => {
      const mat = shading === 'fast' ? fastMaterial : pbrMaterial;
      const allowShadow = shading === 'pbr' && receiveShadow;
      for (const m of allMeshes) {
        if (m.material !== mat) {
          m.material = mat;
        }
        m.receiveShadow = allowShadow;
      }
    },
    setActiveCount: (count: number) => {
      swarmGeo.instanceCount = count;
      lowGeo.instanceCount = count;
      highGeo.instanceCount = count;
    },
    setReceiveShadow: (enabled: boolean) => {
      for (const m of allMeshes) {
        m.receiveShadow = enabled;
      }
    },
    dispose: () => {
      swarmGeo.dispose();
      lowGeo.dispose();
      highGeo.dispose();
      pbrMaterial.dispose();
      fastMaterial.dispose();
      disposeTextures();
    },
  };
}

/**
 * High-detail hero Kampachi predator mesh for WebGPURenderer (keeps 40×28, 3D eye domes & physical coat).
 * Uses InstancedBufferGeometry + fixed-size MAX_PREDATORS uniformArrays to avoid Three.js r174's
 * InstancedMeshNode UBO-size-1 clamp bug when predator count starts at 1 and later grows.
 */
export function createWebGPUKampachiMesh(
  optics: WebGPUOpticsUniforms,
  predators: WebGPUBoidsCompute['predators'],
): {
  mesh: THREE.Mesh;
  geometry: THREE.InstancedBufferGeometry;
  setActiveCount: (count: number) => void;
  setPredatorPose: (
    index: number,
    pos: THREE.Vector3,
    quat: THREE.Quaternion,
    scale: number,
    swimPhase: number,
    swimAmp: number,
    turnBend: number,
  ) => void;
  dispose: () => void;
} {
  const { geometry: baseGeo, halfLen, textures, disposeTextures } =
    createKampachiGeometryAndTextures();

  const geometry = toInstancedGeometry(baseGeo, Math.max(predators.count, 0));

  const predPosScaleUniforms = Array.from(
    { length: MAX_PREDATORS },
    () => new THREE.Vector4(0, 0, 0, 1),
  );
  const predQuatUniforms = Array.from(
    { length: MAX_PREDATORS },
    () => new THREE.Vector4(0, 0, 0, 1),
  );
  const predSwimUniforms = Array.from(
    { length: MAX_PREDATORS },
    () => new THREE.Vector4(0, 1, 0, 0),
  );

  const predPosScaleArray = uniformArray(predPosScaleUniforms);
  const predQuatArray = uniformArray(predQuatUniforms);
  const predSwimArray = uniformArray(predSwimUniforms);

  const material = new MeshPhysicalNodeMaterial();
  material.map = textures.map;
  material.roughnessMap = textures.roughnessMap;
  material.metalnessMap = textures.metalnessMap;
  material.normalMap = textures.normalMap;
  material.normalScale = new THREE.Vector2(0.34, 0.34);
  material.metalness = 1.0;
  material.roughness = 1.0;
  material.clearcoat = 0.28;
  material.clearcoatRoughness = 0.26;
  material.iridescence = 0.22;
  material.iridescenceIOR = 1.36;
  material.iridescenceThicknessRange = [200, 380];
  material.envMapIntensity = 0.98;
  material.fog = true;

  const uSwimAmp = float(0.48);
  const uTurnAmp = float(0.725);
  const uWaveNum = float(4.1);
  const uHalfLen = float(halfLen);
  const lenTotal = float(Math.max(halfLen * 2, 0.001));

  // Local swim wave & analytical normal bend run BEFORE scale, quaternion orientation & translation
  material.positionNode = Fn(() => {
    const posScale = predPosScaleArray.element(instanceIndex);
    const instQuat = predQuatArray.element(instanceIndex);
    const swim = predSwimArray.element(instanceIndex);

    const aPhase = swim.x;
    const aSwimAmp = swim.y;
    const aTurnBend = swim.z;

    const ht = clamp(uHalfLen.sub(positionLocal.z).div(lenTotal), 0.0, 1.0);
    const amp = uSwimAmp.mul(aSwimAmp);
    const bendEnv = ht.mul(ht);
    const dBendDt = ht.mul(2.0);
    const waveArg = aPhase.sub(ht.mul(uWaveNum));

    const dWaveDt = amp.mul(
      dBendDt.mul(sin(waveArg)).sub(bendEnv.mul(uWaveNum).mul(cos(waveArg))),
    );
    const dTurnDt = aTurnBend.mul(uTurnAmp).mul(2.0).mul(ht);
    const dxdz = dWaveDt.add(dTurnDt).negate().div(lenTotal);
    const invHyp = inversesqrt(float(1.0).add(dxdz.mul(dxdz)));
    const cYaw = invHyp;
    const sYaw = dxdz.mul(invHyp);
    const bentNormal = vec3(
      normalLocal.x.mul(cYaw).sub(normalLocal.z.mul(sYaw)),
      normalLocal.y,
      normalLocal.x.mul(sYaw).add(normalLocal.z.mul(cYaw)),
    );

    const swimOff = sin(waveArg).mul(amp).mul(bendEnv);
    const headOff = sin(aPhase)
      .negate()
      .mul(amp)
      .mul(0.075)
      .mul(float(1.0).sub(ht));
    const turnOff = aTurnBend.mul(uTurnAmp).mul(ht).mul(ht);
    const localPos = vec3(
      positionLocal.x.add(swimOff).add(headOff).add(turnOff),
      positionLocal.y,
      positionLocal.z,
    ).mul(posScale.w);

    const qv = instQuat.xyz;
    const qw = instQuat.w;
    const tPos = cross(qv, localPos).mul(2.0);
    const rotPos = localPos.add(tPos.mul(qw)).add(cross(qv, tPos));

    const tNorm = cross(qv, bentNormal).mul(2.0);
    const rotNorm = bentNormal.add(tNorm.mul(qw)).add(cross(qv, tNorm));
    normalLocal.assign(rotNorm);

    return posScale.xyz.add(rotPos);
  })();

  material.emissiveNode = buildCausticsAndRimNode(optics);

  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;

  return {
    mesh,
    geometry,
    setActiveCount: (count: number) => {
      geometry.instanceCount = count;
      mesh.visible = count > 0;
    },
    setPredatorPose: (
      index: number,
      pos: THREE.Vector3,
      quat: THREE.Quaternion,
      scale: number,
      swimPhase: number,
      swimAmp: number,
      turnBend: number,
    ) => {
      predPosScaleUniforms[index].set(pos.x, pos.y, pos.z, scale);
      predQuatUniforms[index].set(quat.x, quat.y, quat.z, quat.w);
      predSwimUniforms[index].set(swimPhase, swimAmp, turnBend, 0);
    },
    dispose: () => {
      geometry.dispose();
      material.dispose();
      disposeTextures();
    },
  };
}
