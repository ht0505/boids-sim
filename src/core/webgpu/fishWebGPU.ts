import * as THREE from 'three';
import {
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
} from 'three/webgpu';
import {
  Fn,
  atan,
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  float,
  instanceIndex,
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
  uint,
  vec3,
} from 'three/tsl';
import { MAX_PREDATORS } from '../../constants/presets';
import {
  createKampachiGeometryAndTextures,
  createSardineGeometriesAndTextures,
} from '../fishGeometry';
import type { FishDetail } from '../../types/simulation';
import { BOID_STRIDE, type WebGPUBoidsCompute } from './boidsCompute';
import type { WebGPUOpticsUniforms } from './environmentWebGPU';

export interface WebGPUFishBundle {
  mesh: THREE.Mesh;
  dispose: () => void;
}

export interface WebGPUSardineBundle {
  lowMesh: THREE.Mesh;
  highMesh: THREE.Mesh;
  lowGeometry: THREE.InstancedBufferGeometry;
  highGeometry: THREE.InstancedBufferGeometry;
  setDetail: (detail: FishDetail) => void;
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

  const rim = pow(float(1.0).sub(max(dot(fishN, fishV), 0.0)), 3.4);
  const rimTint = mix(vec3(0.84, 0.9, 0.94), vec3(0.32, 0.76, 0.9), tintAmt);
  const rimGlow = rimTint
    .mul(rim)
    .mul(float(0.11).add(upFacing.mul(0.09)))
    .mul(optics.uSunIntensity);

  return causticGlow.add(rimGlow).mul(0.55);
}

/**
 * 100,000-capable WebGPU sardine InstancedBufferGeometry driven directly by GPU storage buffers.
 * Zero CPU matrix updates or per-frame uploads!
 */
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

export function createWebGPUSardineMesh(
  computeState: WebGPUBoidsCompute,
  optics: WebGPUOpticsUniforms,
): WebGPUSardineBundle {
  const { lowGeometry, highGeometry, halfLen, textures, disposeTextures } =
    createSardineGeometriesAndTextures();

  const lowGeo = toInstancedGeometry(lowGeometry, computeState.activeCount);
  const highGeo = toInstancedGeometry(highGeometry, computeState.activeCount);

  const material = new MeshStandardNodeMaterial();
  material.map = textures.map;
  material.roughnessMap = textures.roughnessMap;
  material.metalnessMap = textures.metalnessMap;
  material.normalMap = textures.normalMap;
  material.normalScale = new THREE.Vector2(0.28, 0.28);
  material.metalness = 1.0;
  material.roughness = 1.0;
  material.envMapIntensity = 1.12;
  material.fog = true;

  const uSwimAmp = float(0.34);
  const uTurnAmp = float(0.54);
  const uWaveNum = float(5.0);
  const uHalfLen = float(halfLen);
  const lenTotal = float(Math.max(halfLen * 2, 0.001));

  // Transform vertex AND rotate normal entirely on GPU from interleaved boid storage buffer
  material.positionNode = Fn(() => {
    const base = uint(instanceIndex).mul(uint(BOID_STRIDE));
    const posScale = computeState.boidDataNode.element(base);
    const velBank = computeState.boidDataNode.element(base.add(uint(1)));
    const st = computeState.boidDataNode.element(base.add(uint(2)));

    const instPos = posScale.xyz;
    const instScale = posScale.w;
    const instVel = velBank.xyz;
    const instBank = velBank.w;
    const aPhase = st.x;
    const aSwimAmp = st.y;
    const aTurnBend = st.z;

    const ht = clamp(uHalfLen.sub(positionLocal.z).div(lenTotal), 0.0, 1.0);
    const amp = uSwimAmp.mul(aSwimAmp);
    const bendEnv = pow(ht, 1.65);
    const dBendDt = float(1.65).mul(pow(max(ht, 0.0001), 0.65));
    const waveArg = aPhase.sub(ht.mul(uWaveNum));

    const swimOff = sin(waveArg).mul(amp).mul(bendEnv);
    const headOff = sin(aPhase).negate().mul(amp).mul(0.075).mul(float(1.0).sub(ht));
    const turnOff = aTurnBend.mul(uTurnAmp).mul(ht).mul(ht);
    const localPos = vec3(
      positionLocal.x.add(swimOff).add(headOff).add(turnOff),
      positionLocal.y,
      positionLocal.z,
    ).mul(instScale);

    // Analytical slope rotates local normal before orienting to velocity basis
    const dWaveDt = amp.mul(
      dBendDt.mul(sin(waveArg)).sub(bendEnv.mul(uWaveNum).mul(cos(waveArg))),
    );
    const dTurnDt = aTurnBend.mul(uTurnAmp).mul(2.0).mul(ht);
    const yawAngle = atan(dWaveDt.add(dTurnDt).negate().div(lenTotal));
    const cYaw = cos(yawAngle);
    const sYaw = sin(yawAngle);
    const bentNormal = normalize(
      vec3(
        normalLocal.x.mul(cYaw).sub(normalLocal.z.mul(sYaw)),
        normalLocal.y,
        normalLocal.x.mul(sYaw).add(normalLocal.z.mul(cYaw)),
      ),
    );

    // Orthonormal basis: +Z along velocity, with banking roll around forward axis
    const forward = normalize(instVel.add(vec3(0.0001, 0, 0.0001)));
    const worldUp = vec3(0, 1, 0);
    const right0 = normalize(cross(worldUp, forward));
    const up0 = cross(forward, right0);

    const cB = cos(instBank);
    const sB = sin(instBank);
    const right = right0.mul(cB).add(up0.mul(sB));
    const up = up0.mul(cB).sub(right0.mul(sB));

    normalLocal.assign(
      normalize(
        right
          .mul(bentNormal.x)
          .add(up.mul(bentNormal.y))
          .add(forward.mul(bentNormal.z)),
      ),
    );

    return instPos
      .add(right.mul(localPos.x))
      .add(up.mul(localPos.y))
      .add(forward.mul(localPos.z));
  })();

  material.emissiveNode = buildCausticsAndRimNode(optics);

  const lowMesh = new THREE.Mesh(lowGeo, material);
  lowMesh.frustumCulled = false;
  lowMesh.castShadow = false;
  lowMesh.receiveShadow = false;

  const highMesh = new THREE.Mesh(highGeo, material);
  highMesh.frustumCulled = false;
  highMesh.castShadow = false;
  highMesh.receiveShadow = false;

  return {
    lowMesh,
    highMesh,
    lowGeometry: lowGeo,
    highGeometry: highGeo,
    setDetail: (detail: FishDetail) => {
      lowMesh.visible = detail === 'low';
      highMesh.visible = detail === 'high';
    },
    setActiveCount: (count: number) => {
      lowGeo.instanceCount = count;
      highGeo.instanceCount = count;
    },
    setReceiveShadow: (enabled: boolean) => {
      lowMesh.receiveShadow = enabled;
      highMesh.receiveShadow = enabled;
    },
    dispose: () => {
      lowGeo.dispose();
      highGeo.dispose();
      material.dispose();
      disposeTextures();
    },
  };
}

/**
 * High-detail hero Kampachi predator mesh for WebGPURenderer (keeps 40×28, 3D eye domes & physical coat).
 */
export function createWebGPUKampachiMesh(
  optics: WebGPUOpticsUniforms,
  predators: WebGPUBoidsCompute['predators'],
): {
  mesh: THREE.InstancedMesh;
  phaseAttr: THREE.InstancedBufferAttribute;
  ampAttr: THREE.InstancedBufferAttribute;
  bendAttr: THREE.InstancedBufferAttribute;
  dispose: () => void;
} {
  const { geometry, halfLen, textures, disposeTextures } =
    createKampachiGeometryAndTextures();

  const phaseAttr = new THREE.InstancedBufferAttribute(predators.swimPhase, 1);
  const ampAttr = new THREE.InstancedBufferAttribute(predators.swimAmp, 1);
  const bendAttr = new THREE.InstancedBufferAttribute(predators.turnBend, 1);
  phaseAttr.setUsage(THREE.DynamicDrawUsage);
  ampAttr.setUsage(THREE.DynamicDrawUsage);
  bendAttr.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('aPhase', phaseAttr);
  geometry.setAttribute('aSwimAmp', ampAttr);
  geometry.setAttribute('aTurnBend', bendAttr);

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

  const aPhase = attribute('aPhase', 'float');
  const aSwimAmp = attribute('aSwimAmp', 'float');
  const aTurnBend = attribute('aTurnBend', 'float');

  material.positionNode = Fn(() => {
    const ht = clamp(uHalfLen.sub(positionLocal.z).div(lenTotal), 0.0, 1.0);
    const amp = uSwimAmp.mul(aSwimAmp);
    const bendEnv = pow(ht, 1.65);
    const dBendDt = float(1.65).mul(pow(max(ht, 0.0001), 0.65));
    const waveArg = aPhase.sub(ht.mul(uWaveNum));

    const dWaveDt = amp.mul(
      dBendDt.mul(sin(waveArg)).sub(bendEnv.mul(uWaveNum).mul(cos(waveArg))),
    );
    const dTurnDt = aTurnBend.mul(uTurnAmp).mul(2.0).mul(ht);
    const yawAngle = atan(dWaveDt.add(dTurnDt).negate().div(lenTotal));
    const cYaw = cos(yawAngle);
    const sYaw = sin(yawAngle);
    normalLocal.assign(
      normalize(
        vec3(
          normalLocal.x.mul(cYaw).sub(normalLocal.z.mul(sYaw)),
          normalLocal.y,
          normalLocal.x.mul(sYaw).add(normalLocal.z.mul(cYaw)),
        ),
      ),
    );

    const swimOff = sin(waveArg).mul(amp).mul(bendEnv);
    const headOff = sin(aPhase).negate().mul(amp).mul(0.075).mul(float(1.0).sub(ht));
    const turnOff = aTurnBend.mul(uTurnAmp).mul(ht).mul(ht);
    return vec3(
      positionLocal.x.add(swimOff).add(headOff).add(turnOff),
      positionLocal.y,
      positionLocal.z,
    );
  })();

  material.emissiveNode = buildCausticsAndRimNode(optics);

  const mesh = new THREE.InstancedMesh(geometry, material, MAX_PREDATORS);
  mesh.frustumCulled = false;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

  return {
    mesh,
    phaseAttr,
    ampAttr,
    bendAttr,
    dispose: () => {
      geometry.dispose();
      material.dispose();
      disposeTextures();
    },
  };
}
