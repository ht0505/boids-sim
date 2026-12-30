import * as THREE from 'three';
import {
  StorageBufferAttribute,
  StorageInstancedBufferAttribute,
  type ComputeNode,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  Var,
  atomicAdd,
  atomicLoad,
  atomicStore,
  clamp,
  dot,
  float,
  floor,
  instanceIndex,
  instancedArray,
  int,
  length,
  max,
  min,
  normalize,
  select,
  sin,
  sqrt,
  storage,
  uint,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import { MAX_BOIDS_WEBGPU, MAX_PREDATORS, WORLD_BOUNDS } from '../../constants/presets';
import type { BehaviorParams, Vec3 } from '../../types/simulation';

// Fixed-bucket 3D spatial hash grid for O(N) scaling up to 100,000 boids
const GRID_X = 24;
const GRID_Y = 14;
const GRID_Z = 24;
const GRID_CELLS = GRID_X * GRID_Y * GRID_Z; // 8,064 cells
const CELL_CAP = 32; // Max stored indices per cell (reads up to 4 per cell for speed)
const GRID_MIN_X = -52;
const GRID_MIN_Y = -30;
const GRID_MIN_Z = -52;
const GRID_SIZE_X = 104;
const GRID_SIZE_Y = 60;
const GRID_SIZE_Z = 104;
const WORKGROUP_SIZE = 64;

export interface PredatorState {
  posX: Float32Array;
  posY: Float32Array;
  posZ: Float32Array;
  velX: Float32Array;
  velY: Float32Array;
  velZ: Float32Array;
  bank: Float32Array;
  scale: Float32Array;
  swimPhase: Float32Array;
  swimAmp: Float32Array;
  turnBend: Float32Array;
  count: number;
}

export interface WebGPUBoidsCompute {
  maxBoids: number;
  posNode: ReturnType<typeof storage>;
  velNode: ReturnType<typeof storage>;
  stateNode: ReturnType<typeof storage>;
  computePasses: ComputeNode[];
  predators: PredatorState;
  schoolCenter: Vec3;
  activeCount: number;
  stepCPU: (dt: number, predatorCount: number) => void;
  syncUniforms: (dt: number, params: BehaviorParams) => void;
  setCounts: (fishCount: number, predatorCount: number) => void;
  reset: () => void;
  dispose: () => void;
}

function clampJs(v: number, minV: number, maxV: number): number {
  return v < minV ? minV : v > maxV ? maxV : v;
}

function initBoidBuffers(
  posData: Float32Array,
  velData: Float32Array,
  stateData: Float32Array,
  count: number,
): void {
  const cx = 2;
  const cy = WORLD_BOUNDS.centerY + 0.5;
  const cz = 0;

  for (let i = 0; i < count; i++) {
    const i4 = i * 4;
    const angle = Math.random() * Math.PI * 2;
    const radialBand = Math.sqrt(Math.random());
    const radius = 8.5 + radialBand * 19.5;
    const archY = Math.sin(angle * 0.7) * 5.2 + (Math.random() - 0.5) * 12.0;

    const x = cx + Math.cos(angle) * radius;
    const y = clampJs(cy + archY, -21, 19);
    const z = cz + Math.sin(angle) * radius * 0.86;

    const speed = 10.8 + Math.random() * 4.8;
    const tx = Math.sin(angle);
    const tz = -Math.cos(angle);
    const ty = Math.cos(angle * 1.1) * 0.14 + (Math.random() - 0.5) * 0.16;
    const invLen = 1 / Math.hypot(tx, ty, tz);

    posData[i4] = x;
    posData[i4 + 1] = y;
    posData[i4 + 2] = z;
    posData[i4 + 3] = 0.78 + Math.random() * 0.36; // scale

    velData[i4] = tx * invLen * speed;
    velData[i4 + 1] = ty * invLen * speed;
    velData[i4 + 2] = tz * invLen * speed;
    velData[i4 + 3] = 0; // bank

    stateData[i4] = Math.random() * Math.PI * 2; // swimPhase
    stateData[i4 + 1] = 0.88 + Math.random() * 0.24; // swimAmp
    stateData[i4 + 2] = 0; // turnBend
    stateData[i4 + 3] = 0.84 + Math.random() * 0.34; // cadence
  }
}

export function createWebGPUBoidsCompute(
  initialCount: number,
  initialPredatorCount: number,
): WebGPUBoidsCompute {
  const maxBoids = MAX_BOIDS_WEBGPU;
  let activeCount = clampJs(Math.round(initialCount), 50, maxBoids);
  let elapsed = 0;

  // Double-buffered vec4 storage attributes (100k boids = ~4.8MB total)
  const posData = new Float32Array(maxBoids * 4);
  const velData = new Float32Array(maxBoids * 4);
  const stateData = new Float32Array(maxBoids * 4);
  initBoidBuffers(posData, velData, stateData, maxBoids);

  const posAttr = new StorageInstancedBufferAttribute(posData, 4);
  const nextPosAttr = new StorageInstancedBufferAttribute(
    new Float32Array(posData),
    4,
  );
  const velAttr = new StorageInstancedBufferAttribute(velData, 4);
  const nextVelAttr = new StorageInstancedBufferAttribute(
    new Float32Array(velData),
    4,
  );
  const stateAttr = new StorageInstancedBufferAttribute(stateData, 4);
  const nextStateAttr = new StorageInstancedBufferAttribute(
    new Float32Array(stateData),
    4,
  );

  const posNode = storage(posAttr, 'vec4', maxBoids);
  const nextPosNode = storage(nextPosAttr, 'vec4', maxBoids);
  const velNode = storage(velAttr, 'vec4', maxBoids);
  const nextVelNode = storage(nextVelAttr, 'vec4', maxBoids);
  const stateNode = storage(stateAttr, 'vec4', maxBoids);
  const nextStateNode = storage(nextStateAttr, 'vec4', maxBoids);

  // Spatial grid storage arrays (atomic counters + fixed index buckets)
  const cellCount = instancedArray(GRID_CELLS, 'uint').toAtomic();
  const cellIndices = instancedArray(GRID_CELLS * CELL_CAP, 'uint');

  // Predators (max 10 Kampachi simulated smoothly on CPU and uploaded to GPU)
  const predators: PredatorState = {
    posX: new Float32Array(MAX_PREDATORS),
    posY: new Float32Array(MAX_PREDATORS),
    posZ: new Float32Array(MAX_PREDATORS),
    velX: new Float32Array(MAX_PREDATORS),
    velY: new Float32Array(MAX_PREDATORS),
    velZ: new Float32Array(MAX_PREDATORS),
    bank: new Float32Array(MAX_PREDATORS),
    scale: new Float32Array(MAX_PREDATORS),
    swimPhase: new Float32Array(MAX_PREDATORS),
    swimAmp: new Float32Array(MAX_PREDATORS),
    turnBend: new Float32Array(MAX_PREDATORS),
    count: clampJs(Math.round(initialPredatorCount), 0, MAX_PREDATORS),
  };

  const predPosData = new Float32Array(MAX_PREDATORS * 4);
  const predVelData = new Float32Array(MAX_PREDATORS * 4);
  const predPosAttr = new StorageBufferAttribute(predPosData, 4);
  const predVelAttr = new StorageBufferAttribute(predVelData, 4);
  const predPosNode = storage(predPosAttr, 'vec4', MAX_PREDATORS).toReadOnly();
  const predVelNode = storage(predVelAttr, 'vec4', MAX_PREDATORS).toReadOnly();

  const schoolCenter: Vec3 = { x: 2, y: WORLD_BOUNDS.centerY + 0.5, z: 0 };

  const resetPredators = () => {
    for (let p = 0; p < MAX_PREDATORS; p++) {
      if (p === 0) {
        predators.posX[p] = -14.2;
        predators.posY[p] = 2.4;
        predators.posZ[p] = 10.5;
        predators.velX[p] = 8.8;
        predators.velY[p] = -0.5;
        predators.velZ[p] = -1.8;
      } else {
        const ang = (p / MAX_PREDATORS) * Math.PI * 2 + 0.65;
        const r = 24 + (p % 3) * 5;
        predators.posX[p] = 2 + Math.cos(ang) * r;
        predators.posY[p] = clampJs(
          WORLD_BOUNDS.centerY + (Math.random() - 0.5) * 14,
          -15,
          13,
        );
        predators.posZ[p] = Math.sin(ang) * r;
        predators.velX[p] = -Math.sin(ang) * 8.6;
        predators.velY[p] = (Math.random() - 0.5) * 0.9;
        predators.velZ[p] = Math.cos(ang) * 8.6;
      }
      predators.bank[p] = 0;
      predators.scale[p] = p === 0 ? 1.12 : 0.88 + Math.random() * 0.24;
      predators.swimPhase[p] = Math.random() * Math.PI * 2;
      predators.swimAmp[p] = 0.95;
      predators.turnBend[p] = 0;
    }
  };
  resetPredators();

  // Simulation uniforms
  const uDt = uniform(0.016);
  const uTime = uniform(0);
  const uActiveCount = uniform(activeCount);
  const uPredCount = uniform(predators.count);
  const uSeparation = uniform(1.8);
  const uAlignment = uniform(1.2);
  const uCohesion = uniform(1.5);
  const uVisionRadius = uniform(13.5);
  const uMaxSpeed = uniform(14.7);
  const uAvoidPredator = uniform(2.5);
  const uCenter = uniform(
    new THREE.Vector3(schoolCenter.x, schoolCenter.y, schoolCenter.z),
  );

  // Helper: map world pos to flattened spatial cell index
  const worldToCell = (p: ReturnType<typeof vec3>) => {
    const gx = clamp(
      int(
        floor(
          p.x.sub(GRID_MIN_X).div(GRID_SIZE_X).mul(float(GRID_X)),
        ),
      ),
      0,
      GRID_X - 1,
    );
    const gy = clamp(
      int(
        floor(
          p.y.sub(GRID_MIN_Y).div(GRID_SIZE_Y).mul(float(GRID_Y)),
        ),
      ),
      0,
      GRID_Y - 1,
    );
    const gz = clamp(
      int(
        floor(
          p.z.sub(GRID_MIN_Z).div(GRID_SIZE_Z).mul(float(GRID_Z)),
        ),
      ),
      0,
      GRID_Z - 1,
    );
    return { gx, gy, gz };
  };

  // Pass 1: Clear spatial grid atomic counters
  const clearGrid = Fn(() => {
    atomicStore(cellCount.element(instanceIndex), uint(0));
  })().compute(GRID_CELLS, [WORKGROUP_SIZE]);

  // Pass 2: Populate fixed-capacity buckets atomically
  const buildGrid = Fn(() => {
    If(instanceIndex.lessThan(uint(uActiveCount)), () => {
      const p = posNode.element(instanceIndex).xyz;
      const { gx, gy, gz } = worldToCell(p);
      const cellId = uint(
        gx.add(gz.mul(GRID_X)).add(gy.mul(GRID_X * GRID_Z)),
      );
      const slot = atomicAdd(cellCount.element(cellId), uint(1)).toVar();
      If(slot.lessThan(uint(CELL_CAP)), () => {
        cellIndices
          .element(cellId.mul(uint(CELL_CAP)).add(slot))
          .assign(uint(instanceIndex));
      });
    });
  })().compute(activeCount, [WORKGROUP_SIZE]);

  // Pass 3: Parallel Boids steering + integration (writes into double buffer)
  const updateBoids = Fn(() => {
    If(instanceIndex.lessThan(uint(uActiveCount)), () => {
      const posScale = posNode.element(instanceIndex);
      const velBank = velNode.element(instanceIndex);
      const st = stateNode.element(instanceIndex);

      const p = posScale.xyz;
      const myScale = posScale.w;
      const v = velBank.xyz;
      const oldBank = velBank.w;

      const oldPhase = st.x;
      const oldAmp = st.y;
      const oldBend = st.z;
      const cadence = st.w;

      const vLen = max(length(v), 0.001);
      const fwd = v.div(vLen);

      const worldVision = clamp(uVisionRadius, 2.5, 18.0);
      const worldVisionSq = worldVision.mul(worldVision);
      const sepRadius = max(float(2.3), worldVision.mul(0.28));
      const sepRadiusSq = sepRadius.mul(sepRadius);

      const { gx, gy, gz } = worldToCell(p);

      const sepSum = Var(vec3(0, 0, 0));
      const sepCnt = Var(float(0));
      const aliSum = Var(vec3(0, 0, 0));
      const cohSum = Var(vec3(0, 0, 0));
      const neiCnt = Var(float(0));

      // Search 3×3×3 neighborhood cells, sampling up to 4 boids per cell
      Loop(
        { start: -1, end: 1, type: 'int', condition: '<=' },
        ({ i: ox }) => {
          const nx = clamp(gx.add(ox), 0, GRID_X - 1);
          Loop(
            { start: -1, end: 1, type: 'int', condition: '<=' },
            ({ i: oy }) => {
              const ny = clamp(gy.add(oy), 0, GRID_Y - 1);
              Loop(
                { start: -1, end: 1, type: 'int', condition: '<=' },
                ({ i: oz }) => {
                  const nz = clamp(gz.add(oz), 0, GRID_Z - 1);
                  const cid = uint(
                    nx.add(nz.mul(GRID_X)).add(ny.mul(GRID_X * GRID_Z)),
                  );
                  const cnt = min(
                    atomicLoad(cellCount.element(cid)),
                    uint(4),
                  );
                  const baseSlot = cid.mul(uint(CELL_CAP));

                  Loop(
                    { start: 0, end: int(cnt), type: 'int', condition: '<' },
                    ({ i: s }) => {
                      const j = cellIndices.element(baseSlot.add(uint(s)));
                      If(j.notEqual(uint(instanceIndex)), () => {
                        const otherP = posNode.element(j).xyz;
                        const otherV = velNode.element(j).xyz;
                        const diff = p.sub(otherP);
                        const dSq = dot(diff, diff);

                        If(
                          dSq.greaterThan(0.0001).and(dSq.lessThan(worldVisionSq)),
                          () => {
                            const dist = sqrt(dSq);
                            const invDist = float(1.0).div(dist);

                            If(dSq.lessThan(sepRadiusSq), () => {
                              const falloff = invDist.mul(
                                float(1.0).sub(dist.div(sepRadius)),
                              );
                              sepSum.addAssign(
                                diff.mul(invDist).mul(invDist.add(falloff.mul(1.4))),
                              );
                              sepCnt.addAssign(1.0);
                            });

                            const toDot = dot(diff, fwd).negate().mul(invDist);
                            If(toDot.greaterThan(-0.55), () => {
                              aliSum.addAssign(otherV);
                              cohSum.addAssign(otherP);
                              neiCnt.addAssign(1.0);
                            });
                          },
                        );
                      });
                    },
                  );
                },
              );
            },
          );
        },
      );

      const force = Var(vec3(0, 0, 0));

      If(sepCnt.greaterThan(0.0), () => {
        force.addAssign(
          sepSum.div(sepCnt).mul(uSeparation).mul(13.0),
        );
      });

      If(neiCnt.greaterThan(0.0), () => {
        const avgV = aliSum.div(neiCnt);
        force.addAssign(avgV.sub(v).mul(uAlignment).mul(1.55));
        const toC = cohSum.div(neiCnt).sub(p);
        const cLen = max(length(toC), 0.001);
        force.addAssign(toC.div(cLen).mul(uCohesion).mul(10.5));
      });

      // Gentle toroidal vortex swirl keeps Bait Ball cinematic at 100k scale
      const swirlStrength = clamp(uCohesion.mul(3.6), 0.0, 8.6);
      const rel = p.sub(uCenter);
      const hDist = max(length(vec3(rel.x, float(0), rel.z)), 0.1);
      const pull = max(hDist.sub(20.0), 0.0).mul(0.45);
      const tangent = vec3(rel.z.div(hDist), float(0), rel.x.negate().div(hDist));
      const radial = vec3(rel.x.div(hDist), float(0), rel.z.div(hDist));
      force.addAssign(
        tangent
          .mul(swirlStrength)
          .sub(radial.mul(pull).mul(uCohesion))
          .add(vec3(float(0), rel.y.mul(-0.26).mul(uCohesion), float(0))),
      );

      // Predator avoidance (fountain/lateral peel around all active Kampachi)
      const maxEvade = Var(float(0));
      const dangerR = float(15.0);
      const dangerRSq = dangerR.mul(dangerR);
      Loop(
        { start: 0, end: int(uPredCount), type: 'int', condition: '<' },
        ({ i: pi }) => {
          const pp = predPosNode.element(uint(pi)).xyz;
          const pv = predVelNode.element(uint(pi)).xyz;
          const d = p.sub(pp);
          const dSq = dot(d, d);
          If(dSq.lessThan(dangerRSq).and(dSq.greaterThan(0.0001)), () => {
            const dist = sqrt(dSq);
            const urgency = float(1.0).sub(dist.div(dangerR));
            const invD = float(1.0).div(dist);
            const crossY = d.x.mul(pv.z).sub(d.z.mul(pv.x));
            const latSign = select(crossY.greaterThanEqual(0.0), float(1.0), float(-1.0));
            const lat = normalize(
              vec3(pv.z.negate().mul(latSign), float(0), pv.x.mul(latSign)).add(
                vec3(0.0001, 0, 0.0001),
              ),
            );
            const w = float(0.48)
              .add(urgency.mul(urgency).mul(2.25))
              .mul(uAvoidPredator);
            force.addAssign(
              vec3(
                d.x.mul(invD).mul(0.65).add(lat.x.mul(0.56)).mul(w).mul(28.0),
                d.y.mul(invD).mul(w).mul(22.0),
                d.z.mul(invD).mul(0.65).add(lat.z.mul(0.56)).mul(w).mul(28.0),
              ),
            );
            maxEvade.assign(max(maxEvade, urgency));
          });
        },
      );

      // Soft ellipsoidal boundary containment
      const nBound = vec3(
        p.x.div(WORLD_BOUNDS.rx),
        p.y.sub(WORLD_BOUNDS.centerY).div(WORLD_BOUNDS.ry),
        p.z.div(WORLD_BOUNDS.rz),
      );
      const normDist = length(nBound);
      If(normDist.greaterThan(0.72), () => {
        const over = normDist.sub(0.72);
        const push = over.mul(over).mul(82.0).div(normDist);
        force.subAssign(
          vec3(nBound.x.mul(push), nBound.y.mul(push).mul(1.45), nBound.z.mul(push)),
        );
      });

      // Clamp steering acceleration
      const allowedForce = float(20.0)
        .add(uMaxSpeed.mul(1.15))
        .mul(float(1.0).add(maxEvade.mul(1.55)));
      const fMag = length(force);
      If(fMag.greaterThan(allowedForce), () => {
        force.assign(force.mul(allowedForce.div(fMag)));
      });

      // Integrate velocity with natural pitch damping
      const nextV = Var(v.add(force.mul(uDt)));
      const hSpeed = max(length(vec3(nextV.x, float(0), nextV.z)), 0.001);
      const maxVy = hSpeed.mul(0.446); // tan(0.42 rad)
      const clampedVy = clamp(nextV.y, maxVy.negate(), maxVy);
      nextV.y.assign(v.y.add(clampedVy.sub(v.y).mul(min(uDt.mul(7.5), 1.0))));

      const allowedMaxSpeed = uMaxSpeed.mul(float(1.0).add(maxEvade.mul(0.55)));
      const minSpeed = uMaxSpeed.mul(0.48);
      const spd = max(length(nextV), 0.001);
      If(spd.greaterThan(allowedMaxSpeed), () => {
        nextV.assign(nextV.mul(allowedMaxSpeed.div(spd)));
      }).ElseIf(spd.lessThan(minSpeed), () => {
        nextV.assign(nextV.mul(minSpeed.div(spd)));
      });

      const nextP = vec3(
        p.x.add(nextV.x.mul(uDt)),
        clamp(p.y.add(nextV.y.mul(uDt)), -26.0, 26.0),
        p.z.add(nextV.z.mul(uDt)),
      );

      // Smooth bank roll & lateral spine bend from horizontal turning rate
      const oldH = max(length(vec3(v.x, float(0), v.z)), 0.001);
      const newH = max(length(vec3(nextV.x, float(0), nextV.z)), 0.001);
      const sinTurn = v.x.mul(nextV.z).sub(v.z.mul(nextV.x)).div(oldH.mul(newH));
      const angRate = sinTurn.div(max(uDt, 0.001));
      const nextBank = oldBank.add(
        clamp(angRate.mul(0.22), -0.52, 0.52)
          .sub(oldBank)
          .mul(min(uDt.mul(5.8), 1.0)),
      );
      const nextBend = oldBend.add(
        clamp(angRate.mul(-0.28), -1.0, 1.0)
          .sub(oldBend)
          .mul(min(uDt.mul(8.0), 1.0)),
      );

      const speedNorm = clamp(length(nextV).div(16.0), 0.35, 1.65);
      const glideWave = float(0.82).add(
        sin(uTime.mul(2.1).mul(cadence).add(float(instanceIndex).mul(0.73))).mul(
          0.18,
        ),
      );
      const freq = float(8.8)
        .add(speedNorm.mul(4.4))
        .add(maxEvade.mul(6.5))
        .mul(cadence);
      const nextPhase = oldPhase
        .add(uDt.mul(freq))
        .mod(Math.PI * 2);
      const targetAmp = clamp(
        float(0.68).add(speedNorm.mul(0.34)).mul(glideWave).add(maxEvade.mul(0.52)),
        0.48,
        1.75,
      );
      const nextAmp = oldAmp.add(
        targetAmp.sub(oldAmp).mul(min(uDt.mul(6.0), 1.0)),
      );

      nextPosNode.element(instanceIndex).assign(vec4(nextP, myScale));
      nextVelNode.element(instanceIndex).assign(vec4(nextV, nextBank));
      nextStateNode
        .element(instanceIndex)
        .assign(vec4(nextPhase, nextAmp, nextBend, cadence));
    });
  })().compute(activeCount, [WORKGROUP_SIZE]);

  // Pass 4: Copy double buffers back for rendering & next tick
  const applyState = Fn(() => {
    If(instanceIndex.lessThan(uint(uActiveCount)), () => {
      posNode.element(instanceIndex).assign(nextPosNode.element(instanceIndex));
      velNode.element(instanceIndex).assign(nextVelNode.element(instanceIndex));
      stateNode
        .element(instanceIndex)
        .assign(nextStateNode.element(instanceIndex));
    });
  })().compute(activeCount, [WORKGROUP_SIZE]);

  const computePasses: ComputeNode[] = [
    clearGrid,
    buildGrid,
    updateBoids,
    applyState,
  ];

  const setCounts = (fishCount: number, predatorCount: number) => {
    const nextFish = clampJs(Math.round(fishCount), 50, maxBoids);
    const nextPred = clampJs(Math.round(predatorCount), 0, MAX_PREDATORS);
    predators.count = nextPred;
    uPredCount.value = nextPred;

    if (nextFish !== activeCount) {
      activeCount = nextFish;
      uActiveCount.value = nextFish;
      buildGrid.count = nextFish;
      updateBoids.count = nextFish;
      applyState.count = nextFish;
      buildGrid.updateDispatchCount();
      updateBoids.updateDispatchCount();
      applyState.updateDispatchCount();
    }
  };

  const stepCPU = (rawDt: number, predatorCount: number) => {
    const dt = clampJs(rawDt, 0.001, 0.05);
    elapsed += dt;
    predators.count = clampJs(Math.round(predatorCount), 0, MAX_PREDATORS);
    uPredCount.value = predators.count;

    // Gentle living drift of school center for Follow School & toroidal swirl
    schoolCenter.x = 2.0 + Math.sin(elapsed * 0.14) * 3.5;
    schoolCenter.y = WORLD_BOUNDS.centerY + 0.5 + Math.cos(elapsed * 0.18) * 2.2;
    schoolCenter.z = Math.sin(elapsed * 0.11) * 3.0;
    uCenter.value.set(schoolCenter.x, schoolCenter.y, schoolCenter.z);

    // Update Kampachi predators with stalk -> strike -> glide hunting cycles
    const pCount = predators.count;
    for (let p = 0; p < pCount; p++) {
      const px = predators.posX[p];
      const py = predators.posY[p];
      const pz = predators.posZ[p];
      const oldVx = predators.velX[p];
      const oldVy = predators.velY[p];
      const oldVz = predators.velZ[p];

      const cycle = Math.sin(elapsed * 0.52 + p * 2.15);
      const isStriking = clampJs((cycle - 0.15) / 0.85, 0, 1);

      const patrolAngle = elapsed * 0.28 + p * 2.09;
      const orbitRadius = 11.5 * (1 - isStriking * 0.78);
      const tx = schoolCenter.x + Math.cos(patrolAngle) * orbitRadius;
      const ty = schoolCenter.y + Math.sin(patrolAngle * 0.65) * 4.0;
      const tz = schoolCenter.z + Math.sin(patrolAngle) * orbitRadius;

      let fx = 0;
      let fy = 0;
      let fz = 0;
      const toTx = tx - px;
      const toTy = ty - py;
      const toTz = tz - pz;
      const tDist = Math.hypot(toTx, toTy, toTz);
      if (tDist > 0.01) {
        const gain = 9.0 + isStriking * 4.8;
        fx += (toTx / tDist) * gain;
        fy += (toTy / tDist) * gain * 0.65;
        fz += (toTz / tDist) * gain;
      }

      // Predator separation (scaled for half-size Kampachi)
      for (let q = 0; q < pCount; q++) {
        if (q === p) continue;
        const dx = px - predators.posX[q];
        const dy = py - predators.posY[q];
        const dz = pz - predators.posZ[q];
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < 100 && dSq > 0.001) {
          const d = Math.sqrt(dSq);
          const rep = (1 - d / 10) * 28.0;
          fx += (dx / d) * rep;
          fy += (dy / d) * rep;
          fz += (dz / d) * rep;
        }
      }

      const fMag = Math.hypot(fx, fy, fz);
      const maxF = 10.5 + isStriking * 3.0;
      if (fMag > maxF) {
        fx = (fx / fMag) * maxF;
        fy = (fy / fMag) * maxF;
        fz = (fz / fMag) * maxF;
      }

      let vx = oldVx + fx * dt;
      let vy = clampJs(oldVy + fy * dt, -3.6, 3.6);
      let vz = oldVz + fz * dt;
      const targetSpeed = 7.4 + isStriking * 5.8;
      const spd = Math.hypot(vx, vy, vz);
      if (spd > 0.001) {
        const blended = spd + (targetSpeed - spd) * Math.min(1, dt * 2.6);
        vx = (vx / spd) * blended;
        vy = (vy / spd) * blended;
        vz = (vz / spd) * blended;
      }

      predators.velX[p] = vx;
      predators.velY[p] = vy;
      predators.velZ[p] = vz;
      predators.posX[p] = px + vx * dt;
      predators.posY[p] = clampJs(py + vy * dt, -18, 18);
      predators.posZ[p] = pz + vz * dt;

      const oldH = Math.hypot(oldVx, oldVz) || 1;
      const newH = Math.hypot(vx, vz) || 1;
      const sinTurn = (oldVx * vz - oldVz * vx) / (oldH * newH);
      const angRate = sinTurn / dt;

      predators.bank[p] +=
        (clampJs(angRate * 0.28, -0.44, 0.44) - predators.bank[p]) *
        Math.min(1, dt * 4.2);
      predators.turnBend[p] +=
        (clampJs(-angRate * 0.36, -1.0, 1.0) - predators.turnBend[p]) *
        Math.min(1, dt * 5.5);
      predators.swimPhase[p] =
        (predators.swimPhase[p] + dt * (4.2 + isStriking * 3.8)) % (Math.PI * 2);
      predators.swimAmp[p] +=
        (0.72 + isStriking * 0.65 - predators.swimAmp[p]) *
        Math.min(1, dt * 3.8);

      const p4 = p * 4;
      predPosData[p4] = predators.posX[p];
      predPosData[p4 + 1] = predators.posY[p];
      predPosData[p4 + 2] = predators.posZ[p];
      predPosData[p4 + 3] = 1;

      predVelData[p4] = predators.velX[p];
      predVelData[p4 + 1] = predators.velY[p];
      predVelData[p4 + 2] = predators.velZ[p];
      predVelData[p4 + 3] = predators.scale[p];
    }

    predPosAttr.needsUpdate = true;
    predVelAttr.needsUpdate = true;
  };

  const syncUniforms = (dt: number, params: BehaviorParams) => {
    uDt.value = clampJs(dt, 0.001, 0.05);
    uTime.value = elapsed;
    uSeparation.value = params.separation;
    uAlignment.value = params.alignment;
    uCohesion.value = params.cohesion;
    uVisionRadius.value = clampJs(params.visionRadius * 0.3, 2.2, 18.0);
    uMaxSpeed.value = Math.max(2.5, params.maxSpeed * 4.2);
    uAvoidPredator.value = params.avoidPredator;
  };

  const reset = () => {
    elapsed = 0;
    initBoidBuffers(posData, velData, stateData, maxBoids);
    (nextPosAttr.array as Float32Array).set(posData);
    (nextVelAttr.array as Float32Array).set(velData);
    (nextStateAttr.array as Float32Array).set(stateData);
    posAttr.needsUpdate = true;
    nextPosAttr.needsUpdate = true;
    velAttr.needsUpdate = true;
    nextVelAttr.needsUpdate = true;
    stateAttr.needsUpdate = true;
    nextStateAttr.needsUpdate = true;
    resetPredators();
  };

  const dispose = () => {
    // Storage buffers are freed automatically when WebGPURenderer disposes
  };

  return {
    maxBoids,
    posNode,
    velNode,
    stateNode,
    computePasses,
    predators,
    schoolCenter,
    get activeCount() {
      return activeCount;
    },
    stepCPU,
    syncUniforms,
    setCounts,
    reset,
    dispose,
  };
}
