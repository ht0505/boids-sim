import * as THREE from 'three';
import {
  StorageBufferAttribute,
  type ComputeNode,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  asin,
  atan,
  atomicAdd,
  atomicLoad,
  atomicStore,
  clamp,
  cos,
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
  uniformArray,
  vec3,
  vec4,
} from 'three/tsl';
import {
  MAX_BOIDS_WEBGPU,
  MAX_PREDATORS,
  WORLD_BOUNDS,
} from '../../constants/presets';
import type { BehaviorParams, Vec3 } from '../../types/simulation';

// Fixed-bucket 3D spatial hash grid for O(N) scaling up to 100,000 boids
const GRID_X = 24;
const GRID_Y = 14;
const GRID_Z = 24;
const GRID_CELLS = GRID_X * GRID_Y * GRID_Z; // 8,064 cells
const CELL_CAP = 32;
const GRID_MIN_X = -52;
const GRID_MIN_Y = -30;
const GRID_MIN_Z = -52;
const GRID_SIZE_X = 104;
const GRID_SIZE_Y = 60;
const GRID_SIZE_Z = 104;
const WORKGROUP_SIZE = 64;

/**
 * Interleaved vec4 stride per boid (64 bytes aligned):
 *   offset + 0: (x, y, z, scale)
 *   offset + 1: (vx, vy, vz, bank)              [compute-only]
 *   offset + 2: (qx, qy, qz, qw)                [precomputed unit orientation quaternion]
 *   offset + 3: (swimPhase, swimAmp, turnBend, cadence)
 * Packing into ONE ping-pong buffer pair keeps total compute storage buffers at 4
 * (half of WebGPU's guaranteed portable limit of 8 per stage) and eliminates the Pass 4 copy.
 */
export const BOID_STRIDE = 4;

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
  boidNodeA: ReturnType<typeof storage>;
  boidNodeB: ReturnType<typeof storage>;
  uReadB: ReturnType<typeof uniform<number>>;
  stepComputePasses: () => ComputeNode[];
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

function initBoidBuffer(data: Float32Array, count: number): void {
  const cx = 2;
  const cy = WORLD_BOUNDS.centerY + 0.5;
  const cz = 0;

  for (let i = 0; i < count; i++) {
    const b = i * BOID_STRIDE * 4;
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

    const vx = tx * invLen * speed;
    const vy = ty * invLen * speed;
    const vz = tz * invLen * speed;
    const fwdX = vx / speed;
    const fwdY = vy / speed;
    const fwdZ = vz / speed;

    // Initial YXZ orientation quaternion (bank = 0)
    const hy = Math.atan2(fwdX, fwdZ) * 0.5;
    const hp = -Math.asin(clampJs(fwdY, -0.999, 0.999)) * 0.5;
    const cyH = Math.cos(hy);
    const syH = Math.sin(hy);
    const cxH = Math.cos(hp);
    const sxH = Math.sin(hp);

    // +0: (x, y, z, scale)
    data[b] = x;
    data[b + 1] = y;
    data[b + 2] = z;
    data[b + 3] = 0.78 + Math.random() * 0.36;

    // +1: (vx, vy, vz, bank)
    data[b + 4] = vx;
    data[b + 5] = vy;
    data[b + 6] = vz;
    data[b + 7] = 0;

    // +2: (qx, qy, qz, qw)
    data[b + 8] = cyH * sxH;
    data[b + 9] = syH * cxH;
    data[b + 10] = -syH * sxH;
    data[b + 11] = cyH * cxH;

    // +3: (swimPhase, swimAmp, turnBend, cadence)
    data[b + 12] = Math.random() * Math.PI * 2;
    data[b + 13] = 0.88 + Math.random() * 0.24;
    data[b + 14] = 0;
    data[b + 15] = 0.84 + Math.random() * 0.34;
  }
}

export function createWebGPUBoidsCompute(
  initialCount: number,
  initialPredatorCount: number,
): WebGPUBoidsCompute {
  const maxBoids = MAX_BOIDS_WEBGPU;
  const totalVec4 = maxBoids * BOID_STRIDE;
  let activeCount = clampJs(Math.round(initialCount), 50, maxBoids);
  let elapsed = 0;

  // True ping-pong interleaved vec4 storage buffers (eliminates Pass 4 full-buffer copy!)
  const boidData = new Float32Array(totalVec4 * 4);
  initBoidBuffer(boidData, maxBoids);

  const boidAttrA = new StorageBufferAttribute(boidData, 4);
  const boidAttrB = new StorageBufferAttribute(
    new Float32Array(boidData),
    4,
  );

  const boidNodeA = storage(boidAttrA, 'vec4', totalVec4);
  const boidNodeB = storage(boidAttrB, 'vec4', totalVec4);
  const uReadB = uniform(0);

  // Spatial grid storage arrays (2 buffers -> total 4 storage buffers in compute stage!)
  const cellCount = instancedArray(GRID_CELLS, 'uint').toAtomic();
  const cellIndices = instancedArray(GRID_CELLS * CELL_CAP, 'uint');

  // Predators (max 10 Kampachi packed in uniformArray -> 0 storage buffer slots!)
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

  const predPosUniforms = Array.from(
    { length: MAX_PREDATORS },
    () => new THREE.Vector4(),
  );
  const predVelUniforms = Array.from(
    { length: MAX_PREDATORS },
    () => new THREE.Vector4(),
  );
  const predPosArray = uniformArray(predPosUniforms);
  const predVelArray = uniformArray(predVelUniforms);

  const schoolCenter: Vec3 = { x: 2, y: WORLD_BOUNDS.centerY + 0.5, z: 0 };

  // Per-predator independent personality & patrol traits
  const predOrbitDir = new Float32Array(MAX_PREDATORS);
  const predOrbitFreq = new Float32Array(MAX_PREDATORS);
  const predOrbitPhase = new Float32Array(MAX_PREDATORS);
  const predOrbitRadius = new Float32Array(MAX_PREDATORS);
  const predYBias = new Float32Array(MAX_PREDATORS);
  const predStrikeFreq = new Float32Array(MAX_PREDATORS);
  const predStrikePhase = new Float32Array(MAX_PREDATORS);
  const predSpeedScale = new Float32Array(MAX_PREDATORS);
  const predWanderFreq = new Float32Array(MAX_PREDATORS);

  const assignPredatorTraits = (p: number) => {
    predOrbitDir[p] = p % 2 === 0 ? 1 : -1;
    predOrbitFreq[p] = 0.18 + Math.random() * 0.2;
    predOrbitPhase[p] =
      (p / MAX_PREDATORS) * Math.PI * 2 + Math.random() * 1.1;
    predOrbitRadius[p] = 9.5 + Math.random() * 9.0;
    predYBias[p] = (Math.random() - 0.5) * 13.0;
    predStrikeFreq[p] = 0.32 + Math.random() * 0.36;
    predStrikePhase[p] = Math.random() * Math.PI * 2;
    predSpeedScale[p] = 0.88 + Math.random() * 0.3;
    predWanderFreq[p] = 0.17 + Math.random() * 0.24;
  };

  const spawnPredator = (
    p: number,
    activePredCount: number,
    isHeroReset = false,
  ) => {
    assignPredatorTraits(p);

    if (isHeroReset && p === 0) {
      predators.posX[p] = -14.2;
      predators.posY[p] = 2.4;
      predators.posZ[p] = 10.5;
      predators.velX[p] = 8.8;
      predators.velY[p] = -0.5;
      predators.velZ[p] = -1.8;
      predators.scale[p] = 1.12;
    } else {
      const cx = schoolCenter.x;
      const cy = schoolCenter.y;
      const cz = schoolCenter.z;

      let bestX = cx + 26;
      let bestY = cy;
      let bestZ = cz;
      let bestMinDistSq = -1;
      let chosenAngle = Math.random() * Math.PI * 2;

      for (let attempt = 0; attempt < 16; attempt++) {
        const ang =
          (p / Math.max(MAX_PREDATORS, 1)) * Math.PI * 2 +
          attempt * 1.618 +
          Math.random() * 0.9;
        const r = 22 + Math.random() * 12;
        const candX = cx + Math.cos(ang) * r;
        const candY = clampJs(cy + (Math.random() - 0.5) * 20, -14, 14);
        const candZ = cz + Math.sin(ang) * r;

        let minDistSq = Infinity;
        for (let q = 0; q < activePredCount; q++) {
          if (q === p) continue;
          const dx = candX - predators.posX[q];
          const dy = candY - predators.posY[q];
          const dz = candZ - predators.posZ[q];
          const dSq = dx * dx + dy * dy + dz * dz;
          if (dSq < minDistSq) minDistSq = dSq;
        }

        if (minDistSq > bestMinDistSq) {
          bestMinDistSq = minDistSq;
          bestX = candX;
          bestY = candY;
          bestZ = candZ;
          chosenAngle = ang;
        }
        if (minDistSq >= 144) break;
      }

      const dir = predOrbitDir[p];
      const spd = 8.4 * predSpeedScale[p];
      predators.posX[p] = bestX;
      predators.posY[p] = bestY;
      predators.posZ[p] = bestZ;
      predators.velX[p] =
        (-Math.sin(chosenAngle) * dir - Math.cos(chosenAngle) * 0.35) * spd;
      predators.velY[p] = (Math.random() - 0.5) * 1.8;
      predators.velZ[p] =
        (Math.cos(chosenAngle) * dir - Math.sin(chosenAngle) * 0.35) * spd;
      predators.scale[p] = p === 0 ? 1.12 : 0.86 + Math.random() * 0.28;
    }

    predators.bank[p] = 0;
    predators.swimPhase[p] = Math.random() * Math.PI * 2;
    predators.swimAmp[p] = 0.85 + Math.random() * 0.25;
    predators.turnBend[p] = 0;
    predPosUniforms[p].set(
      predators.posX[p],
      predators.posY[p],
      predators.posZ[p],
      1,
    );
    predVelUniforms[p].set(
      predators.velX[p],
      predators.velY[p],
      predators.velZ[p],
      predators.scale[p],
    );
  };

  const resetPredators = () => {
    for (let p = 0; p < MAX_PREDATORS; p++) {
      spawnPredator(p, p, true);
    }
  };
  resetPredators();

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

  const worldToCell = (p: ReturnType<typeof vec3>) => {
    const gx = clamp(
      int(floor(p.x.sub(GRID_MIN_X).div(GRID_SIZE_X).mul(float(GRID_X)))),
      0,
      GRID_X - 1,
    );
    const gy = clamp(
      int(floor(p.y.sub(GRID_MIN_Y).div(GRID_SIZE_Y).mul(float(GRID_Y)))),
      0,
      GRID_Y - 1,
    );
    const gz = clamp(
      int(floor(p.z.sub(GRID_MIN_Z).div(GRID_SIZE_Z).mul(float(GRID_Z)))),
      0,
      GRID_Z - 1,
    );
    return { gx, gy, gz };
  };

  // @types/three@0.174 omits `name` from LoopNodeObjectParameter even though three.webgpu.js supports it.
  const namedLoop = Loop as unknown as (
    param: {
      start: ReturnType<typeof int>;
      end: ReturnType<typeof int>;
      type: 'int' | 'uint';
      condition: '<';
      name: string;
    },
    fn: (inputs: Record<string, ReturnType<typeof int>>) => void,
  ) => void;

  // Pass 1: Clear spatial grid atomic counters (1 storage buffer)
  const clearGrid = Fn(() => {
    atomicStore(cellCount.element(instanceIndex), uint(0));
  })().compute(GRID_CELLS, [WORKGROUP_SIZE]);

  // Pass 2 factory: Populate spatial grid buckets (3 storage buffers)
  const createBuildGridPass = (srcNode: ReturnType<typeof storage>) =>
    Fn(() => {
      If(instanceIndex.lessThan(uint(uActiveCount)), () => {
        const base = uint(instanceIndex).mul(uint(BOID_STRIDE));
        const p = srcNode.element(base).xyz;
        const { gx, gy, gz } = worldToCell(p);
        const cellId = uint(
          gx.add(gz.mul(GRID_X)).add(gy.mul(GRID_X * GRID_Z)),
        );
        const slot = uint(0).toVar();
        atomicAdd(cellCount.element(cellId), uint(1), slot);
        If(slot.lessThan(uint(CELL_CAP)), () => {
          cellIndices
            .element(cellId.mul(uint(CELL_CAP)).add(slot))
            .assign(uint(instanceIndex));
        });
      });
    })().compute(activeCount, [WORKGROUP_SIZE]);

  // Pass 3 factory: Parallel Boids steering + quaternion integration (ONLY 4 storage buffers!)
  const createUpdateBoidsPass = (
    srcNode: ReturnType<typeof storage>,
    dstNode: ReturnType<typeof storage>,
  ) =>
    Fn(() => {
      If(instanceIndex.lessThan(uint(uActiveCount)), () => {
        const base = uint(instanceIndex).mul(uint(BOID_STRIDE));
        const posScale = srcNode.element(base);
        const velBank = srcNode.element(base.add(uint(1)));
        const st = srcNode.element(base.add(uint(3)));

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

        const sepSum = vec3(0, 0, 0).toVar();
        const sepCnt = float(0).toVar();
        const aliSum = vec3(0, 0, 0).toVar();
        const cohSum = vec3(0, 0, 0).toVar();
        const neiCnt = float(0).toVar();

        // Explicit distinct loop variable names (ci, si) prevent WGSL redeclaration,
        // and loading cellCount once per valid cell cuts global atomic reads 4× (108 -> <=27)
        // while skipping empty cells completely.
        namedLoop(
          {
            start: int(0),
            end: int(27),
            type: 'int',
            condition: '<',
            name: 'ci',
          },
          ({ ci }) => {
            If(neiCnt.lessThan(18.0), () => {
              const ii = int(ci);
              const ox = ii.modInt(3).sub(1);
              const oy = ii.div(3).modInt(3).sub(1);
              const oz = ii.div(9).sub(1);

              const nx = gx.add(ox);
              const ny = gy.add(oy);
              const nz = gz.add(oz);

              If(
                nx
                  .greaterThanEqual(0)
                  .and(nx.lessThan(GRID_X))
                  .and(ny.greaterThanEqual(0))
                  .and(ny.lessThan(GRID_Y))
                  .and(nz.greaterThanEqual(0))
                  .and(nz.lessThan(GRID_Z)),
                () => {
                  const cid = uint(
                    nx.add(nz.mul(GRID_X)).add(ny.mul(GRID_X * GRID_Z)),
                  );
                  const cellCnt = uint(0).toVar();
                  atomicLoad(cellCount.element(cid), cellCnt);
                  const cnt = min(cellCnt, uint(4));

                  If(cnt.greaterThan(uint(0)), () => {
                    const baseSlot = cid.mul(uint(CELL_CAP));
                    namedLoop(
                      {
                        start: int(0),
                        end: int(cnt),
                        type: 'int',
                        condition: '<',
                        name: 'si',
                      },
                      ({ si }) => {
                        const neighborIdx = cellIndices.element(
                          baseSlot.add(uint(si)),
                        );
                        If(neighborIdx.notEqual(uint(instanceIndex)), () => {
                          const nBase = neighborIdx.mul(uint(BOID_STRIDE));
                          const otherP = srcNode.element(nBase).xyz;
                          const otherV = srcNode
                            .element(nBase.add(uint(1)))
                            .xyz;
                          const diff = p.sub(otherP);
                          const dSq = dot(diff, diff);

                          If(
                            dSq
                              .greaterThan(0.0001)
                              .and(dSq.lessThan(worldVisionSq)),
                            () => {
                              const dist = sqrt(dSq);
                              const invDist = float(1.0).div(dist);

                              If(dSq.lessThan(sepRadiusSq), () => {
                                const falloff = invDist.mul(
                                  float(1.0).sub(dist.div(sepRadius)),
                                );
                                sepSum.addAssign(
                                  diff
                                    .mul(invDist)
                                    .mul(invDist.add(falloff.mul(1.4))),
                                );
                                sepCnt.addAssign(1.0);
                              });

                              const toDot = dot(diff, fwd)
                                .negate()
                                .mul(invDist);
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
                  });
                },
              );
            });
          },
        );

        const force = vec3(0, 0, 0).toVar();

        If(sepCnt.greaterThan(0.0), () => {
          force.addAssign(sepSum.div(sepCnt).mul(uSeparation).mul(13.0));
        });

        If(neiCnt.greaterThan(0.0), () => {
          const avgV = aliSum.div(neiCnt);
          force.addAssign(avgV.sub(v).mul(uAlignment).mul(1.55));
          const toC = cohSum.div(neiCnt).sub(p);
          const cLen = max(length(toC), 0.001);
          force.addAssign(toC.div(cLen).mul(uCohesion).mul(10.5));
        });

        // Toroidal vortex swirl keeps Bait Ball cohesive & dynamic at 100k scale
        const swirlStrength = clamp(uCohesion.mul(3.6), 0.0, 8.6);
        const rel = p.sub(uCenter);
        const hDist = max(length(vec3(rel.x, float(0), rel.z)), 0.1);
        const pull = max(hDist.sub(20.0), 0.0).mul(0.45);
        const tangent = vec3(
          rel.z.div(hDist),
          float(0),
          rel.x.negate().div(hDist),
        );
        const radial = vec3(rel.x.div(hDist), float(0), rel.z.div(hDist));
        force.addAssign(
          tangent
            .mul(swirlStrength)
            .sub(radial.mul(pull).mul(uCohesion))
            .add(vec3(float(0), rel.y.mul(-0.26).mul(uCohesion), float(0))),
        );

        // Predator avoidance via uniformArray (runs only uPredCount iterations!)
        const maxEvade = float(0).toVar();
        const dangerR = float(15.0);
        const dangerRSq = dangerR.mul(dangerR);
        If(uint(uPredCount).greaterThan(uint(0)), () => {
          namedLoop(
            {
              start: int(0),
              end: int(uPredCount),
              type: 'int',
              condition: '<',
              name: 'pi',
            },
            ({ pi }) => {
              const pp = predPosArray.element(pi).xyz;
              const pv = predVelArray.element(pi).xyz;
              const d = p.sub(pp);
              const dSq = dot(d, d);
              If(dSq.lessThan(dangerRSq).and(dSq.greaterThan(0.0001)), () => {
                const dist = sqrt(dSq);
                const urgency = float(1.0).sub(dist.div(dangerR));
                const invD = float(1.0).div(dist);
                const crossY = d.x.mul(pv.z).sub(d.z.mul(pv.x));
                const latSign = select(
                  crossY.greaterThanEqual(0.0),
                  float(1.0),
                  float(-1.0),
                );
                const lat = normalize(
                  vec3(
                    pv.z.negate().mul(latSign),
                    float(0),
                    pv.x.mul(latSign),
                  ).add(vec3(0.0001, 0, 0.0001)),
                );
                const w = float(0.48)
                  .add(urgency.mul(urgency).mul(2.25))
                  .mul(uAvoidPredator);
                force.addAssign(
                  vec3(
                    d.x
                      .mul(invD)
                      .mul(0.65)
                      .add(lat.x.mul(0.56))
                      .mul(w)
                      .mul(28.0),
                    d.y.mul(invD).mul(w).mul(22.0),
                    d.z
                      .mul(invD)
                      .mul(0.65)
                      .add(lat.z.mul(0.56))
                      .mul(w)
                      .mul(28.0),
                  ),
                );
                maxEvade.assign(max(maxEvade, urgency));
              });
            },
          );
        });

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
            vec3(
              nBound.x.mul(push),
              nBound.y.mul(push).mul(1.45),
              nBound.z.mul(push),
            ),
          );
        });

        const allowedForce = float(20.0)
          .add(uMaxSpeed.mul(1.15))
          .mul(float(1.0).add(maxEvade.mul(1.55)));
        const fMag = length(force);
        If(fMag.greaterThan(allowedForce), () => {
          force.assign(force.mul(allowedForce.div(fMag)));
        });

        // Integrate velocity with natural pitch damping
        const nextV = v.add(force.mul(uDt)).toVar();
        const hSpeed = max(length(vec3(nextV.x, float(0), nextV.z)), 0.001);
        const maxVy = hSpeed.mul(0.446);
        const clampedVy = clamp(nextV.y, maxVy.negate(), maxVy);
        nextV.y.assign(
          v.y.add(clampedVy.sub(v.y).mul(min(uDt.mul(7.5), 1.0))),
        );

        const allowedMaxSpeed = uMaxSpeed.mul(
          float(1.0).add(maxEvade.mul(0.55)),
        );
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

        const oldH = max(length(vec3(v.x, float(0), v.z)), 0.001);
        const newH = max(length(vec3(nextV.x, float(0), nextV.z)), 0.001);
        const sinTurn = v.x
          .mul(nextV.z)
          .sub(v.z.mul(nextV.x))
          .div(oldH.mul(newH));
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

        // Precompute exact YXZ orientation quaternion ONCE per boid instead of per vertex!
        const fwdN = normalize(nextV.add(vec3(0.0001, 0, 0.0001)));
        const hy = atan(fwdN.x, fwdN.z).mul(0.5);
        const hp = asin(clamp(fwdN.y, -0.999, 0.999)).negate().mul(0.5);
        const hr = nextBank.mul(0.5);
        const cy = cos(hy);
        const sy = sin(hy);
        const cx = cos(hp);
        const sx = sin(hp);
        const cz = cos(hr);
        const sz = sin(hr);
        const nextQuat = vec4(
          cy.mul(sx).mul(cz).add(sy.mul(cx).mul(sz)),
          sy.mul(cx).mul(cz).sub(cy.mul(sx).mul(sz)),
          cy.mul(cx).mul(sz).sub(sy.mul(sx).mul(cz)),
          cy.mul(cx).mul(cz).add(sy.mul(sx).mul(sz)),
        );

        const speedNorm = clamp(length(nextV).div(16.0), 0.35, 1.65);
        const glideWave = float(0.82).add(
          sin(
            uTime.mul(2.1).mul(cadence).add(float(instanceIndex).mul(0.73)),
          ).mul(0.18),
        );
        const freq = float(8.8)
          .add(speedNorm.mul(4.4))
          .add(maxEvade.mul(6.5))
          .mul(cadence);
        const nextPhase = oldPhase.add(uDt.mul(freq)).mod(Math.PI * 2);
        const targetAmp = clamp(
          float(0.68)
            .add(speedNorm.mul(0.34))
            .mul(glideWave)
            .add(maxEvade.mul(0.52)),
          0.48,
          1.75,
        );
        const nextAmp = oldAmp.add(
          targetAmp.sub(oldAmp).mul(min(uDt.mul(6.0), 1.0)),
        );

        dstNode.element(base).assign(vec4(nextP, myScale));
        dstNode.element(base.add(uint(1))).assign(vec4(nextV, nextBank));
        dstNode.element(base.add(uint(2))).assign(nextQuat);
        dstNode
          .element(base.add(uint(3)))
          .assign(vec4(nextPhase, nextAmp, nextBend, cadence));
      });
    })().compute(activeCount, [WORKGROUP_SIZE]);

  const buildGridA = createBuildGridPass(boidNodeA);
  const buildGridB = createBuildGridPass(boidNodeB);
  const updateAtoB = createUpdateBoidsPass(boidNodeA, boidNodeB);
  const updateBtoA = createUpdateBoidsPass(boidNodeB, boidNodeA);

  const passesEven: ComputeNode[] = [clearGrid, buildGridA, updateAtoB];
  const passesOdd: ComputeNode[] = [clearGrid, buildGridB, updateBtoA];
  let ping = 0;

  const stepComputePasses = (): ComputeNode[] => {
    if (ping === 0) {
      ping = 1;
      uReadB.value = 1;
      return passesEven;
    }
    ping = 0;
    uReadB.value = 0;
    return passesOdd;
  };

  const setCounts = (fishCount: number, predatorCount: number) => {
    const nextFish = clampJs(Math.round(fishCount), 50, maxBoids);
    const prevPred = predators.count;
    const nextPred = clampJs(Math.round(predatorCount), 0, MAX_PREDATORS);
    predators.count = nextPred;
    uPredCount.value = nextPred;

    if (nextPred > prevPred) {
      for (let p = prevPred; p < nextPred; p++) {
        spawnPredator(p, p, false);
      }
    }

    if (nextFish !== activeCount) {
      activeCount = nextFish;
      uActiveCount.value = nextFish;
      buildGridA.count = nextFish;
      buildGridB.count = nextFish;
      updateAtoB.count = nextFish;
      updateBtoA.count = nextFish;
      buildGridA.updateDispatchCount();
      buildGridB.updateDispatchCount();
      updateAtoB.updateDispatchCount();
      updateBtoA.updateDispatchCount();
    }
  };

  const stepCPU = (rawDt: number, predatorCount: number) => {
    const dt = clampJs(rawDt, 0.001, 0.05);
    elapsed += dt;
    const prevPred = predators.count;
    const nextPred = clampJs(Math.round(predatorCount), 0, MAX_PREDATORS);
    predators.count = nextPred;
    uPredCount.value = nextPred;
    if (nextPred > prevPred) {
      for (let p = prevPred; p < nextPred; p++) {
        spawnPredator(p, p, false);
      }
    }

    schoolCenter.x = 2.0 + Math.sin(elapsed * 0.14) * 3.5;
    schoolCenter.y =
      WORLD_BOUNDS.centerY + 0.5 + Math.cos(elapsed * 0.18) * 2.2;
    schoolCenter.z = Math.sin(elapsed * 0.11) * 3.0;
    uCenter.value.set(schoolCenter.x, schoolCenter.y, schoolCenter.z);

    const pCount = predators.count;
    for (let p = 0; p < pCount; p++) {
      const px = predators.posX[p];
      const py = predators.posY[p];
      const pz = predators.posZ[p];
      const oldVx = predators.velX[p];
      const oldVy = predators.velY[p];
      const oldVz = predators.velZ[p];

      // Independent hunt cadence, patrol direction, radius, depth bias, and speed per Kampachi
      const cycle = Math.sin(elapsed * predStrikeFreq[p] + predStrikePhase[p]);
      const isStriking = clampJs((cycle - 0.15) / 0.85, 0, 1);

      const patrolAngle =
        elapsed * predOrbitFreq[p] * predOrbitDir[p] + predOrbitPhase[p];
      const orbitRadius =
        predOrbitRadius[p] * (1 - isStriking * 0.72) +
        Math.sin(elapsed * predWanderFreq[p] + p * 1.9) * 3.5;
      const depthBob =
        predYBias[p] * (1 - isStriking * 0.45) +
        Math.sin(patrolAngle * 0.72 + predStrikePhase[p]) * 4.5;

      const tx = schoolCenter.x + Math.cos(patrolAngle) * orbitRadius;
      const ty = schoolCenter.y + depthBob;
      const tz = schoolCenter.z + Math.sin(patrolAngle) * orbitRadius;

      let fx = 0;
      let fy = 0;
      let fz = 0;
      const toTx = tx - px;
      const toTy = ty - py;
      const toTz = tz - pz;
      const tDist = Math.hypot(toTx, toTy, toTz);
      if (tDist > 0.01) {
        const gain = (8.6 + isStriking * 5.2) * predSpeedScale[p];
        fx += (toTx / tDist) * gain;
        fy += (toTy / tDist) * gain * 0.65;
        fz += (toTz / tDist) * gain;
      }

      // Strong predator-predator separation prevents clumping/mirroring
      for (let q = 0; q < pCount; q++) {
        if (q === p) continue;
        const dx = px - predators.posX[q];
        const dy = py - predators.posY[q];
        const dz = pz - predators.posZ[q];
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < 196 && dSq > 0.001) {
          const d = Math.sqrt(dSq);
          const rep = (1 - d / 14) * 36.0;
          fx += (dx / d) * rep;
          fy += (dy / d) * rep;
          fz += (dz / d) * rep;
        }
      }

      // Soft ellipsoidal boundary containment matching BoidsEngine
      const nx = px / (WORLD_BOUNDS.rx * 0.78);
      const ny = (py - WORLD_BOUNDS.centerY) / (WORLD_BOUNDS.ry * 0.72);
      const nz = pz / (WORLD_BOUNDS.rz * 0.78);
      const nDist = Math.hypot(nx, ny, nz);
      if (nDist > 0.74) {
        const push = (nDist - 0.74) * 52.0;
        fx -= (nx / nDist) * push;
        fy -= (ny / nDist) * push * 1.35;
        fz -= (nz / nDist) * push;
      }

      const fMag = Math.hypot(fx, fy, fz);
      const maxF = 10.5 + isStriking * 3.2;
      if (fMag > maxF) {
        fx = (fx / fMag) * maxF;
        fy = (fy / fMag) * maxF;
        fz = (fz / fMag) * maxF;
      }

      let vx = oldVx + fx * dt;
      let vy = clampJs(oldVy + fy * dt, -3.6, 3.6);
      let vz = oldVz + fz * dt;
      const targetSpeed = (7.2 + isStriking * 5.8) * predSpeedScale[p];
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
        (predators.swimPhase[p] + dt * (4.2 + isStriking * 3.8)) %
        (Math.PI * 2);
      predators.swimAmp[p] +=
        (0.72 + isStriking * 0.65 - predators.swimAmp[p]) *
        Math.min(1, dt * 3.8);

      predPosUniforms[p].set(
        predators.posX[p],
        predators.posY[p],
        predators.posZ[p],
        1,
      );
      predVelUniforms[p].set(
        predators.velX[p],
        predators.velY[p],
        predators.velZ[p],
        predators.scale[p],
      );
    }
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
    ping = 0;
    uReadB.value = 0;
    initBoidBuffer(boidData, maxBoids);
    (boidAttrB.array as Float32Array).set(boidData);
    boidAttrA.needsUpdate = true;
    boidAttrB.needsUpdate = true;
    resetPredators();
  };

  const dispose = () => {
    // Storage buffers are freed automatically when WebGPURenderer disposes
  };

  return {
    maxBoids,
    boidNodeA,
    boidNodeB,
    uReadB,
    stepComputePasses,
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
