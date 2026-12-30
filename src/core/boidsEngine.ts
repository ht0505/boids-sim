import {
  MAX_BOIDS,
  MAX_PREDATORS,
  MIN_BOIDS,
  MIN_PREDATORS,
  WORLD_BOUNDS,
} from '../constants/presets';
import type { BehaviorParams, Vec3 } from '../types/simulation';

const HASH_TABLE_SIZE = 8192;
const HASH_MASK = HASH_TABLE_SIZE - 1;
const MAX_NEIGHBOR_CHECKS = 48;
const PREDATOR_DANGER_RADIUS = 15.0;
const PREDATOR_DANGER_RADIUS_SQ =
  PREDATOR_DANGER_RADIUS * PREDATOR_DANGER_RADIUS;

function hashCell(cx: number, cy: number, cz: number): number {
  const h = (cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791);
  return h & HASH_MASK;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Pure TypeScript 3D Boids + predator steering engine.
 * Deliberately free of Three.js dependencies so it stays fast and testable.
 * Integrates continuous swimPhase, dynamic burst-and-glide swimAmp, and
 * signed lateral turnBend spine curvature for silky-smooth organic motion.
 */
export class BoidsEngine {
  public readonly maxBoids = MAX_BOIDS;
  public readonly maxPredators = MAX_PREDATORS;

  // Boid SoA buffers
  public readonly posX = new Float32Array(MAX_BOIDS);
  public readonly posY = new Float32Array(MAX_BOIDS);
  public readonly posZ = new Float32Array(MAX_BOIDS);

  public readonly velX = new Float32Array(MAX_BOIDS);
  public readonly velY = new Float32Array(MAX_BOIDS);
  public readonly velZ = new Float32Array(MAX_BOIDS);

  public readonly swimPhase = new Float32Array(MAX_BOIDS);
  public readonly swimAmp = new Float32Array(MAX_BOIDS);
  public readonly turnBend = new Float32Array(MAX_BOIDS);
  public readonly scale = new Float32Array(MAX_BOIDS);
  public readonly bank = new Float32Array(MAX_BOIDS);

  private readonly cadence = new Float32Array(MAX_BOIDS);

  // Scratch next-acceleration buffers for symmetric updates per tick
  private readonly accX = new Float32Array(MAX_BOIDS);
  private readonly accY = new Float32Array(MAX_BOIDS);
  private readonly accZ = new Float32Array(MAX_BOIDS);
  private readonly evadeIntensity = new Float32Array(MAX_BOIDS);

  // Predator SoA buffers
  public readonly predPosX = new Float32Array(MAX_PREDATORS);
  public readonly predPosY = new Float32Array(MAX_PREDATORS);
  public readonly predPosZ = new Float32Array(MAX_PREDATORS);

  public readonly predVelX = new Float32Array(MAX_PREDATORS);
  public readonly predVelY = new Float32Array(MAX_PREDATORS);
  public readonly predVelZ = new Float32Array(MAX_PREDATORS);

  public readonly predSwimPhase = new Float32Array(MAX_PREDATORS);
  public readonly predSwimAmp = new Float32Array(MAX_PREDATORS);
  public readonly predTurnBend = new Float32Array(MAX_PREDATORS);
  public readonly predScale = new Float32Array(MAX_PREDATORS);
  public readonly predBank = new Float32Array(MAX_PREDATORS);

  // Per-predator independent personality & patrol traits
  private readonly predOrbitDir = new Float32Array(MAX_PREDATORS);
  private readonly predOrbitFreq = new Float32Array(MAX_PREDATORS);
  private readonly predOrbitPhase = new Float32Array(MAX_PREDATORS);
  private readonly predOrbitRadius = new Float32Array(MAX_PREDATORS);
  private readonly predYBias = new Float32Array(MAX_PREDATORS);
  private readonly predStrikeFreq = new Float32Array(MAX_PREDATORS);
  private readonly predStrikePhase = new Float32Array(MAX_PREDATORS);
  private readonly predSpeedScale = new Float32Array(MAX_PREDATORS);
  private readonly predWanderFreq = new Float32Array(MAX_PREDATORS);
  private initialized = false;

  // Fixed-capacity spatial hash grid
  private readonly cellHead = new Int32Array(HASH_TABLE_SIZE);
  private readonly boidNext = new Int32Array(MAX_BOIDS);

  public boidCount = 550;
  public predatorCount = 1;
  public readonly schoolCenter: Vec3 = { x: 2, y: -1.5, z: 0 };

  private elapsed = 0;

  constructor(initialBoidCount = 550, initialPredatorCount = 1) {
    this.setCounts(initialBoidCount, initialPredatorCount);
    this.reset();
    this.initialized = true;
  }

  private assignPredatorTraits(p: number): void {
    this.predOrbitDir[p] = p % 2 === 0 ? 1 : -1;
    this.predOrbitFreq[p] = 0.18 + Math.random() * 0.2;
    this.predOrbitPhase[p] = (p / MAX_PREDATORS) * Math.PI * 2 + Math.random() * 1.1;
    this.predOrbitRadius[p] = 9.5 + Math.random() * 9.0;
    this.predYBias[p] = (Math.random() - 0.5) * 13.0;
    this.predStrikeFreq[p] = 0.32 + Math.random() * 0.36;
    this.predStrikePhase[p] = Math.random() * Math.PI * 2;
    this.predSpeedScale[p] = 0.88 + Math.random() * 0.3;
    this.predWanderFreq[p] = 0.17 + Math.random() * 0.24;
  }

  private spawnPredator(p: number, activeCount: number, isHeroReset = false): void {
    this.assignPredatorTraits(p);

    if (isHeroReset && p === 0) {
      this.predPosX[p] = -14.2;
      this.predPosY[p] = 2.4;
      this.predPosZ[p] = 10.5;
      this.predVelX[p] = 8.8;
      this.predVelY[p] = -0.5;
      this.predVelZ[p] = -1.8;
      this.predScale[p] = 1.12;
    } else {
      const cx = this.schoolCenter.x;
      const cy = this.schoolCenter.y;
      const cz = this.schoolCenter.z;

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
        const candY = clamp(
          cy + (Math.random() - 0.5) * 20,
          -14,
          14,
        );
        const candZ = cz + Math.sin(ang) * r;

        let minDistSq = Infinity;
        for (let q = 0; q < activeCount; q++) {
          if (q === p) continue;
          const dx = candX - this.predPosX[q];
          const dy = candY - this.predPosY[q];
          const dz = candZ - this.predPosZ[q];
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
        if (minDistSq >= 144) break; // >= 12 units away from every active predator
      }

      const dir = this.predOrbitDir[p];
      const spd = 8.4 * this.predSpeedScale[p];
      this.predPosX[p] = bestX;
      this.predPosY[p] = bestY;
      this.predPosZ[p] = bestZ;
      this.predVelX[p] = (-Math.sin(chosenAngle) * dir - Math.cos(chosenAngle) * 0.35) * spd;
      this.predVelY[p] = (Math.random() - 0.5) * 1.8;
      this.predVelZ[p] = (Math.cos(chosenAngle) * dir - Math.sin(chosenAngle) * 0.35) * spd;
      this.predScale[p] = p === 0 ? 1.12 : 0.86 + Math.random() * 0.28;
    }

    this.predSwimPhase[p] = Math.random() * Math.PI * 2;
    this.predSwimAmp[p] = 0.85 + Math.random() * 0.25;
    this.predTurnBend[p] = 0;
    this.predBank[p] = 0;
  }

  public setCounts(boidCount: number, predatorCount: number): void {
    const prevPred = this.predatorCount;
    const nextPred = clamp(
      Math.round(predatorCount),
      MIN_PREDATORS,
      MAX_PREDATORS,
    );
    this.boidCount = clamp(Math.round(boidCount), MIN_BOIDS, MAX_BOIDS);
    this.predatorCount = nextPred;

    if (this.initialized && nextPred > prevPred) {
      for (let p = prevPred; p < nextPred; p++) {
        this.spawnPredator(p, p, false);
      }
    }
  }

  public reset(): void {
    this.elapsed = 0;
    const centerX = 2;
    const centerY = WORLD_BOUNDS.centerY + 0.5;
    const centerZ = 0;

    for (let i = 0; i < MAX_BOIDS; i++) {
      const t = i / MAX_BOIDS;
      const angle = t * Math.PI * 2 * 19.0 + Math.random() * 0.42;
      const radialBand = Math.sqrt(Math.random());
      const radius = 8.5 + radialBand * 17.5;
      const archY = Math.sin(angle * 0.7) * 5.2 + (Math.random() - 0.5) * 10.5;

      const x = centerX + Math.cos(angle) * radius;
      const y = clamp(centerY + archY, -19, 17);
      const z = centerZ + Math.sin(angle) * radius * 0.84;

      this.posX[i] = x;
      this.posY[i] = y;
      this.posZ[i] = z;

      const speed = 11.2 + Math.random() * 4.2;
      const tx = Math.sin(angle);
      const tz = -Math.cos(angle);
      const ty = Math.cos(angle * 1.1) * 0.14 + (Math.random() - 0.5) * 0.14;
      const invLen = 1 / Math.hypot(tx, ty, tz);

      this.velX[i] = tx * invLen * speed;
      this.velY[i] = ty * invLen * speed;
      this.velZ[i] = tz * invLen * speed;

      this.swimPhase[i] = Math.random() * Math.PI * 2;
      this.swimAmp[i] = 0.88 + Math.random() * 0.24;
      this.turnBend[i] = 0;
      this.cadence[i] = 0.86 + Math.random() * 0.3;
      this.scale[i] = 0.84 + Math.random() * 0.34;
      this.bank[i] = 0;
      this.evadeIntensity[i] = 0;
    }

    this.schoolCenter.x = centerX;
    this.schoolCenter.y = centerY;
    this.schoolCenter.z = centerZ;

    // Hero Kampachi cruises prominently into the left-center midground; others spawn distinctly
    for (let p = 0; p < MAX_PREDATORS; p++) {
      this.spawnPredator(p, p, true);
    }
  }

  public step(rawDt: number, params: BehaviorParams): void {
    const dt = clamp(rawDt, 0.001, 0.05);
    this.elapsed += dt;

    const count = this.boidCount;
    const pCount = this.predatorCount;

    const worldVision = clamp(params.visionRadius * 0.3, 2.2, 20.0);
    const worldVisionSq = worldVision * worldVision;
    const sepRadius = Math.max(2.65, worldVision * 0.28);
    const sepRadiusSq = sepRadius * sepRadius;

    const baseMaxSpeed = Math.max(2.5, params.maxSpeed * 4.2);
    const minSpeed = baseMaxSpeed * 0.48;
    const maxForce = 20.0 + baseMaxSpeed * 1.15;

    const cellSize = clamp(worldVision, 5.0, 20.0);
    const invCellSize = 1 / cellSize;

    // 1. Rebuild spatial hash grid (zero allocations)
    this.cellHead.fill(-1);
    for (let i = 0; i < count; i++) {
      const cx = Math.floor(this.posX[i] * invCellSize);
      const cy = Math.floor(this.posY[i] * invCellSize);
      const cz = Math.floor(this.posZ[i] * invCellSize);
      const h = hashCell(cx, cy, cz);
      this.boidNext[i] = this.cellHead[h];
      this.cellHead[h] = i;
    }

    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    for (let i = 0; i < count; i++) {
      sumX += this.posX[i];
      sumY += this.posY[i];
      sumZ += this.posZ[i];
    }
    const instCenterX = count > 0 ? sumX / count : 0;
    const instCenterY = count > 0 ? sumY / count : WORLD_BOUNDS.centerY;
    const instCenterZ = count > 0 ? sumZ / count : 0;

    const centerLerp = 1 - Math.exp(-3.0 * dt);
    this.schoolCenter.x += (instCenterX - this.schoolCenter.x) * centerLerp;
    this.schoolCenter.y += (instCenterY - this.schoolCenter.y) * centerLerp;
    this.schoolCenter.z += (instCenterZ - this.schoolCenter.z) * centerLerp;

    const rx = WORLD_BOUNDS.rx;
    const ry = WORLD_BOUNDS.ry;
    const rz = WORLD_BOUNDS.rz;
    const cyWorld = WORLD_BOUNDS.centerY;

    const swirlStrength =
      params.cohesion > 0.2 ? clamp(params.cohesion * 3.6, 0, 8.6) : 0;

    // 2. Compute organic steering forces with forward-biased vision
    for (let i = 0; i < count; i++) {
      const px = this.posX[i];
      const py = this.posY[i];
      const pz = this.posZ[i];
      const vx = this.velX[i];
      const vy = this.velY[i];
      const vz = this.velZ[i];
      const vLen = Math.hypot(vx, vy, vz) || 1;
      const fxDir = vx / vLen;
      const fyDir = vy / vLen;
      const fzDir = vz / vLen;

      const gx = Math.floor(px * invCellSize);
      const gy = Math.floor(py * invCellSize);
      const gz = Math.floor(pz * invCellSize);

      let sepX = 0;
      let sepY = 0;
      let sepZ = 0;
      let sepCount = 0;

      let aliX = 0;
      let aliY = 0;
      let aliZ = 0;

      let cohX = 0;
      let cohY = 0;
      let cohZ = 0;
      let neighborCount = 0;

      for (let ox = -1; ox <= 1 && neighborCount < MAX_NEIGHBOR_CHECKS; ox++) {
        for (
          let oy = -1;
          oy <= 1 && neighborCount < MAX_NEIGHBOR_CHECKS;
          oy++
        ) {
          for (
            let oz = -1;
            oz <= 1 && neighborCount < MAX_NEIGHBOR_CHECKS;
            oz++
          ) {
            let j = this.cellHead[hashCell(gx + ox, gy + oy, gz + oz)];
            while (j !== -1 && neighborCount < MAX_NEIGHBOR_CHECKS) {
              if (j !== i) {
                const dx = px - this.posX[j];
                const dy = py - this.posY[j];
                const dz = pz - this.posZ[j];
                const distSq = dx * dx + dy * dy + dz * dz;

                if (distSq > 0.00001 && distSq < worldVisionSq) {
                  const dist = Math.sqrt(distSq);
                  const invDist = 1 / dist;

                  if (distSq < sepRadiusSq) {
                    const falloff = invDist * (1 - dist / sepRadius);
                    sepX += dx * invDist * (invDist + falloff * 1.45);
                    sepY += dy * invDist * (invDist + falloff * 1.45);
                    sepZ += dz * invDist * (invDist + falloff * 1.45);
                    sepCount++;
                  }

                  // Forward-biased FOV makes turns ripple naturally like waves across the school
                  const toNeighborDot =
                    -(dx * fxDir + dy * fyDir + dz * fzDir) * invDist;
                  if (toNeighborDot > -0.55) {
                    aliX += this.velX[j];
                    aliY += this.velY[j];
                    aliZ += this.velZ[j];

                    cohX += this.posX[j];
                    cohY += this.posY[j];
                    cohZ += this.posZ[j];
                    neighborCount++;
                  }
                }
              }
              j = this.boidNext[j];
            }
          }
        }
      }

      let fx = 0;
      let fy = 0;
      let fz = 0;

      if (sepCount > 0) {
        const invS = 1 / sepCount;
        fx += sepX * invS * params.separation * 13.5;
        fy += sepY * invS * params.separation * 13.5;
        fz += sepZ * invS * params.separation * 13.5;
      }

      if (neighborCount > 0) {
        const invN = 1 / neighborCount;
        const avgVx = aliX * invN;
        const avgVy = aliY * invN;
        const avgVz = aliZ * invN;
        fx += (avgVx - vx) * params.alignment * 1.65;
        fy += (avgVy - vy) * params.alignment * 1.45;
        fz += (avgVz - vz) * params.alignment * 1.65;

        const toCx = cohX * invN - px;
        const toCy = cohY * invN - py;
        const toCz = cohZ * invN - pz;
        const cLen = Math.hypot(toCx, toCy, toCz);
        if (cLen > 0.001) {
          fx += (toCx / cLen) * params.cohesion * 10.8;
          fy += (toCy / cLen) * params.cohesion * 9.5;
          fz += (toCz / cLen) * params.cohesion * 10.8;
        }
      }

      if (swirlStrength > 0) {
        const relX = px - instCenterX;
        const relY = py - instCenterY;
        const relZ = pz - instCenterZ;
        const horizDist = Math.hypot(relX, relZ);

        const pull = horizDist > 19 ? (horizDist - 19) * 0.42 : 0;
        if (horizDist > 0.1) {
          const invH = 1 / horizDist;
          fx += relZ * invH * swirlStrength;
          fz += -relX * invH * swirlStrength;
          fx -= relX * invH * pull * params.cohesion;
          fz -= relZ * invH * pull * params.cohesion;
        }
        fy -= relY * 0.25 * params.cohesion;
      }

      // Fountain / flash-expansion predator evasion
      let maxEvade = 0;
      if (pCount > 0 && params.avoidPredator > 0) {
        for (let p = 0; p < pCount; p++) {
          const dx = px - this.predPosX[p];
          const dy = py - this.predPosY[p];
          const dz = pz - this.predPosZ[p];
          const distSq = dx * dx + dy * dy + dz * dz;

          if (distSq < PREDATOR_DANGER_RADIUS_SQ && distSq > 0.0001) {
            const dist = Math.sqrt(distSq);
            const urgency = 1 - dist / PREDATOR_DANGER_RADIUS;
            const urgencySq = urgency * urgency;
            const invD = 1 / dist;

            const pvx = this.predVelX[p];
            const pvz = this.predVelZ[p];
            const cross = dx * pvz - dz * pvx;
            const lateralSign = cross >= 0 ? 1 : -1;
            const latX = -pvz * lateralSign;
            const latZ = pvx * lateralSign;
            const latLen = Math.hypot(latX, latZ) || 1;

            const weight = (0.48 + urgencySq * 2.25) * params.avoidPredator;
            fx += (dx * invD * 0.65 + (latX / latLen) * 0.56) * weight * 28.0;
            fy += dy * invD * weight * 22.0;
            fz += (dz * invD * 0.65 + (latZ / latLen) * 0.56) * weight * 28.0;

            if (urgency > maxEvade) maxEvade = urgency;
          }
        }
      }
      this.evadeIntensity[i] = maxEvade;

      // Soft ellipsoidal boundary containment
      const nx = px / rx;
      const ny = (py - cyWorld) / ry;
      const nz = pz / rz;
      const normDist = Math.hypot(nx, ny, nz);
      if (normDist > 0.72) {
        const push = (normDist - 0.72) * (normDist - 0.72) * 82.0;
        const invND = 1 / normDist;
        fx -= nx * invND * push;
        fy -= ny * invND * push * 1.45;
        fz -= nz * invND * push;
      }

      const forceMag = Math.hypot(fx, fy, fz);
      const allowedForce = maxForce * (1 + maxEvade * 1.55);
      if (forceMag > allowedForce) {
        const s = allowedForce / forceMag;
        fx *= s;
        fy *= s;
        fz *= s;
      }

      this.accX[i] = fx;
      this.accY[i] = fy;
      this.accZ[i] = fz;
    }

    // 3. Integrate position, pitch-damped velocity, continuous swimPhase, swimAmp, and turnBend
    const maxPitchTan = Math.tan(0.42);
    for (let i = 0; i < count; i++) {
      const oldVx = this.velX[i];
      const oldVy = this.velY[i];
      const oldVz = this.velZ[i];

      let vx = oldVx + this.accX[i] * dt;
      let vy = oldVy + this.accY[i] * dt;
      let vz = oldVz + this.accZ[i] * dt;

      const hSpeed = Math.hypot(vx, vz) || 0.001;
      const maxVy = hSpeed * maxPitchTan;
      if (vy > maxVy) vy = maxVy + (vy - maxVy) * 0.2;
      else if (vy < -maxVy) vy = -maxVy + (vy + maxVy) * 0.2;
      vy = oldVy + (vy - oldVy) * Math.min(1, dt * 7.5);

      const evade = this.evadeIntensity[i];
      const allowedMaxSpeed = baseMaxSpeed * (1 + evade * 0.55);
      const speed = Math.hypot(vx, vy, vz);
      if (speed > allowedMaxSpeed) {
        const s = allowedMaxSpeed / speed;
        vx *= s;
        vy *= s;
        vz *= s;
      } else if (speed < minSpeed) {
        if (speed > 0.001) {
          const s = minSpeed / speed;
          vx *= s;
          vy *= s;
          vz *= s;
        } else {
          vx = minSpeed;
          vy = 0;
          vz = 0;
        }
      }

      this.velX[i] = vx;
      this.velY[i] = vy;
      this.velZ[i] = vz;

      this.posX[i] += vx * dt;
      this.posY[i] = clamp(this.posY[i] + vy * dt, -26, 26);
      this.posZ[i] += vz * dt;

      // Signed turn angular rate drives banking roll AND spine curvature (turnBend)
      const oldH = Math.hypot(oldVx, oldVz) || 1;
      const newH = Math.hypot(vx, vz) || 1;
      const sinTurn = (oldVx * vz - oldVz * vx) / (oldH * newH);
      const angularRate = sinTurn / dt;

      const targetBank = clamp(angularRate * 0.22, -0.52, 0.52);
      this.bank[i] += (targetBank - this.bank[i]) * Math.min(1, dt * 5.8);

      const targetBend = clamp(-angularRate * 0.28, -1.0, 1.0);
      this.turnBend[i] +=
        (targetBend - this.turnBend[i]) * Math.min(1, dt * 8.0);

      // Burst-and-glide amplitude + continuous phase integration (zero jitter!)
      const finalSpeed = Math.hypot(vx, vy, vz);
      const speedNorm = clamp(finalSpeed / 16.0, 0.35, 1.65);
      const glideWave =
        0.82 +
        0.18 * Math.sin(this.elapsed * 2.1 * this.cadence[i] + i * 0.73);
      const targetFreq = (8.8 + speedNorm * 4.4 + evade * 6.5) * this.cadence[i];
      this.swimPhase[i] =
        (this.swimPhase[i] + dt * targetFreq) % (Math.PI * 2);

      const targetAmp = clamp(
        (0.68 + speedNorm * 0.34) * glideWave + evade * 0.52,
        0.48,
        1.75,
      );
      this.swimAmp[i] += (targetAmp - this.swimAmp[i]) * Math.min(1, dt * 6.0);
    }

    // 4. Update predators (majestic Kampachi hunting cycles)
    this.updatePredators(dt, instCenterX, instCenterY, instCenterZ);
  }

  private updatePredators(
    dt: number,
    schoolX: number,
    schoolY: number,
    schoolZ: number,
  ): void {
    const pCount = this.predatorCount;
    const bCount = this.boidCount;

    for (let p = 0; p < pCount; p++) {
      const px = this.predPosX[p];
      const py = this.predPosY[p];
      const pz = this.predPosZ[p];
      const oldVx = this.predVelX[p];
      const oldVy = this.predVelY[p];
      const oldVz = this.predVelZ[p];

      // Independent cyclic hunt rhythm: each Kampachi stalks, strikes, and glides differently
      const cycle = Math.sin(
        this.elapsed * this.predStrikeFreq[p] + this.predStrikePhase[p],
      );
      const isStriking = clamp((cycle - 0.15) / 0.85, 0, 1);

      let targetX = schoolX;
      let targetY = schoolY;
      let targetZ = schoolZ;

      const patrolAngle =
        this.elapsed * this.predOrbitFreq[p] * this.predOrbitDir[p] +
        this.predOrbitPhase[p];
      const orbitRadius =
        this.predOrbitRadius[p] * (1 - isStriking * 0.72) +
        Math.sin(this.elapsed * this.predWanderFreq[p] + p * 1.9) * 3.5;
      const depthBob =
        this.predYBias[p] * (1 - isStriking * 0.45) +
        Math.sin(patrolAngle * 0.72 + this.predStrikePhase[p]) * 4.5;

      if (bCount > 0) {
        const stride = Math.max(1, Math.floor(bCount / 90));
        let bestDistSq = Infinity;
        let nearX = schoolX;
        let nearY = schoolY;
        let nearZ = schoolZ;

        // Distinct prey-sector bias so predators pick different parts of the school
        const sectorAngle = patrolAngle + p * 1.3;
        const focusX = schoolX + Math.cos(sectorAngle) * 10.0;
        const focusY = schoolY + this.predYBias[p] * 0.6;
        const focusZ = schoolZ + Math.sin(sectorAngle) * 10.0;

        for (let i = p % stride; i < bCount; i += stride) {
          const dx = this.posX[i] - (px * 0.55 + focusX * 0.45);
          const dy = this.posY[i] - (py * 0.55 + focusY * 0.45);
          const dz = this.posZ[i] - (pz * 0.55 + focusZ * 0.45);
          const dSq = dx * dx + dy * dy + dz * dz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            nearX = this.posX[i];
            nearY = this.posY[i];
            nearZ = this.posZ[i];
          }
        }

        targetX =
          nearX * (0.38 + isStriking * 0.36) +
          schoolX * (0.62 - isStriking * 0.36) +
          Math.cos(patrolAngle) * orbitRadius;
        targetY = nearY * 0.38 + schoolY * 0.62 + depthBob;
        targetZ =
          nearZ * (0.38 + isStriking * 0.36) +
          schoolZ * (0.62 - isStriking * 0.36) +
          Math.sin(patrolAngle) * orbitRadius;
      }

      let fx = 0;
      let fy = 0;
      let fz = 0;

      const toTx = targetX - px;
      const toTy = targetY - py;
      const toTz = targetZ - pz;
      const tDist = Math.hypot(toTx, toTy, toTz);
      if (tDist > 0.01) {
        const chaseGain = (8.6 + isStriking * 5.2) * this.predSpeedScale[p];
        fx += (toTx / tDist) * chaseGain;
        fy += (toTy / tDist) * chaseGain * 0.65;
        fz += (toTz / tDist) * chaseGain;
      }

      // Strong predator-predator separation prevents clumping/mirroring
      for (let q = 0; q < pCount; q++) {
        if (q === p) continue;
        const dx = px - this.predPosX[q];
        const dy = py - this.predPosY[q];
        const dz = pz - this.predPosZ[q];
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < 196 && dSq > 0.001) {
          const d = Math.sqrt(dSq);
          const repulse = (1 - d / 14) * 36.0;
          fx += (dx / d) * repulse;
          fy += (dy / d) * repulse;
          fz += (dz / d) * repulse;
        }
      }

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

      const forceMag = Math.hypot(fx, fy, fz);
      const maxPredForce = 10.5 + isStriking * 3.2;
      if (forceMag > maxPredForce) {
        const s = maxPredForce / forceMag;
        fx *= s;
        fy *= s;
        fz *= s;
      }

      let vx = oldVx + fx * dt;
      let vy = oldVy + fy * dt;
      let vz = oldVz + fz * dt;

      const targetSpeed = (7.2 + isStriking * 5.8) * this.predSpeedScale[p];
      const speed = Math.hypot(vx, vy, vz);
      if (speed > 0.001) {
        const blendedSpeed = speed + (targetSpeed - speed) * Math.min(1, dt * 2.6);
        const s = blendedSpeed / speed;
        vx *= s;
        vy *= s;
        vz *= s;
      } else {
        vx = targetSpeed;
        vy = 0;
        vz = 0;
      }

      vy = clamp(vy, -3.6, 3.6);

      this.predVelX[p] = vx;
      this.predVelY[p] = vy;
      this.predVelZ[p] = vz;

      this.predPosX[p] = px + vx * dt;
      this.predPosY[p] = clamp(py + vy * dt, -18, 18);
      this.predPosZ[p] = pz + vz * dt;

      const oldH = Math.hypot(oldVx, oldVz) || 1;
      const newH = Math.hypot(vx, vz) || 1;
      const sinTurn = (oldVx * vz - oldVz * vx) / (oldH * newH);
      const angularRate = sinTurn / dt;

      const targetBank = clamp(angularRate * 0.28, -0.44, 0.44);
      this.predBank[p] +=
        (targetBank - this.predBank[p]) * Math.min(1, dt * 4.2);

      const targetBend = clamp(-angularRate * 0.36, -1.0, 1.0);
      this.predTurnBend[p] +=
        (targetBend - this.predTurnBend[p]) * Math.min(1, dt * 5.5);

      const freq = 4.2 + isStriking * 3.8;
      this.predSwimPhase[p] =
        (this.predSwimPhase[p] + dt * freq) % (Math.PI * 2);

      const targetAmp = 0.72 + isStriking * 0.65;
      this.predSwimAmp[p] +=
        (targetAmp - this.predSwimAmp[p]) * Math.min(1, dt * 3.8);
    }
  }
}
