import {
  MAX_PREDATORS,
  MIN_PREDATORS,
  WORLD_BOUNDS,
} from '../constants/presets';
import type { Vec3 } from '../types/simulation';

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export type PreyTargetSampler = (
  predatorIndex: number,
  searchX: number,
  searchY: number,
  searchZ: number,
  out: Vec3,
) => boolean;

/**
 * Pure TypeScript predator steering engine shared between CPU (WebGL2) and
 * compute-shader (WebGPU) simulation paths.
 */
export class PredatorAI {
  public readonly maxPredators = MAX_PREDATORS;

  // Predator SoA buffers (allocated once for stable references)
  public readonly posX = new Float32Array(MAX_PREDATORS);
  public readonly posY = new Float32Array(MAX_PREDATORS);
  public readonly posZ = new Float32Array(MAX_PREDATORS);

  public readonly velX = new Float32Array(MAX_PREDATORS);
  public readonly velY = new Float32Array(MAX_PREDATORS);
  public readonly velZ = new Float32Array(MAX_PREDATORS);

  public readonly swimPhase = new Float32Array(MAX_PREDATORS);
  public readonly swimAmp = new Float32Array(MAX_PREDATORS);
  public readonly turnBend = new Float32Array(MAX_PREDATORS);
  public readonly scale = new Float32Array(MAX_PREDATORS);
  public readonly bank = new Float32Array(MAX_PREDATORS);

  // Per-predator independent personality & patrol traits
  private readonly orbitDir = new Float32Array(MAX_PREDATORS);
  private readonly orbitFreq = new Float32Array(MAX_PREDATORS);
  private readonly orbitPhase = new Float32Array(MAX_PREDATORS);
  private readonly orbitRadius = new Float32Array(MAX_PREDATORS);
  private readonly yBias = new Float32Array(MAX_PREDATORS);
  private readonly strikeFreq = new Float32Array(MAX_PREDATORS);
  private readonly strikePhase = new Float32Array(MAX_PREDATORS);
  private readonly speedScale = new Float32Array(MAX_PREDATORS);
  private readonly wanderFreq = new Float32Array(MAX_PREDATORS);

  private readonly targetScratch: Vec3 = { x: 0, y: 0, z: 0 };

  public count = 1;

  constructor(
    initialCount = 1,
    initialSchoolCenter: Vec3 = { x: 2, y: WORLD_BOUNDS.centerY + 0.5, z: 0 },
  ) {
    this.count = clamp(
      Math.round(initialCount),
      MIN_PREDATORS,
      MAX_PREDATORS,
    );
    this.reset(initialSchoolCenter);
  }

  private assignPredatorTraits(p: number): void {
    this.orbitDir[p] = p % 2 === 0 ? 1 : -1;
    this.orbitFreq[p] = 0.18 + Math.random() * 0.2;
    this.orbitPhase[p] = (p / MAX_PREDATORS) * Math.PI * 2 + Math.random() * 1.1;
    this.orbitRadius[p] = 9.5 + Math.random() * 9.0;
    this.yBias[p] = (Math.random() - 0.5) * 13.0;
    this.strikeFreq[p] = 0.32 + Math.random() * 0.36;
    this.strikePhase[p] = Math.random() * Math.PI * 2;
    this.speedScale[p] = 0.88 + Math.random() * 0.3;
    this.wanderFreq[p] = 0.17 + Math.random() * 0.24;
  }

  private spawnPredator(
    p: number,
    activeCount: number,
    schoolCenter: Vec3,
    isHeroReset = false,
  ): void {
    this.assignPredatorTraits(p);

    if (isHeroReset && p === 0) {
      this.posX[p] = -14.2;
      this.posY[p] = 2.4;
      this.posZ[p] = 10.5;
      this.velX[p] = 8.8;
      this.velY[p] = -0.5;
      this.velZ[p] = -1.8;
      this.scale[p] = 1.12;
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
        const candY = clamp(
          cy + (Math.random() - 0.5) * 20,
          -14,
          14,
        );
        const candZ = cz + Math.sin(ang) * r;

        let minDistSq = Infinity;
        for (let q = 0; q < activeCount; q++) {
          if (q === p) continue;
          const dx = candX - this.posX[q];
          const dy = candY - this.posY[q];
          const dz = candZ - this.posZ[q];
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

      const dir = this.orbitDir[p];
      const spd = 8.4 * this.speedScale[p];
      this.posX[p] = bestX;
      this.posY[p] = bestY;
      this.posZ[p] = bestZ;
      this.velX[p] = (-Math.sin(chosenAngle) * dir - Math.cos(chosenAngle) * 0.35) * spd;
      this.velY[p] = (Math.random() - 0.5) * 1.8;
      this.velZ[p] = (Math.cos(chosenAngle) * dir - Math.sin(chosenAngle) * 0.35) * spd;
      this.scale[p] = p === 0 ? 1.12 : 0.86 + Math.random() * 0.28;
    }

    this.swimPhase[p] = Math.random() * Math.PI * 2;
    this.swimAmp[p] = 0.85 + Math.random() * 0.25;
    this.turnBend[p] = 0;
    this.bank[p] = 0;
  }

  public setCount(nextCount: number, schoolCenter: Vec3): number {
    const prev = this.count;
    const next = clamp(Math.round(nextCount), MIN_PREDATORS, MAX_PREDATORS);
    this.count = next;

    if (next > prev) {
      for (let p = prev; p < next; p++) {
        this.spawnPredator(p, p, schoolCenter, false);
      }
    }

    return next;
  }

  public reset(schoolCenter: Vec3): void {
    for (let p = 0; p < MAX_PREDATORS; p++) {
      this.spawnPredator(p, p, schoolCenter, true);
    }
  }

  public step(
    rawDt: number,
    elapsed: number,
    schoolCenter: Vec3,
    sampleTarget?: PreyTargetSampler,
  ): void {
    const dt = clamp(rawDt, 0.001, 0.05);
    const pCount = this.count;

    for (let p = 0; p < pCount; p++) {
      const px = this.posX[p];
      const py = this.posY[p];
      const pz = this.posZ[p];
      const oldVx = this.velX[p];
      const oldVy = this.velY[p];
      const oldVz = this.velZ[p];

      // Independent cyclic hunt rhythm: each Kampachi stalks, strikes, and glides differently
      const cycle = Math.sin(
        elapsed * this.strikeFreq[p] + this.strikePhase[p],
      );
      const isStriking = clamp((cycle - 0.15) / 0.85, 0, 1);

      const patrolAngle =
        elapsed * this.orbitFreq[p] * this.orbitDir[p] + this.orbitPhase[p];
      const orbitRadius =
        this.orbitRadius[p] * (1 - isStriking * 0.72) +
        Math.sin(elapsed * this.wanderFreq[p] + p * 1.9) * 3.5;
      const depthBob =
        this.yBias[p] * (1 - isStriking * 0.45) +
        Math.sin(patrolAngle * 0.72 + this.strikePhase[p]) * 4.5;

      // Distinct prey-sector bias so predators pick different parts of the school
      const sectorAngle = patrolAngle + p * 1.3;
      const focusX = schoolCenter.x + Math.cos(sectorAngle) * 10.0;
      const focusY = schoolCenter.y + this.yBias[p] * 0.6;
      const focusZ = schoolCenter.z + Math.sin(sectorAngle) * 10.0;

      let nearX = schoolCenter.x;
      let nearY = schoolCenter.y;
      let nearZ = schoolCenter.z;

      if (sampleTarget) {
        const searchX = px * 0.55 + focusX * 0.45;
        const searchY = py * 0.55 + focusY * 0.45;
        const searchZ = pz * 0.55 + focusZ * 0.45;
        if (sampleTarget(p, searchX, searchY, searchZ, this.targetScratch)) {
          nearX = this.targetScratch.x;
          nearY = this.targetScratch.y;
          nearZ = this.targetScratch.z;
        }
      }

      const nearW = 0.38 + isStriking * 0.36;
      const targetX =
        nearX * nearW +
        schoolCenter.x * (1 - nearW) +
        Math.cos(patrolAngle) * orbitRadius;
      const targetY = nearY * 0.38 + schoolCenter.y * 0.62 + depthBob;
      const targetZ =
        nearZ * nearW +
        schoolCenter.z * (1 - nearW) +
        Math.sin(patrolAngle) * orbitRadius;

      let fx = 0;
      let fy = 0;
      let fz = 0;

      const toTx = targetX - px;
      const toTy = targetY - py;
      const toTz = targetZ - pz;
      const tDist = Math.hypot(toTx, toTy, toTz);
      if (tDist > 0.01) {
        const chaseGain = (8.6 + isStriking * 5.2) * this.speedScale[p];
        fx += (toTx / tDist) * chaseGain;
        fy += (toTy / tDist) * chaseGain * 0.65;
        fz += (toTz / tDist) * chaseGain;
      }

      // Strong predator-predator separation prevents clumping/mirroring
      for (let q = 0; q < pCount; q++) {
        if (q === p) continue;
        const dx = px - this.posX[q];
        const dy = py - this.posY[q];
        const dz = pz - this.posZ[q];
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

      const targetSpeed = (7.2 + isStriking * 5.8) * this.speedScale[p];
      const speed = Math.hypot(vx, vy, vz);
      if (speed > 0.001) {
        const blendedSpeed =
          speed + (targetSpeed - speed) * Math.min(1, dt * 2.6);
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

      this.velX[p] = vx;
      this.velY[p] = vy;
      this.velZ[p] = vz;

      this.posX[p] = px + vx * dt;
      this.posY[p] = clamp(py + vy * dt, -18, 18);
      this.posZ[p] = pz + vz * dt;

      const oldH = Math.hypot(oldVx, oldVz) || 1;
      const newH = Math.hypot(vx, vz) || 1;
      const sinTurn = (oldVx * vz - oldVz * vx) / (oldH * newH);
      const angularRate = sinTurn / dt;

      const targetBank = clamp(angularRate * 0.28, -0.44, 0.44);
      this.bank[p] += (targetBank - this.bank[p]) * Math.min(1, dt * 4.2);

      const targetBend = clamp(-angularRate * 0.36, -1.0, 1.0);
      this.turnBend[p] +=
        (targetBend - this.turnBend[p]) * Math.min(1, dt * 5.5);

      const freq = 4.2 + isStriking * 3.8;
      this.swimPhase[p] = (this.swimPhase[p] + dt * freq) % (Math.PI * 2);

      const targetAmp = 0.72 + isStriking * 0.65;
      this.swimAmp[p] += (targetAmp - this.swimAmp[p]) * Math.min(1, dt * 3.8);
    }
  }
}
