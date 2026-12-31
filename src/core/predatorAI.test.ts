import { describe, expect, it, vi } from 'vitest';
import {
  MAX_PREDATORS,
  MIN_PREDATORS,
  WORLD_BOUNDS,
} from '../constants/presets';
import type { Vec3 } from '../types/simulation';
import { PredatorAI } from './predatorAI';

const DEFAULT_CENTER: Vec3 = { x: 2, y: WORLD_BOUNDS.centerY + 0.5, z: 0 };

describe('PredatorAI', () => {
  it('sets hero predator 0 pose on reset', () => {
    const ai = new PredatorAI(3, DEFAULT_CENTER);

    expect(ai.posX[0]).toBeCloseTo(-14.2, 5);
    expect(ai.posY[0]).toBeCloseTo(2.4, 5);
    expect(ai.posZ[0]).toBeCloseTo(10.5, 5);
    expect(ai.velX[0]).toBeCloseTo(8.8, 5);
    expect(ai.velY[0]).toBeCloseTo(-0.5, 5);
    expect(ai.velZ[0]).toBeCloseTo(-1.8, 5);
    expect(ai.scale[0]).toBeCloseTo(1.12, 5);
    expect(ai.turnBend[0]).toBe(0);
    expect(ai.bank[0]).toBe(0);

    // Mutate then reset and confirm hero pose is restored
    ai.posX[0] = 99;
    ai.velY[0] = 5;
    ai.turnBend[0] = 0.9;
    ai.bank[0] = -0.3;
    ai.reset(DEFAULT_CENTER);

    expect(ai.posX[0]).toBeCloseTo(-14.2, 5);
    expect(ai.posY[0]).toBeCloseTo(2.4, 5);
    expect(ai.posZ[0]).toBeCloseTo(10.5, 5);
    expect(ai.velX[0]).toBeCloseTo(8.8, 5);
    expect(ai.velY[0]).toBeCloseTo(-0.5, 5);
    expect(ai.velZ[0]).toBeCloseTo(-1.8, 5);
    expect(ai.turnBend[0]).toBe(0);
    expect(ai.bank[0]).toBe(0);
  });

  it('steps smoothly with finite values in zero-callback patrol mode', () => {
    const ai = new PredatorAI(3, DEFAULT_CENTER);
    let elapsed = 0;

    for (let i = 0; i < 120; i++) {
      const prevX = ai.posX[0];
      const prevY = ai.posY[0];
      const prevZ = ai.posZ[0];
      const dt = 1 / 60;
      elapsed += dt;
      ai.step(dt, elapsed, DEFAULT_CENTER);

      for (let p = 0; p < ai.count; p++) {
        expect(Number.isFinite(ai.posX[p])).toBe(true);
        expect(Number.isFinite(ai.posY[p])).toBe(true);
        expect(Number.isFinite(ai.posZ[p])).toBe(true);
        expect(Number.isFinite(ai.velX[p])).toBe(true);
        expect(Number.isFinite(ai.velY[p])).toBe(true);
        expect(Number.isFinite(ai.velZ[p])).toBe(true);
        expect(Number.isFinite(ai.swimPhase[p])).toBe(true);
        expect(Number.isFinite(ai.swimAmp[p])).toBe(true);
        expect(Number.isFinite(ai.turnBend[p])).toBe(true);
        expect(Number.isFinite(ai.bank[p])).toBe(true);
        expect(ai.swimPhase[p]).toBeGreaterThanOrEqual(0);
        expect(ai.swimPhase[p]).toBeLessThan(Math.PI * 2);
        expect(ai.turnBend[p]).toBeGreaterThanOrEqual(-1);
        expect(ai.turnBend[p]).toBeLessThanOrEqual(1);
        expect(ai.bank[p]).toBeGreaterThanOrEqual(-0.44);
        expect(ai.bank[p]).toBeLessThanOrEqual(0.44);
      }

      const stepDist = Math.hypot(
        ai.posX[0] - prevX,
        ai.posY[0] - prevY,
        ai.posZ[0] - prevZ,
      );
      expect(stepDist).toBeGreaterThan(0);
      expect(stepDist).toBeLessThan(1.0);
    }
  });

  it('pulls predator toward sampled prey when sampleTarget returns true', () => {
    const aiNoTarget = new PredatorAI(1, DEFAULT_CENTER);
    const aiWithTarget = new PredatorAI(1, DEFAULT_CENTER);

    // Sync initial state identically
    aiWithTarget.posX[0] = aiNoTarget.posX[0];
    aiWithTarget.posY[0] = aiNoTarget.posY[0];
    aiWithTarget.posZ[0] = aiNoTarget.posZ[0];
    aiWithTarget.velX[0] = 0;
    aiWithTarget.velY[0] = 0;
    aiWithTarget.velZ[0] = 0;
    aiNoTarget.velX[0] = 0;
    aiNoTarget.velY[0] = 0;
    aiNoTarget.velZ[0] = 0;

    // Place a decoy prey far in +Z direction
    const preyZ = 120;
    const sampler = vi.fn(
      (
        _predatorIndex: number,
        _searchX: number,
        _searchY: number,
        _searchZ: number,
        out: Vec3,
      ) => {
        out.x = DEFAULT_CENTER.x;
        out.y = DEFAULT_CENTER.y;
        out.z = preyZ;
        return true;
      },
    );

    let elapsed = 0;
    for (let i = 0; i < 40; i++) {
      elapsed += 0.016;
      aiNoTarget.step(0.016, elapsed, DEFAULT_CENTER);
      aiWithTarget.step(0.016, elapsed, DEFAULT_CENTER, sampler);
    }

    expect(sampler).toHaveBeenCalledTimes(40);
    expect(sampler.mock.calls[0][0]).toBe(0);
    expect(aiWithTarget.posZ[0]).toBeGreaterThan(aiNoTarget.posZ[0]);
  });

  it('clamps setCount to [MIN_PREDATORS, MAX_PREDATORS] and separates added predators', () => {
    const ai = new PredatorAI(1, DEFAULT_CENTER);

    expect(ai.setCount(-5, DEFAULT_CENTER)).toBe(MIN_PREDATORS);
    expect(ai.count).toBe(MIN_PREDATORS);

    expect(ai.setCount(999, DEFAULT_CENTER)).toBe(MAX_PREDATORS);
    expect(ai.count).toBe(MAX_PREDATORS);

    // Every newly spawned predator should be well-placed around schoolCenter
    for (let p = 0; p < MAX_PREDATORS; p++) {
      expect(Number.isFinite(ai.posX[p])).toBe(true);
      expect(Number.isFinite(ai.posY[p])).toBe(true);
      expect(Number.isFinite(ai.posZ[p])).toBe(true);
      expect(ai.posY[p]).toBeGreaterThanOrEqual(-14);
      expect(ai.posY[p]).toBeLessThanOrEqual(14);
    }

    // Adding from 1 to 2 should keep the new predator separated from predator 0
    ai.reset(DEFAULT_CENTER);
    ai.setCount(1, DEFAULT_CENTER);
    ai.setCount(2, DEFAULT_CENTER);
    const dist = Math.hypot(
      ai.posX[1] - ai.posX[0],
      ai.posY[1] - ai.posY[0],
      ai.posZ[1] - ai.posZ[0],
    );
    expect(dist).toBeGreaterThanOrEqual(12);
  });

  it('clamps vy to [-3.6, 3.6] after speed blending and posY to [-18, 18]', () => {
    const ai = new PredatorAI(1, DEFAULT_CENTER);
    ai.posY[0] = 17.99;
    ai.velX[0] = 0;
    ai.velY[0] = 30;
    ai.velZ[0] = 0;

    ai.step(0.05, 0, { x: 0, y: 100, z: 0 });
    expect(ai.velY[0]).toBeLessThanOrEqual(3.6);
    expect(ai.velY[0]).toBeGreaterThanOrEqual(-3.6);
    expect(ai.posY[0]).toBeLessThanOrEqual(18);
    expect(ai.posY[0]).toBeGreaterThanOrEqual(-18);

    ai.posY[0] = -17.99;
    ai.velX[0] = 0;
    ai.velY[0] = -30;
    ai.velZ[0] = 0;

    ai.step(0.05, 0, { x: 0, y: -100, z: 0 });
    expect(ai.velY[0]).toBeLessThanOrEqual(3.6);
    expect(ai.velY[0]).toBeGreaterThanOrEqual(-3.6);
    expect(ai.posY[0]).toBeGreaterThanOrEqual(-18);
    expect(ai.posY[0]).toBeLessThanOrEqual(18);
  });

  it('handles dt = 0 and zero initial velocity without NaN', () => {
    const ai = new PredatorAI(1, DEFAULT_CENTER);
    ai.velX[0] = 0;
    ai.velY[0] = 0;
    ai.velZ[0] = 0;

    ai.step(0, 0, DEFAULT_CENTER);

    expect(Number.isFinite(ai.posX[0])).toBe(true);
    expect(Number.isFinite(ai.posY[0])).toBe(true);
    expect(Number.isFinite(ai.posZ[0])).toBe(true);
    expect(Number.isFinite(ai.velX[0])).toBe(true);
    expect(Number.isFinite(ai.velY[0])).toBe(true);
    expect(Number.isFinite(ai.velZ[0])).toBe(true);
    expect(Number.isFinite(ai.turnBend[0])).toBe(true);
    expect(Number.isFinite(ai.bank[0])).toBe(true);
    expect(Number.isFinite(ai.swimPhase[0])).toBe(true);
    expect(Number.isFinite(ai.swimAmp[0])).toBe(true);
  });

  it('preserves SoA buffer identity across reset() and setCount()', () => {
    const ai = new PredatorAI(2, DEFAULT_CENTER);
    const refs = {
      posX: ai.posX,
      posY: ai.posY,
      posZ: ai.posZ,
      velX: ai.velX,
      velY: ai.velY,
      velZ: ai.velZ,
      swimPhase: ai.swimPhase,
      swimAmp: ai.swimAmp,
      turnBend: ai.turnBend,
      scale: ai.scale,
      bank: ai.bank,
    };

    ai.setCount(MAX_PREDATORS, DEFAULT_CENTER);
    ai.reset(DEFAULT_CENTER);
    ai.setCount(MIN_PREDATORS, DEFAULT_CENTER);
    ai.setCount(5, DEFAULT_CENTER);

    expect(ai.posX).toBe(refs.posX);
    expect(ai.posY).toBe(refs.posY);
    expect(ai.posZ).toBe(refs.posZ);
    expect(ai.velX).toBe(refs.velX);
    expect(ai.velY).toBe(refs.velY);
    expect(ai.velZ).toBe(refs.velZ);
    expect(ai.swimPhase).toBe(refs.swimPhase);
    expect(ai.swimAmp).toBe(refs.swimAmp);
    expect(ai.turnBend).toBe(refs.turnBend);
    expect(ai.scale).toBe(refs.scale);
    expect(ai.bank).toBe(refs.bank);
  });
});
