import { describe, expect, it } from 'vitest';
import {
  BEHAVIOR_PRESETS,
  GRAPHICS_PRESETS,
  MAX_BOIDS,
  MAX_BOIDS_WEBGL2,
  MAX_BOIDS_WEBGPU,
  MAX_PREDATORS,
  MIN_BOIDS,
  detectInitialGraphicsPreset,
  detectInitialRendererMode,
} from '../constants/presets';
import { BoidsEngine } from './boidsEngine';

describe('BoidsEngine', () => {
  it('initializes all boids and predators with finite coordinates', () => {
    const engine = new BoidsEngine(280, 2);

    for (let i = 0; i < engine.boidCount; i++) {
      expect(Number.isFinite(engine.posX[i])).toBe(true);
      expect(Number.isFinite(engine.posY[i])).toBe(true);
      expect(Number.isFinite(engine.posZ[i])).toBe(true);
      expect(Number.isFinite(engine.velX[i])).toBe(true);
      expect(Number.isFinite(engine.velY[i])).toBe(true);
      expect(Number.isFinite(engine.velZ[i])).toBe(true);
      expect(engine.posY[i]).toBeLessThanOrEqual(26);
      expect(engine.posY[i]).toBeGreaterThanOrEqual(-26);
      expect(engine.swimAmp[i]).toBeGreaterThan(0);
      expect(Math.abs(engine.turnBend[i])).toBeLessThanOrEqual(1);
    }

    for (let p = 0; p < engine.predatorCount; p++) {
      expect(Number.isFinite(engine.predPosX[p])).toBe(true);
      expect(Number.isFinite(engine.predPosY[p])).toBe(true);
      expect(Number.isFinite(engine.predPosZ[p])).toBe(true);
      expect(engine.predSwimAmp[p]).toBeGreaterThan(0);
    }
  });

  it('stays numerically stable across 60 simulation steps with smooth kinematics', () => {
    const engine = new BoidsEngine(550, 3);
    const params = BEHAVIOR_PRESETS.baitBall.params;

    const initialPhase = engine.swimPhase[0];
    for (let step = 0; step < 60; step++) {
      engine.step(1 / 60, params);
    }

    expect(engine.swimPhase[0]).not.toBe(initialPhase);

    for (let i = 0; i < engine.boidCount; i++) {
      expect(Number.isFinite(engine.posX[i])).toBe(true);
      expect(Number.isFinite(engine.posY[i])).toBe(true);
      expect(Number.isFinite(engine.posZ[i])).toBe(true);
      expect(Number.isFinite(engine.velX[i])).toBe(true);
      expect(Number.isFinite(engine.velY[i])).toBe(true);
      expect(Number.isFinite(engine.velZ[i])).toBe(true);
      expect(Number.isFinite(engine.swimPhase[i])).toBe(true);
      expect(engine.swimAmp[i]).toBeGreaterThan(0);
      expect(engine.turnBend[i]).toBeGreaterThanOrEqual(-1);
      expect(engine.turnBend[i]).toBeLessThanOrEqual(1);
    }

    for (let p = 0; p < engine.predatorCount; p++) {
      expect(Number.isFinite(engine.predSwimPhase[p])).toBe(true);
      expect(engine.predSwimAmp[p]).toBeGreaterThan(0);
      expect(engine.predTurnBend[p]).toBeGreaterThanOrEqual(-1);
      expect(engine.predTurnBend[p]).toBeLessThanOrEqual(1);
    }

    expect(Number.isFinite(engine.schoolCenter.x)).toBe(true);
    expect(Number.isFinite(engine.schoolCenter.y)).toBe(true);
    expect(Number.isFinite(engine.schoolCenter.z)).toBe(true);
  });

  it('pushes closely overlapping boids apart when separation is active', () => {
    const engine = new BoidsEngine(MIN_BOIDS, 0);
    engine.posX[0] = 0;
    engine.posY[0] = 0;
    engine.posZ[0] = 0;
    engine.velX[0] = 0;
    engine.velY[0] = 0;
    engine.velZ[0] = 12;

    engine.posX[1] = 0.25;
    engine.posY[1] = 0;
    engine.posZ[1] = 0;
    engine.velX[1] = 0;
    engine.velY[1] = 0;
    engine.velZ[1] = 12;

    for (let i = 2; i < engine.boidCount; i++) {
      engine.posX[i] = 35;
      engine.posY[i] = 0;
      engine.posZ[i] = 35;
    }

    const initialDist = Math.abs(engine.posX[1] - engine.posX[0]);
    engine.step(0.03, {
      separation: 3.5,
      alignment: 0,
      cohesion: 0,
      visionRadius: 30,
      maxSpeed: 4,
      avoidPredator: 0,
    });
    const nextDist = Math.hypot(
      engine.posX[1] - engine.posX[0],
      engine.posY[1] - engine.posY[0],
      engine.posZ[1] - engine.posZ[0],
    );

    expect(nextDist).toBeGreaterThan(initialDist);
  });

  it('steers nearby boids away from an approaching predator', () => {
    const engine = new BoidsEngine(MIN_BOIDS, 1);
    engine.predPosX[0] = 0;
    engine.predPosY[0] = 0;
    engine.predPosZ[0] = 0;
    engine.predVelX[0] = 0;
    engine.predVelY[0] = 0;
    engine.predVelZ[0] = 8;

    engine.posX[0] = 4;
    engine.posY[0] = 0;
    engine.posZ[0] = 0;
    engine.velX[0] = 0;
    engine.velY[0] = 0;
    engine.velZ[0] = 5;

    for (let i = 1; i < engine.boidCount; i++) {
      engine.posX[i] = -38;
      engine.posY[i] = 0;
      engine.posZ[i] = -38;
    }

    engine.step(0.04, {
      separation: 0,
      alignment: 0,
      cohesion: 0,
      visionRadius: 15,
      maxSpeed: 4,
      avoidPredator: 4.5,
    });

    expect(engine.velX[0]).toBeGreaterThan(0);
  });

  it('clamps boid and predator counts safely', () => {
    const engine = new BoidsEngine(10, -5);
    expect(engine.boidCount).toBe(MIN_BOIDS);
    expect(engine.predatorCount).toBe(0);

    engine.setCounts(99999, 99);
    expect(engine.boidCount).toBe(MAX_BOIDS);
    expect(engine.predatorCount).toBe(MAX_PREDATORS);
  });

  it('spawns newly added predators apart and moves them independently', () => {
    const engine = new BoidsEngine(120, 1);
    const params = BEHAVIOR_PRESETS.baitBall.params;

    for (let step = 0; step < 30; step++) {
      engine.step(1 / 60, params);
    }

    engine.setCounts(120, 4);

    // Every pair must spawn at a distinct location (> 5 units apart)
    for (let a = 0; a < 4; a++) {
      for (let b = a + 1; b < 4; b++) {
        const dist = Math.hypot(
          engine.predPosX[a] - engine.predPosX[b],
          engine.predPosY[a] - engine.predPosY[b],
          engine.predPosZ[a] - engine.predPosZ[b],
        );
        expect(dist).toBeGreaterThan(5);
      }
    }

    for (let step = 0; step < 90; step++) {
      engine.step(1 / 60, params);
    }

    // After 90 steps, all 4 predators remain well separated with distinct velocity headings
    for (let a = 0; a < 4; a++) {
      for (let b = a + 1; b < 4; b++) {
        const dist = Math.hypot(
          engine.predPosX[a] - engine.predPosX[b],
          engine.predPosY[a] - engine.predPosY[b],
          engine.predPosZ[a] - engine.predPosZ[b],
        );
        expect(dist).toBeGreaterThan(3);

        const lenA = Math.hypot(
          engine.predVelX[a],
          engine.predVelY[a],
          engine.predVelZ[a],
        );
        const lenB = Math.hypot(
          engine.predVelX[b],
          engine.predVelY[b],
          engine.predVelZ[b],
        );
        const dotDir =
          (engine.predVelX[a] * engine.predVelX[b] +
            engine.predVelY[a] * engine.predVelY[b] +
            engine.predVelZ[a] * engine.predVelZ[b]) /
          (lenA * lenB);
        expect(dotDir).toBeLessThan(0.999);
      }
    }
  });
});

describe('Presets', () => {
  it('defines valid mobile, standard, and ultra graphics presets', () => {
    expect(GRAPHICS_PRESETS.mobile.defaultFishCount).toBe(280);
    expect(GRAPHICS_PRESETS.standard.defaultFishCount).toBe(550);
    expect(GRAPHICS_PRESETS.ultra.defaultFishCount).toBe(1200);
    expect(GRAPHICS_PRESETS.mobile.settings.shadows).toBe(false);
    expect(GRAPHICS_PRESETS.mobile.settings.fishDetail).toBe('low');
    expect(GRAPHICS_PRESETS.standard.settings.fishDetail).toBe('high');
    expect(GRAPHICS_PRESETS.ultra.settings.fishDetail).toBe('high');
    expect(GRAPHICS_PRESETS.mobile.settings.fishShading).toBe('fast');
    expect(GRAPHICS_PRESETS.standard.settings.fishShading).toBe('pbr');
    expect(GRAPHICS_PRESETS.ultra.settings.fishShading).toBe('pbr');
    expect(GRAPHICS_PRESETS.mobile.settings.antialias).toBe(false);
    expect(GRAPHICS_PRESETS.standard.settings.antialias).toBe(false);
    expect(GRAPHICS_PRESETS.ultra.settings.antialias).toBe(false);
    expect(GRAPHICS_PRESETS.ultra.settings.bloom).toBe(true);
  });

  it('detectInitialGraphicsPreset returns a valid preset id', () => {
    const detected = detectInitialGraphicsPreset();
    expect(['mobile', 'standard', 'ultra']).toContain(detected);
  });

  it('defines WebGL2 and 100k WebGPU boid limits and safe renderer default', () => {
    expect(MAX_BOIDS_WEBGL2).toBe(10000);
    expect(MAX_BOIDS_WEBGPU).toBe(100000);
    expect(['webgl2', 'webgpu']).toContain(detectInitialRendererMode());
  });
});
