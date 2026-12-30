import { describe, expect, it } from 'vitest';
import { FpsMeter } from './fpsMeter';

describe('FpsMeter', () => {
  it('reports steady 60.0 FPS and ~16.7 ms for 60Hz frames', () => {
    const meter = new FpsMeter();
    let t = 1000;
    meter.reset(t);

    let last = null;
    for (let i = 0; i < 60; i++) {
      t += 1000 / 60;
      const sample = meter.recordFrame(2.4, t);
      if (sample) last = sample;
    }

    expect(last).not.toBeNull();
    expect(last!.fps).toBeCloseTo(60.0, 0);
    expect(last!.frameMs).toBeCloseTo(16.7, 0);
    expect(last!.cpuMs).toBeCloseTo(2.4, 1);
  });

  it('tracks dynamic FPS transitions from 60 -> 20 -> 60 FPS', () => {
    const meter = new FpsMeter();
    let t = 0;
    meter.reset(t);

    let last = null;
    for (let i = 0; i < 60; i++) {
      t += 1000 / 60;
      const s = meter.recordFrame(2.0, t);
      if (s) last = s;
    }
    expect(last!.fps).toBeGreaterThan(58);

    // Drop to 20 FPS (50 ms per frame) for >1 second
    for (let i = 0; i < 30; i++) {
      t += 50;
      const s = meter.recordFrame(12.0, t);
      if (s) last = s;
    }
    expect(last!.fps).toBeCloseTo(20.0, 0);
    expect(last!.frameMs).toBeCloseTo(50.0, 0);
    expect(last!.cpuMs).toBeCloseTo(12.0, 1);

    // Recover back to 60 FPS for >1 second
    for (let i = 0; i < 70; i++) {
      t += 1000 / 60;
      const s = meter.recordFrame(1.8, t);
      if (s) last = s;
    }
    expect(last!.fps).toBeCloseTo(60.0, 0);
    expect(last!.cpuMs).toBeCloseTo(1.8, 1);
  });

  it('never freezes on slow frames exceeding 1000 ms', () => {
    const meter = new FpsMeter();
    const t = 500;
    meter.reset(t);

    const first = meter.recordFrame(1500, t + 1500);
    expect(first).toBeNull(); // only 1 timestamp so far

    const second = meter.recordFrame(1500, t + 3000);
    expect(second).not.toBeNull();
    expect(second!.fps).toBeCloseTo(0.7, 1);
    expect(second!.frameMs).toBeCloseTo(1500.0, 1);

    const third = meter.recordFrame(1500, t + 4500);
    expect(third).not.toBeNull();
    expect(third!.fps).toBeCloseTo(0.7, 1);
  });

  it('clears stale timestamps on reset after tab resume', () => {
    const meter = new FpsMeter();
    meter.reset(0);
    meter.recordFrame(2, 16);
    meter.recordFrame(2, 32);

    // Tab was hidden for 30 seconds
    meter.reset(30000);
    expect(meter.recordFrame(2, 30016)).toBeNull();
    const s = meter.recordFrame(2, 30266);
    expect(s).not.toBeNull();
    expect(s!.frameMs).toBeCloseTo(250.0, 0);
  });

  it('reports stall (0 FPS) when no frames arrive for >= 1200 ms', () => {
    const meter = new FpsMeter();
    meter.reset(1000);
    meter.recordFrame(2, 1016);
    expect(meter.checkStall(1500)).toBeNull();

    const stalled = meter.checkStall(2300);
    expect(stalled).not.toBeNull();
    expect(stalled!.fps).toBe(0);
    expect(stalled!.frameMs).toBeCloseTo(1284.0, 0);
    expect(stalled!.cpuMs).toBe(0);
  });
});
