export interface FpsSample {
  fps: number;
  frameMs: number;
  cpuMs: number;
}

const WINDOW_MS = 1000;
const PUBLISH_INTERVAL_MS = 250;
const STALL_TIMEOUT_MS = 1200;

/**
 * Pure rolling-window FPS / Frame ms / CPU ms meter.
 * Uses a 1-second sliding timestamp window with 0.1 FPS resolution and always retains
 * at least 2 timestamps so slow frames (> 1000 ms) still emit exact readings instead
 * of resetting or freezing.
 */
export class FpsMeter {
  private readonly timestamps: number[] = [];
  private readonly cpuSamples: number[] = [];
  private lastPublishTime = 0;
  private lastFrameTime = 0;
  private hasStarted = false;

  public reset(now = performance.now()): void {
    this.timestamps.length = 0;
    this.cpuSamples.length = 0;
    this.lastPublishTime = now;
    this.lastFrameTime = now;
    this.hasStarted = true;
  }

  public recordFrame(cpuMs: number, now = performance.now()): FpsSample | null {
    if (!this.hasStarted) {
      this.reset(now);
    }

    const prevTime =
      this.timestamps.length > 0
        ? this.timestamps[this.timestamps.length - 1]
        : this.lastFrameTime;
    const singleDeltaMs = now - prevTime;

    this.timestamps.push(now);
    this.cpuSamples.push(Math.max(0, cpuMs));
    this.lastFrameTime = now;

    // Trim entries older than WINDOW_MS while keeping at least 2 timestamps
    const cutoff = now - WINDOW_MS;
    while (this.timestamps.length > 2 && this.timestamps[0] < cutoff) {
      this.timestamps.shift();
      this.cpuSamples.shift();
    }

    if (this.timestamps.length < 2) {
      return null;
    }

    const shouldPublish =
      now - this.lastPublishTime >= PUBLISH_INTERVAL_MS ||
      singleDeltaMs >= PUBLISH_INTERVAL_MS;
    if (!shouldPublish) {
      return null;
    }

    this.lastPublishTime = now;

    const spanMs =
      this.timestamps[this.timestamps.length - 1] - this.timestamps[0];
    const intervals = this.timestamps.length - 1;
    const safeSpan = Math.max(spanMs, 0.1);
    const fps = Number(((intervals * 1000) / safeSpan).toFixed(1));
    const frameMs = Number((spanMs / intervals).toFixed(1));

    // Average CPU samples matching the active intervals (exclude oldest if paired)
    const sampleStart = Math.max(0, this.cpuSamples.length - intervals);
    let cpuSum = 0;
    let cpuCount = 0;
    for (let i = sampleStart; i < this.cpuSamples.length; i++) {
      cpuSum += this.cpuSamples[i];
      cpuCount++;
    }
    const avgCpuMs = cpuCount > 0 ? Number((cpuSum / cpuCount).toFixed(1)) : 0;

    return { fps, frameMs, cpuMs: avgCpuMs };
  }

  public checkStall(now = performance.now()): FpsSample | null {
    if (!this.hasStarted) {
      return null;
    }
    const idleMs = now - this.lastFrameTime;
    if (idleMs < STALL_TIMEOUT_MS) {
      return null;
    }
    if (now - this.lastPublishTime < PUBLISH_INTERVAL_MS) {
      return null;
    }
    this.lastPublishTime = now;
    return {
      fps: 0,
      frameMs: Number(idleMs.toFixed(1)),
      cpuMs: 0,
    };
  }
}
