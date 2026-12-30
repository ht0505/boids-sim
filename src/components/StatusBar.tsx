import type { SimulationStats } from '../types/simulation';

interface StatusBarProps {
  stats: SimulationStats;
}

export function StatusBar({ stats }: StatusBarProps) {
  return (
    <div className="status-bar notranslate" translate="no" aria-live="polite">
      <span>{`Boids: ${stats.boidsCount.toLocaleString()}`}</span>
      <span className="status-sep">|</span>
      <span>{`Predator: ${stats.predatorCount}`}</span>
      <span className="status-sep">|</span>
      <span>
        {stats.frameMs > 0
          ? `FPS: ${stats.fps.toFixed(1)} (${stats.frameMs.toFixed(1)} ms · CPU ${stats.cpuMs.toFixed(1)} ms)`
          : 'FPS: --'}
      </span>
      <span className="status-sep">|</span>
      <span>{`Renderer: ${stats.rendererLabel}`}</span>
    </div>
  );
}
