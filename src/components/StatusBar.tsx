import type { SimulationStats } from '../types/simulation';

interface StatusBarProps {
  stats: SimulationStats;
}

export function StatusBar({ stats }: StatusBarProps) {
  return (
    <div className="status-bar" aria-live="polite">
      <span>Boids: {stats.boidsCount.toLocaleString()}</span>
      <span className="status-sep">|</span>
      <span>Predator: {stats.predatorCount}</span>
      <span className="status-sep">|</span>
      <span>FPS: {stats.fps}</span>
      <span className="status-sep">|</span>
      <span>Renderer: {stats.rendererLabel}</span>
    </div>
  );
}
