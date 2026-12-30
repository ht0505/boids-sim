import { Suspense, lazy, useCallback, useState } from 'react';
import { ControlPanel } from './components/ControlPanel';
import { StatusBar } from './components/StatusBar';
import { UnderwaterCanvas } from './components/UnderwaterCanvas';
import {
  BEHAVIOR_PRESETS,
  BEHAVIOR_PRESET_ORDER,
  GRAPHICS_PRESETS,
  MAX_BOIDS_WEBGL2,
  MAX_PREDATORS,
  MIN_PREDATORS,
  createDefaultEnvironmentParams,
  detectInitialGraphicsPreset,
  detectInitialRendererMode,
  isWebGPUSupported,
} from './constants/presets';
import type {
  BehaviorParams,
  BehaviorPresetId,
  CameraMode,
  EnvironmentParams,
  GraphicsPresetId,
  GraphicsSettings,
  RendererMode,
  SimulationStats,
} from './types/simulation';

const UnderwaterWebGPUCanvas = lazy(
  () => import('./components/UnderwaterWebGPUCanvas'),
);

function createInitialState() {
  const detectedPreset = detectInitialGraphicsPreset();
  const initialRenderer = detectInitialRendererMode();
  return {
    graphics: { ...GRAPHICS_PRESETS[detectedPreset].settings },
    envParams: createDefaultEnvironmentParams(detectedPreset),
    rendererMode: initialRenderer,
    webGPUSupported: isWebGPUSupported(),
  };
}

export function App() {
  const [initial] = useState(createInitialState);

  const [behaviorPreset, setBehaviorPreset] =
    useState<BehaviorPresetId>('baitBall');
  const [behaviorParams, setBehaviorParams] = useState<BehaviorParams>(() => ({
    ...BEHAVIOR_PRESETS.baitBall.params,
  }));
  const [envParams, setEnvParams] = useState<EnvironmentParams>(
    initial.envParams,
  );
  const [graphics, setGraphics] = useState<GraphicsSettings>(initial.graphics);
  const [rendererMode, setRendererMode] = useState<RendererMode>(
    initial.rendererMode,
  );
  const [fallbackNotice, setFallbackNotice] = useState<string | null>(null);
  const [cameraMode, setCameraMode] = useState<CameraMode>('freeOrbit');
  const [resetToken, setResetToken] = useState(0);

  const [stats, setStats] = useState<SimulationStats>({
    fps: 0,
    frameMs: 0,
    cpuMs: 0,
    boidsCount: initial.envParams.fishCount,
    predatorCount: initial.envParams.predatorCount,
    rendererLabel:
      initial.rendererMode === 'webgpu'
        ? 'WebGPU Compute (Three.js)'
        : 'WebGL2 (Three.js)',
  });

  const handleBehaviorChange = useCallback((patch: Partial<BehaviorParams>) => {
    setBehaviorPreset('custom');
    setBehaviorParams((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleCycleBehaviorPreset = useCallback(() => {
    setBehaviorPreset((prev) => {
      const idx =
        prev === 'custom' ? -1 : BEHAVIOR_PRESET_ORDER.indexOf(prev);
      const next =
        BEHAVIOR_PRESET_ORDER[(idx + 1) % BEHAVIOR_PRESET_ORDER.length];
      setBehaviorParams({ ...BEHAVIOR_PRESETS[next].params });
      return next;
    });
  }, []);

  const handleEnvChange = useCallback((patch: Partial<EnvironmentParams>) => {
    setEnvParams((prev) => {
      const next = { ...prev, ...patch };
      if (next.predatorCount === 0) {
        setCameraMode((mode) => (mode === 'predatorView' ? 'freeOrbit' : mode));
      }
      return next;
    });
  }, []);

  const handleAddPredator = useCallback(() => {
    setEnvParams((prev) => ({
      ...prev,
      predatorCount: Math.min(MAX_PREDATORS, prev.predatorCount + 1),
    }));
  }, []);

  const handleRemovePredator = useCallback(() => {
    setEnvParams((prev) => {
      const nextCount = Math.max(MIN_PREDATORS, prev.predatorCount - 1);
      if (nextCount === 0) {
        setCameraMode((mode) => (mode === 'predatorView' ? 'freeOrbit' : mode));
      }
      return {
        ...prev,
        predatorCount: nextCount,
      };
    });
  }, []);

  const handleSelectGraphicsPreset = useCallback(
    (preset: Exclude<GraphicsPresetId, 'custom'>) => {
      const cfg = GRAPHICS_PRESETS[preset];
      setGraphics({ ...cfg.settings });
      setEnvParams((prev) => ({
        ...prev,
        fishCount: cfg.defaultFishCount,
      }));
    },
    [],
  );

  const handleGraphicsChange = useCallback(
    (patch: Partial<GraphicsSettings>) => {
      setGraphics((prev) => ({
        ...prev,
        ...patch,
        preset: 'custom',
      }));
    },
    [],
  );

  const handleToggleCameraMode = useCallback(() => {
    setCameraMode((prev) => {
      if (prev === 'freeOrbit') return 'followSchool';
      if (prev === 'followSchool') {
        setEnvParams((env) =>
          env.predatorCount === 0 ? { ...env, predatorCount: 1 } : env,
        );
        return 'predatorView';
      }
      return 'freeOrbit';
    });
  }, []);

  const handleReset = useCallback(() => {
    setResetToken((prev) => prev + 1);
  }, []);

  const handleRendererModeChange = useCallback((nextMode: RendererMode) => {
    setFallbackNotice(null);
    setRendererMode(nextMode);
    setStats((prev) => ({
      ...prev,
      fps: 0,
      frameMs: 0,
      cpuMs: 0,
      rendererLabel:
        nextMode === 'webgpu'
          ? 'WebGPU Compute (Three.js)'
          : 'WebGL2 (Three.js)',
    }));
    if (nextMode === 'webgl2') {
      setEnvParams((prev) =>
        prev.fishCount > MAX_BOIDS_WEBGL2
          ? { ...prev, fishCount: MAX_BOIDS_WEBGL2 }
          : prev,
      );
    }
    if (typeof window !== 'undefined') {
      const url = new URL(window.location.href);
      url.searchParams.set('renderer', nextMode);
      window.history.replaceState({}, '', url.toString());
    }
  }, []);

  const handleFallbackToWebGL2 = useCallback((reason: string) => {
    setFallbackNotice(reason);
    setRendererMode('webgl2');
    setEnvParams((prev) =>
      prev.fishCount > MAX_BOIDS_WEBGL2
        ? { ...prev, fishCount: MAX_BOIDS_WEBGL2 }
        : prev,
    );
  }, []);

  const canvasKey = `${rendererMode}-${graphics.antialias ? 'msaa' : 'noaa'}`;

  return (
    <main className="app-root">
      {rendererMode === 'webgpu' ? (
        <Suspense fallback={null}>
          <UnderwaterWebGPUCanvas
            key={canvasKey}
            behaviorParams={behaviorParams}
            envParams={envParams}
            graphics={graphics}
            cameraMode={cameraMode}
            resetToken={resetToken}
            onStatsUpdate={setStats}
            onFallbackToWebGL2={handleFallbackToWebGL2}
          />
        </Suspense>
      ) : (
        <UnderwaterCanvas
          key={canvasKey}
          behaviorParams={behaviorParams}
          envParams={envParams}
          graphics={graphics}
          cameraMode={cameraMode}
          resetToken={resetToken}
          onStatsUpdate={setStats}
        />
      )}
      <ControlPanel
        stats={stats}
        behaviorParams={behaviorParams}
        behaviorPreset={behaviorPreset}
        envParams={envParams}
        graphics={graphics}
        rendererMode={rendererMode}
        webGPUSupported={initial.webGPUSupported}
        fallbackNotice={fallbackNotice}
        cameraMode={cameraMode}
        onBehaviorChange={handleBehaviorChange}
        onCycleBehaviorPreset={handleCycleBehaviorPreset}
        onEnvChange={handleEnvChange}
        onAddPredator={handleAddPredator}
        onRemovePredator={handleRemovePredator}
        onSelectGraphicsPreset={handleSelectGraphicsPreset}
        onGraphicsChange={handleGraphicsChange}
        onRendererModeChange={handleRendererModeChange}
        onToggleCameraMode={handleToggleCameraMode}
        onReset={handleReset}
      />
      <StatusBar stats={stats} />
    </main>
  );
}

export default App;
