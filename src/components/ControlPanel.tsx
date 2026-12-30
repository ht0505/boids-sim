import { useState } from 'react';
import {
  BEHAVIOR_PRESETS,
  GRAPHICS_PRESETS,
  MAX_BOIDS_WEBGL2,
  MAX_BOIDS_WEBGPU,
  MAX_PREDATORS,
  MIN_BOIDS,
  MIN_PREDATORS,
} from '../constants/presets';
import type {
  BehaviorParams,
  BehaviorPresetId,
  CameraMode,
  EnvironmentParams,
  GodRayQuality,
  GraphicsPresetId,
  GraphicsSettings,
  RendererMode,
  SimulationStats,
} from '../types/simulation';

interface ControlPanelProps {
  stats: SimulationStats;
  behaviorParams: BehaviorParams;
  behaviorPreset: BehaviorPresetId;
  envParams: EnvironmentParams;
  graphics: GraphicsSettings;
  rendererMode: RendererMode;
  webGPUSupported: boolean;
  fallbackNotice: string | null;
  cameraMode: CameraMode;
  onBehaviorChange: (patch: Partial<BehaviorParams>) => void;
  onCycleBehaviorPreset: () => void;
  onEnvChange: (patch: Partial<EnvironmentParams>) => void;
  onAddPredator: () => void;
  onRemovePredator: () => void;
  onSelectGraphicsPreset: (
    preset: Exclude<GraphicsPresetId, 'custom'>,
  ) => void;
  onGraphicsChange: (patch: Partial<GraphicsSettings>) => void;
  onRendererModeChange: (mode: RendererMode) => void;
  onToggleCameraMode: () => void;
  onReset: () => void;
}

const QUICK_COUNTS = [1000, 5000, 10000, 50000, 100000] as const;

function fishCountToCubicPos(count: number, maxCount: number): number {
  const norm = Math.max(
    0,
    Math.min(1, (count - MIN_BOIDS) / (maxCount - MIN_BOIDS)),
  );
  return Math.round(Math.cbrt(norm) * 1000);
}

function cubicPosToFishCount(pos: number, maxCount: number): number {
  const t = Math.max(0, Math.min(1, pos / 1000));
  const raw = MIN_BOIDS + t * t * t * (maxCount - MIN_BOIDS);
  return raw < 1000
    ? Math.round(raw / 10) * 10
    : Math.round(raw / 100) * 100;
}

type PanelTab = 'behavior' | 'environment' | 'graphics';
type PanelLanguage = 'en' | 'ja';

const LABELS = {
  en: {
    tabs: {
      behavior: 'Behavior',
      environment: 'Environment',
    },
    behaviorHeading: 'BEHAVIOR PARAMETERS',
    behavior: {
      separation: 'Separation',
      alignment: 'Alignment',
      cohesion: 'Cohesion',
      visionRadius: 'Vision Radius',
      maxSpeed: 'Max Speed',
      avoidPredator: 'Avoid Predator',
    },
    presets: {
      baitBall: BEHAVIOR_PRESETS.baitBall.label,
      calmSchool: BEHAVIOR_PRESETS.calmSchool.label,
      panic: BEHAVIOR_PRESETS.panic.label,
      custom: 'Custom',
    },
    cameraModes: {
      freeOrbit: 'Free Orbit',
      followSchool: 'Follow School',
      predatorView: 'Predator View',
    },
    actions: {
      preset: 'Preset',
      addPredator: 'Add Predator',
      removePredatorTitle: 'Remove one predator',
      reset: 'Reset',
      camera: 'Camera',
      addPredatorPlus: '+ Add Predator',
      removePredatorMinus: '− Remove Predator',
    },
    envHeading: 'ENVIRONMENT & POPULATION',
    env: {
      fishCount: 'Fish Count',
      predatorCount: 'Predator Count',
      waterClarity: 'Water Clarity',
      sunlightIntensity: 'Sunlight Intensity',
      blueTint: 'Blue Tint',
    },
  },
  ja: {
    tabs: {
      behavior: '行動',
      environment: '環境',
    },
    behaviorHeading: '行動パラメータ',
    behavior: {
      separation: '分離',
      alignment: '整列',
      cohesion: '結合',
      visionRadius: '知覚半径',
      maxSpeed: '最高速度',
      avoidPredator: '捕食者回避',
    },
    presets: {
      baitBall: 'イワシ玉',
      calmSchool: '穏やかな回遊',
      panic: '逃避・拡散',
      custom: 'カスタム',
    },
    cameraModes: {
      freeOrbit: 'フリー',
      followSchool: '群れ追従',
      predatorView: '捕食者目線',
    },
    actions: {
      preset: 'プリセット',
      addPredator: '捕食者を追加',
      removePredatorTitle: '捕食者を1匹減らす',
      reset: 'リセット',
      camera: '視点',
      addPredatorPlus: '+ 捕食者を追加',
      removePredatorMinus: '− 捕食者を減らす',
    },
    envHeading: '環境・個体数',
    env: {
      fishCount: 'イワシの数',
      predatorCount: '捕食者の数',
      waterClarity: '透明度',
      sunlightIntensity: '太陽光の強さ',
      blueTint: '青かぶり',
    },
  },
} as const;

const GOD_RAY_OPTIONS: ReadonlyArray<{ value: GodRayQuality; label: string }> = [
  { value: 'off', label: 'Off' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Med' },
  { value: 'high', label: 'High' },
];

export function ControlPanel({
  stats,
  behaviorParams,
  behaviorPreset,
  envParams,
  graphics,
  rendererMode,
  webGPUSupported,
  fallbackNotice,
  cameraMode,
  onBehaviorChange,
  onCycleBehaviorPreset,
  onEnvChange,
  onAddPredator,
  onRemovePredator,
  onSelectGraphicsPreset,
  onGraphicsChange,
  onRendererModeChange,
  onToggleCameraMode,
  onReset,
}: ControlPanelProps) {
  const [activeTab, setActiveTab] = useState<PanelTab>('behavior');
  const [lang, setLang] = useState<PanelLanguage>('en');
  // Open by default on desktop, collapsed drawer on narrow mobile screens
  const [isOpen, setIsOpen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 768 : true,
  );

  const t = LABELS[lang];
  const toggleLang = () => setLang((prev) => (prev === 'en' ? 'ja' : 'en'));
  const langButton = (
    <button
      type="button"
      className="lang-toggle-btn"
      onClick={toggleLang}
      title={lang === 'en' ? '日本語表示へ切り替え' : 'Switch to English'}
      aria-label={lang === 'en' ? '日本語表示へ切り替え' : 'Switch to English'}
    >
      {lang === 'en' ? '日本語' : 'EN'}
    </button>
  );

  const behaviorPresetLabel = t.presets[behaviorPreset];
  const cameraLabel = t.cameraModes[cameraMode];

  const fpsText = stats.frameMs > 0 ? stats.fps.toFixed(1) : '--';

  if (!isOpen) {
    return (
      <div className="panel-toggle-wrap">
        <button
          type="button"
          className="glass-btn panel-open-btn"
          onClick={() => setIsOpen(true)}
          aria-label="Open simulation settings"
        >
          <span className="fps-pulse" aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
              <path
                d="M3 12h4l3-7 4 14 3-7h4"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span>Settings</span>
          <span className="panel-open-fps notranslate" translate="no">
            {`${fpsText} FPS`}
          </span>
        </button>
      </div>
    );
  }

  return (
    <aside className="control-panel" aria-label="Simulation Controls">
      <header className="panel-header">
        <div className="panel-title notranslate" translate="no">
          3D BOIDS SIMULATION v1.2
        </div>
        <div className="panel-header-right">
          <div
            className="panel-fps notranslate"
            translate="no"
            title="Frames per second"
          >
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M2 12h4l3-7 4 14 3-7h6"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>{`FPS: ${fpsText}`}</span>
          </div>
          <button
            type="button"
            className="panel-collapse-btn"
            onClick={() => setIsOpen(false)}
            title="Minimize panel"
            aria-label="Minimize panel"
          >
            −
          </button>
        </div>
      </header>

      <div className="panel-tabs" role="tablist" aria-label="Control categories">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'behavior'}
          className={`panel-tab ${activeTab === 'behavior' ? 'active' : ''}`}
          onClick={() => setActiveTab('behavior')}
        >
          {t.tabs.behavior}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'environment'}
          className={`panel-tab ${activeTab === 'environment' ? 'active' : ''}`}
          onClick={() => setActiveTab('environment')}
        >
          {t.tabs.environment}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'graphics'}
          className={`panel-tab ${activeTab === 'graphics' ? 'active' : ''}`}
          onClick={() => setActiveTab('graphics')}
        >
          Graphics
        </button>
      </div>

      {activeTab === 'behavior' && (
        <section className="panel-section">
          <div className="section-heading-row">
            <h2 className="section-label">{t.behaviorHeading}</h2>
            {langButton}
          </div>

          <SliderRow
            label={t.behavior.separation}
            value={behaviorParams.separation}
            displayValue={behaviorParams.separation.toFixed(1)}
            min={0}
            max={4}
            step={0.1}
            onChange={(separation) => onBehaviorChange({ separation })}
          />
          <SliderRow
            label={t.behavior.alignment}
            value={behaviorParams.alignment}
            displayValue={behaviorParams.alignment.toFixed(1)}
            min={0}
            max={4}
            step={0.1}
            onChange={(alignment) => onBehaviorChange({ alignment })}
          />
          <SliderRow
            label={t.behavior.cohesion}
            value={behaviorParams.cohesion}
            displayValue={behaviorParams.cohesion.toFixed(1)}
            min={0}
            max={4}
            step={0.1}
            onChange={(cohesion) => onBehaviorChange({ cohesion })}
          />
          <SliderRow
            label={t.behavior.visionRadius}
            value={behaviorParams.visionRadius}
            displayValue={behaviorParams.visionRadius.toFixed(1)}
            min={5}
            max={60}
            step={0.5}
            onChange={(visionRadius) => onBehaviorChange({ visionRadius })}
          />
          <SliderRow
            label={t.behavior.maxSpeed}
            value={behaviorParams.maxSpeed}
            displayValue={behaviorParams.maxSpeed.toFixed(1)}
            min={1}
            max={6}
            step={0.1}
            onChange={(maxSpeed) => onBehaviorChange({ maxSpeed })}
          />
          <SliderRow
            label={t.behavior.avoidPredator}
            value={behaviorParams.avoidPredator}
            displayValue={behaviorParams.avoidPredator.toFixed(1)}
            min={0}
            max={5}
            step={0.1}
            onChange={(avoidPredator) => onBehaviorChange({ avoidPredator })}
          />

          <div className="panel-divider" />

          <div className="action-grid">
            <button
              type="button"
              className="glass-btn"
              onClick={onCycleBehaviorPreset}
            >
              {t.actions.preset}: {behaviorPresetLabel}
            </button>
            <div className="split-btn-group">
              <button
                type="button"
                className="glass-btn split-main"
                onClick={onAddPredator}
                disabled={envParams.predatorCount >= MAX_PREDATORS}
              >
                {t.actions.addPredator}
              </button>
              <button
                type="button"
                className="glass-btn split-sub"
                onClick={onRemovePredator}
                disabled={envParams.predatorCount <= MIN_PREDATORS}
                title={t.actions.removePredatorTitle}
                aria-label={t.actions.removePredatorTitle}
              >
                −
              </button>
            </div>
            <button type="button" className="glass-btn" onClick={onReset}>
              {t.actions.reset}
            </button>
            <button
              type="button"
              className={`glass-btn ${
                cameraMode === 'predatorView' ? 'active' : ''
              }`}
              onClick={onToggleCameraMode}
            >
              {t.actions.camera}: {cameraLabel}
            </button>
          </div>
        </section>
      )}

      {activeTab === 'environment' && (
        <section className="panel-section">
          <div className="section-heading-row">
            <h2 className="section-label">{t.envHeading}</h2>
            {langButton}
          </div>

          {(() => {
            const maxCount =
              rendererMode === 'webgpu' ? MAX_BOIDS_WEBGPU : MAX_BOIDS_WEBGL2;
            return (
              <>
                <SliderRow
                  label={t.env.fishCount}
                  value={fishCountToCubicPos(envParams.fishCount, maxCount)}
                  displayValue={envParams.fishCount.toLocaleString()}
                  min={0}
                  max={1000}
                  step={1}
                  onChange={(pos) =>
                    onEnvChange({
                      fishCount: cubicPosToFishCount(pos, maxCount),
                    })
                  }
                />
                <div className="quick-count-row">
                  {QUICK_COUNTS.map((cnt) => {
                    const unsupported =
                      rendererMode !== 'webgpu' && cnt > MAX_BOIDS_WEBGL2;
                    return (
                      <button
                        key={cnt}
                        type="button"
                        className={`seg-btn ${
                          envParams.fishCount === cnt ? 'active' : ''
                        }`}
                        disabled={unsupported}
                        title={
                          unsupported
                            ? 'WebGPU only'
                            : `Set fish count to ${cnt.toLocaleString()}`
                        }
                        onClick={() => onEnvChange({ fishCount: cnt })}
                      >
                        {cnt >= 1000 ? `${cnt / 1000}k` : String(cnt)}
                      </button>
                    );
                  })}
                </div>
              </>
            );
          })()}
          <SliderRow
            label={t.env.predatorCount}
            value={envParams.predatorCount}
            displayValue={String(envParams.predatorCount)}
            min={MIN_PREDATORS}
            max={MAX_PREDATORS}
            step={1}
            onChange={(predatorCount) => onEnvChange({ predatorCount })}
          />
          <SliderRow
            label={t.env.waterClarity}
            value={envParams.waterClarity}
            displayValue={`${Math.round(envParams.waterClarity * 100)}%`}
            min={0}
            max={1}
            step={0.01}
            onChange={(waterClarity) => onEnvChange({ waterClarity })}
          />
          <SliderRow
            label={t.env.sunlightIntensity}
            value={envParams.sunlightIntensity}
            displayValue={envParams.sunlightIntensity.toFixed(2)}
            min={0.2}
            max={2.0}
            step={0.05}
            onChange={(sunlightIntensity) => onEnvChange({ sunlightIntensity })}
          />
          <SliderRow
            label={t.env.blueTint}
            value={envParams.blueTint}
            displayValue={`${Math.round(envParams.blueTint * 100)}%`}
            min={0}
            max={1}
            step={0.01}
            onChange={(blueTint) => onEnvChange({ blueTint })}
          />

          <div className="panel-divider" />

          <div className="action-grid">
            <button
              type="button"
              className="glass-btn"
              onClick={onAddPredator}
              disabled={envParams.predatorCount >= MAX_PREDATORS}
            >
              {t.actions.addPredatorPlus}
            </button>
            <button
              type="button"
              className="glass-btn"
              onClick={onRemovePredator}
              disabled={envParams.predatorCount <= MIN_PREDATORS}
            >
              {t.actions.removePredatorMinus}
            </button>
          </div>
        </section>
      )}

      {activeTab === 'graphics' && (
        <section className="panel-section">
          <h2 className="section-label">RENDERER ENGINE</h2>
          <div className="renderer-grid">
            <button
              type="button"
              className={`glass-btn preset-btn ${
                rendererMode === 'webgl2' ? 'active' : ''
              }`}
              onClick={() => onRendererModeChange('webgl2')}
            >
              WebGL2
            </button>
            <button
              type="button"
              className={`glass-btn preset-btn ${
                rendererMode === 'webgpu' ? 'active' : ''
              }`}
              disabled={!webGPUSupported}
              title={
                webGPUSupported
                  ? 'GPU Compute mode (up to 100,000 boids)'
                  : 'WebGPU is not supported in this browser'
              }
              onClick={() => onRendererModeChange('webgpu')}
            >
              WebGPU (100k)
            </button>
          </div>
          {fallbackNotice && (
            <div className="fallback-notice">
              WebGPU fallback: {fallbackNotice}
            </div>
          )}

          <div className="panel-divider" />

          <div className="section-heading-row">
            <h2 className="section-label">GRAPHICS PRESET</h2>
            {graphics.preset === 'custom' && (
              <span className="custom-badge">Custom</span>
            )}
          </div>

          <div className="preset-grid">
            {(['mobile', 'standard', 'ultra'] as const).map((presetKey) => (
              <button
                key={presetKey}
                type="button"
                className={`glass-btn preset-btn ${
                  graphics.preset === presetKey ? 'active' : ''
                }`}
                onClick={() => onSelectGraphicsPreset(presetKey)}
              >
                {GRAPHICS_PRESETS[presetKey].label}
              </button>
            ))}
          </div>

          <div className="preset-note notranslate" translate="no">
            {`Shared: DPR ${graphics.dpr.toFixed(2)} · Map ${graphics.shadowMapSize} · ${graphics.fishDetail === 'swarm' ? 'Swarm' : graphics.fishDetail === 'low' ? 'Low' : 'High'} · ${graphics.fishShading === 'fast' ? 'Fast' : 'PBR'} · MSAA ${graphics.antialias ? '4×' : 'OFF'}`}
          </div>

          <div className="panel-divider" />

          <div className="fish-detail-row">
            <span className="control-label">Fish Mesh</span>
            <div className="fish-detail-toggle-3">
              <button
                type="button"
                className={`seg-btn ${
                  graphics.fishDetail === 'swarm' ? 'active' : ''
                }`}
                onClick={() => onGraphicsChange({ fishDetail: 'swarm' })}
              >
                Swarm (52t)
              </button>
              <button
                type="button"
                className={`seg-btn ${
                  graphics.fishDetail === 'low' ? 'active' : ''
                }`}
                onClick={() => onGraphicsChange({ fishDetail: 'low' })}
              >
                Low (148t)
              </button>
              <button
                type="button"
                className={`seg-btn ${
                  graphics.fishDetail === 'high' ? 'active' : ''
                }`}
                onClick={() => onGraphicsChange({ fishDetail: 'high' })}
              >
                High (380t)
              </button>
            </div>
          </div>

          <div className="fish-detail-row">
            <span className="control-label">Fish Shading</span>
            <div className="fish-detail-toggle">
              <button
                type="button"
                className={`seg-btn ${
                  graphics.fishShading === 'pbr' ? 'active' : ''
                }`}
                title="Full PBR (4 textures, normal map, IBL, shadows)"
                onClick={() => onGraphicsChange({ fishShading: 'pbr' })}
              >
                PBR
              </button>
              <button
                type="button"
                className={`seg-btn ${
                  graphics.fishShading === 'fast' ? 'active' : ''
                }`}
                title="Analytical metallic shading (1 texture, no IBL/shadows, much faster)"
                onClick={() => onGraphicsChange({ fishShading: 'fast' })}
              >
                Fast
              </button>
            </div>
          </div>

          <SliderRow
            label="Resolution (DPR)"
            value={graphics.dpr}
            displayValue={graphics.dpr.toFixed(2)}
            min={0.5}
            max={2.5}
            step={0.05}
            onChange={(dpr) => onGraphicsChange({ dpr })}
          />

          <div className="toggle-row">
            <span className="control-label">Shadows</span>
            <button
              type="button"
              className={`toggle-pill ${graphics.shadows ? 'on' : ''}`}
              onClick={() => onGraphicsChange({ shadows: !graphics.shadows })}
              aria-pressed={graphics.shadows}
            >
              {graphics.shadows ? 'ON' : 'OFF'}
            </button>
          </div>

          <div className="toggle-row">
            <span className="control-label">MSAA (4×)</span>
            <button
              type="button"
              className={`toggle-pill ${graphics.antialias ? 'on' : ''}`}
              onClick={() =>
                onGraphicsChange({ antialias: !graphics.antialias })
              }
              aria-pressed={graphics.antialias}
            >
              {graphics.antialias ? 'ON' : 'OFF'}
            </button>
          </div>

          <div className="toggle-row">
            <span className="control-label">Bloom</span>
            <button
              type="button"
              className={`toggle-pill ${graphics.bloom ? 'on' : ''}`}
              onClick={() => onGraphicsChange({ bloom: !graphics.bloom })}
              aria-pressed={graphics.bloom}
            >
              {graphics.bloom ? 'ON' : 'OFF'}
            </button>
          </div>

          <div className="godray-group">
            <span className="control-label">God Rays Quality</span>
            <div className="segmented-row">
              {GOD_RAY_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={`seg-btn ${
                    graphics.godRays === opt.value ? 'active' : ''
                  }`}
                  onClick={() => onGraphicsChange({ godRays: opt.value })}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </section>
      )}
    </aside>
  );
}

interface SliderRowProps {
  label: string;
  value: number;
  displayValue: string;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}

function SliderRow({
  label,
  value,
  displayValue,
  min,
  max,
  step,
  onChange,
}: SliderRowProps) {
  const pct = ((value - min) / Math.max(max - min, 0.0001)) * 100;

  return (
    <label className="slider-row">
      <span className="slider-label-line">
        <span className="control-label">{`${label}:`}</span>
        <span className="slider-value notranslate" translate="no">
          {displayValue}
        </span>
      </span>
      <input
        type="range"
        className="glass-slider"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{
          background: `linear-gradient(90deg, rgba(164, 212, 236, 0.65) 0%, rgba(164, 212, 236, 0.65) ${pct}%, rgba(120, 152, 178, 0.24) ${pct}%, rgba(120, 152, 178, 0.24) 100%)`,
        }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}
