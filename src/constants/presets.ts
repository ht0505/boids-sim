import type {
  BehaviorParams,
  BehaviorPresetId,
  EnvironmentParams,
  GraphicsPresetId,
  GraphicsSettings,
  RendererMode,
} from '../types/simulation';

export const MIN_BOIDS = 50;
export const MAX_BOIDS = 10000;
export const MAX_BOIDS_WEBGL2 = MAX_BOIDS;
export const MAX_BOIDS_WEBGPU = 100000;
export const MIN_PREDATORS = 0;
export const MAX_PREDATORS = 10;

export const WORLD_BOUNDS = {
  rx: 48,
  ry: 26,
  rz: 46,
  centerY: -2,
} as const;

export interface GraphicsPresetConfig {
  label: string;
  defaultFishCount: number;
  settings: GraphicsSettings;
}

export const GRAPHICS_PRESETS: Record<
  Exclude<GraphicsPresetId, 'custom'>,
  GraphicsPresetConfig
> = {
  mobile: {
    label: 'Mobile',
    defaultFishCount: 280,
    settings: {
      preset: 'mobile',
      dpr: 1.0,
      shadows: false,
      shadowMapSize: 512,
      godRays: 'low',
      bloom: false,
      fishDetail: 'low',
      fishShading: 'fast',
      antialias: false,
    },
  },
  standard: {
    label: 'Standard',
    defaultFishCount: 550,
    settings: {
      preset: 'standard',
      dpr: 1.5,
      shadows: true,
      shadowMapSize: 1024,
      godRays: 'medium',
      bloom: false,
      fishDetail: 'high',
      fishShading: 'pbr',
      antialias: false,
    },
  },
  ultra: {
    label: 'Ultra',
    defaultFishCount: 1200,
    settings: {
      preset: 'ultra',
      dpr: 2.0,
      shadows: true,
      shadowMapSize: 2048,
      godRays: 'high',
      bloom: true,
      fishDetail: 'high',
      fishShading: 'pbr',
      antialias: false,
    },
  },
};

export interface BehaviorPresetConfig {
  label: string;
  params: BehaviorParams;
}

export const BEHAVIOR_PRESET_ORDER: ReadonlyArray<
  Exclude<BehaviorPresetId, 'custom'>
> = ['baitBall', 'calmSchool', 'panic'];

export const BEHAVIOR_PRESETS: Record<
  Exclude<BehaviorPresetId, 'custom'>,
  BehaviorPresetConfig
> = {
  baitBall: {
    label: 'Bait Ball',
    params: {
      separation: 1.8,
      alignment: 1.2,
      cohesion: 1.5,
      visionRadius: 45.0,
      maxSpeed: 3.5,
      avoidPredator: 2.5,
    },
  },
  calmSchool: {
    label: 'Calm School',
    params: {
      separation: 1.5,
      alignment: 2.2,
      cohesion: 1.0,
      visionRadius: 38.0,
      maxSpeed: 2.2,
      avoidPredator: 1.8,
    },
  },
  panic: {
    label: 'Panic',
    params: {
      separation: 2.8,
      alignment: 0.7,
      cohesion: 0.6,
      visionRadius: 30.0,
      maxSpeed: 5.0,
      avoidPredator: 4.0,
    },
  },
};

export function createDefaultEnvironmentParams(
  preset: Exclude<GraphicsPresetId, 'custom'>,
): EnvironmentParams {
  return {
    waterClarity: 0.65,
    sunlightIntensity: 1.15,
    blueTint: 0.75,
    fishCount: GRAPHICS_PRESETS[preset].defaultFishCount,
    predatorCount: 1,
  };
}

export function detectInitialGraphicsPreset(): Exclude<
  GraphicsPresetId,
  'custom'
> {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') {
    return 'standard';
  }

  const ua = navigator.userAgent || '';
  const isMobileUa =
    /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(ua);
  const cores = navigator.hardwareConcurrency ?? 4;
  const width = window.innerWidth;

  if (isMobileUa || width < 768 || cores <= 4) {
    return 'mobile';
  }

  if (cores >= 12 && width >= 1440 && window.devicePixelRatio >= 1) {
    return 'ultra';
  }

  return 'standard';
}

export function isWebGPUSupported(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

export function detectInitialRendererMode(): RendererMode {
  if (typeof window === 'undefined') {
    return 'webgl2';
  }
  const param = new URLSearchParams(window.location.search).get('renderer');
  if (param === 'webgpu' && isWebGPUSupported()) {
    return 'webgpu';
  }
  return 'webgl2';
}
