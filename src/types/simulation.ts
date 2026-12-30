export type GraphicsPresetId = 'mobile' | 'standard' | 'ultra' | 'custom';

export type GodRayQuality = 'off' | 'low' | 'medium' | 'high';

export type FishDetail = 'swarm' | 'low' | 'high';

export type FishShading = 'pbr' | 'fast';

export type BehaviorPresetId = 'baitBall' | 'calmSchool' | 'panic' | 'custom';

export type CameraMode = 'freeOrbit' | 'followSchool' | 'predatorView';

export type RendererMode = 'webgl2' | 'webgpu';

export interface BehaviorParams {
  separation: number;
  alignment: number;
  cohesion: number;
  visionRadius: number;
  maxSpeed: number;
  avoidPredator: number;
}

export interface EnvironmentParams {
  waterClarity: number;
  sunlightIntensity: number;
  blueTint: number;
  fishCount: number;
  predatorCount: number;
}

export interface GraphicsSettings {
  preset: GraphicsPresetId;
  dpr: number;
  shadows: boolean;
  shadowMapSize: 512 | 1024 | 2048;
  godRays: GodRayQuality;
  bloom: boolean;
  fishDetail: FishDetail;
  fishShading: FishShading;
  antialias: boolean;
}

export interface SimulationStats {
  fps: number;
  frameMs: number;
  cpuMs: number;
  boidsCount: number;
  predatorCount: number;
  rendererLabel: string;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}
