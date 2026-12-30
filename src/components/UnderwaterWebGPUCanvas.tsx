import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import { pass } from 'three/tsl';
import { PostProcessing, WebGPURenderer } from 'three/webgpu';
import { FpsMeter } from '../core/fpsMeter';
import { createWebGPUBoidsCompute } from '../core/webgpu/boidsCompute';
import { createUnderwaterEnvironmentWebGPU } from '../core/webgpu/environmentWebGPU';
import {
  createWebGPUKampachiMesh,
  createWebGPUSardineMesh,
} from '../core/webgpu/fishWebGPU';
import type {
  BehaviorParams,
  CameraMode,
  EnvironmentParams,
  GraphicsSettings,
  SimulationStats,
} from '../types/simulation';

interface UnderwaterWebGPUCanvasProps {
  behaviorParams: BehaviorParams;
  envParams: EnvironmentParams;
  graphics: GraphicsSettings;
  cameraMode: CameraMode;
  resetToken: number;
  onStatsUpdate: (stats: SimulationStats) => void;
  onFallbackToWebGL2: (reason: string) => void;
}

export default function UnderwaterWebGPUCanvas({
  behaviorParams,
  envParams,
  graphics,
  cameraMode,
  resetToken,
  onStatsUpdate,
  onFallbackToWebGL2,
}: UnderwaterWebGPUCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const behaviorRef = useRef(behaviorParams);
  const envRef = useRef(envParams);
  const graphicsRef = useRef(graphics);
  const cameraModeRef = useRef(cameraMode);
  const onStatsRef = useRef(onStatsUpdate);
  const onFallbackRef = useRef(onFallbackToWebGL2);
  const resetFnRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    behaviorRef.current = behaviorParams;
  }, [behaviorParams]);

  useEffect(() => {
    envRef.current = envParams;
  }, [envParams]);

  useEffect(() => {
    graphicsRef.current = graphics;
  }, [graphics]);

  useEffect(() => {
    cameraModeRef.current = cameraMode;
  }, [cameraMode]);

  useEffect(() => {
    onStatsRef.current = onStatsUpdate;
  }, [onStatsUpdate]);

  useEffect(() => {
    onFallbackRef.current = onFallbackToWebGL2;
  }, [onFallbackToWebGL2]);

  const initialResetSkipped = useRef(false);
  useEffect(() => {
    if (!initialResetSkipped.current) {
      initialResetSkipped.current = true;
      return;
    }
    resetFnRef.current?.();
  }, [resetToken]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // Create a fresh canvas per effect mount to eliminate React 19 StrictMode context collisions
    const canvas = document.createElement('canvas');
    canvas.className = 'underwater-canvas';
    container.appendChild(canvas);

    let disposed = false;
    let rafId = 0;
    let resizeObserver: ResizeObserver | null = null;
    let cleanup: (() => void) | null = null;

    const boot = async () => {
      if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
        onFallbackRef.current('WebGPU is not supported in this browser.');
        return;
      }

      let renderer: WebGPURenderer;
      try {
        renderer = new WebGPURenderer({
          canvas,
          antialias: graphicsRef.current.antialias,
          powerPreference: 'high-performance',
        });
        await renderer.init();
      } catch (err) {
        if (!disposed) {
          const msg =
            err instanceof Error ? err.message : 'WebGPU initialization failed.';
          onFallbackRef.current(msg);
        }
        return;
      }

      if (disposed) {
        renderer.dispose();
        return;
      }

      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.12;
      renderer.shadowMap.enabled = graphicsRef.current.shadows;
      renderer.shadowMap.type = THREE.PCFShadowMap;

      const gpuDevice = (
        renderer.backend as unknown as { device?: GPUDevice }
      )?.device;
      const reportedErrors = new Set<string>();
      const onUncapturedError = (ev: Event) => {
        const msg =
          (ev as unknown as { error?: { message?: string } })?.error?.message ??
          'Unknown WebGPU validation error';
        if (reportedErrors.has(msg)) return;
        reportedErrors.add(msg);
        console.error('[WebGPU uncapturederror]', msg);
      };
      gpuDevice?.addEventListener('uncapturederror', onUncapturedError);

      const initialW = Math.max(container.clientWidth, 1);
      const initialH = Math.max(container.clientHeight, 1);
      const initialDpr = Math.min(Math.max(graphicsRef.current.dpr, 0.5), 2.5);
      renderer.setPixelRatio(initialDpr);
      renderer.setSize(initialW, initialH, false);

      const isWebGPU =
        (renderer.backend as unknown as { isWebGPUBackend?: boolean })
          ?.isWebGPUBackend === true;
      const rendererLabel = isWebGPU
        ? 'WebGPU Compute (Three.js)'
        : 'WebGPU->WebGL2 Fallback';

      try {
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(
          46,
          initialW / initialH,
          0.5,
          480,
        );
        camera.position.set(0, -4.0, 54);

        const controls = new OrbitControls(camera, canvas);
        controls.target.set(0, 2.4, 0);
        controls.enableDamping = true;
        controls.dampingFactor = 0.06;
        controls.enablePan = true;
        controls.minDistance = 14;
        controls.maxDistance = 140;
        controls.minPolarAngle = Math.PI * 0.14;
        controls.maxPolarAngle = Math.PI * 0.84;
        controls.update();

        // WebGPU native PostProcessing matched 1:1 to WebGL2 UnrealBloomPass(0.28, 0.52, 0.8)
        const postProcessing = new PostProcessing(renderer);
        const scenePass = pass(scene, camera);
        const scenePassColor = scenePass.getTextureNode('output');
        const bloomPass = bloom(scenePassColor, 0.28, 0.52, 0.8);
        postProcessing.outputNode = scenePassColor.add(bloomPass);

        const environment = createUnderwaterEnvironmentWebGPU(scene, renderer);
        environment.applySettings(envRef.current, graphicsRef.current);

        const computeEngine = createWebGPUBoidsCompute(
          envRef.current.fishCount,
          envRef.current.predatorCount,
        );
        resetFnRef.current = computeEngine.reset;

        const sardineBundle = createWebGPUSardineMesh(
          computeEngine,
          environment.opticsUniforms,
        );
        sardineBundle.setDetail(graphicsRef.current.fishDetail);
        sardineBundle.setShading(
          graphicsRef.current.fishShading,
          graphicsRef.current.shadows,
        );
        scene.add(
          sardineBundle.swarmMesh,
          sardineBundle.lowMesh,
          sardineBundle.highMesh,
        );

        const kampachiBundle = createWebGPUKampachiMesh(
          environment.opticsUniforms,
          computeEngine.predators,
        );
        kampachiBundle.mesh.castShadow = graphicsRef.current.shadows;
        kampachiBundle.mesh.receiveShadow = graphicsRef.current.shadows;
        scene.add(kampachiBundle.mesh);

        const dummyMatrix = new THREE.Matrix4();
        const dummyPos = new THREE.Vector3();
        const dummyQuat = new THREE.Quaternion();
        const dummyScale = new THREE.Vector3();
        const bankQuat = new THREE.Quaternion();
        const lookMatrix = new THREE.Matrix4();
        const lookTarget = new THREE.Vector3();
        const upVec = new THREE.Vector3(0, 1, 0);
        const zAxis = new THREE.Vector3(0, 0, 1);
        const desiredTarget = new THREE.Vector3();
        const prevTarget = new THREE.Vector3();
        const deltaTarget = new THREE.Vector3();
        const savedOrbitPos = camera.position.clone();
        const savedOrbitTarget = controls.target.clone();
        const predEyePos = new THREE.Vector3();
        const predForward = new THREE.Vector3(1, 0, 0);
        const smoothPredForward = new THREE.Vector3(1, 0, 0);
        const predLookAt = new THREE.Vector3();
        const predRight = new THREE.Vector3();
        const rolledUp = new THREE.Vector3(0, 1, 0);
        let prevCameraMode: CameraMode = cameraModeRef.current;

        let lastDpr = initialDpr;
        let lastWidth = initialW;
        let lastHeight = initialH;

        const handleResize = () => {
          const w = Math.max(container.clientWidth, 1);
          const h = Math.max(container.clientHeight, 1);
          const dpr = Math.min(Math.max(graphicsRef.current.dpr, 0.5), 2.5);
          lastWidth = w;
          lastHeight = h;
          lastDpr = dpr;

          camera.aspect = w / h;
          camera.updateProjectionMatrix();

          renderer.setPixelRatio(dpr);
          renderer.setSize(w, h, false);
        };

        resizeObserver = new ResizeObserver(handleResize);
        resizeObserver.observe(container);

        const fpsMeter = new FpsMeter();
        let lastFrameTime = performance.now();
        fpsMeter.reset(lastFrameTime);
        let elapsed = 0;
        let lastFishDetail = graphicsRef.current.fishDetail;
        let lastFishShading = graphicsRef.current.fishShading;

        const onVisibilityChange = () => {
          if (!document.hidden) {
            const now = performance.now();
            lastFrameTime = now;
            fpsMeter.reset(now);
          }
        };
        document.addEventListener('visibilitychange', onVisibilityChange);

        const stallTimer = window.setInterval(() => {
          if (document.hidden) return;
          const stalled = fpsMeter.checkStall();
          if (stalled) {
            onStatsRef.current({
              ...stalled,
              boidsCount: computeEngine.activeCount,
              predatorCount: computeEngine.predators.count,
              rendererLabel,
            });
          }
        }, 500);

        const animate = () => {
          if (disposed) return;
          rafId = requestAnimationFrame(animate);
          const frameStart = performance.now();
          const deltaMs = frameStart - lastFrameTime;
          lastFrameTime = frameStart;

          const dt = Math.min(Math.max(deltaMs * 0.001, 0.001), 0.05);
          elapsed += dt;

          const curEnv = envRef.current;
          const curGraphics = graphicsRef.current;

          const targetDpr = Math.min(Math.max(curGraphics.dpr, 0.5), 2.5);
          if (Math.abs(targetDpr - lastDpr) > 0.01) {
            lastDpr = targetDpr;
            renderer.setPixelRatio(targetDpr);
            renderer.setSize(lastWidth, lastHeight, false);
          }

          if (curGraphics.fishDetail !== lastFishDetail) {
            lastFishDetail = curGraphics.fishDetail;
            sardineBundle.setDetail(lastFishDetail);
          }

          if (curGraphics.fishShading !== lastFishShading) {
            lastFishShading = curGraphics.fishShading;
            sardineBundle.setShading(lastFishShading, curGraphics.shadows);
          }

          if (kampachiBundle.mesh.castShadow !== curGraphics.shadows) {
            sardineBundle.setReceiveShadow(
              curGraphics.fishShading === 'pbr' && curGraphics.shadows,
            );
            kampachiBundle.mesh.castShadow = curGraphics.shadows;
            kampachiBundle.mesh.receiveShadow = curGraphics.shadows;
          }

          computeEngine.setCounts(curEnv.fishCount, curEnv.predatorCount);
          computeEngine.stepCPU(dt, curEnv.predatorCount);
          computeEngine.syncUniforms(dt, behaviorRef.current);
          sardineBundle.setActiveCount(computeEngine.activeCount);

          const pred = computeEngine.predators;
          const pCount = pred.count;
          kampachiBundle.mesh.count = pCount;

          const curCameraMode = cameraModeRef.current;
          const inPredatorView = curCameraMode === 'predatorView' && pCount > 0;

          if (curCameraMode !== prevCameraMode) {
            if (curCameraMode === 'predatorView') {
              savedOrbitPos.copy(camera.position);
              savedOrbitTarget.copy(controls.target);
              controls.enabled = false;
              if (pCount > 0) {
                smoothPredForward
                  .set(pred.velX[0], pred.velY[0], pred.velZ[0])
                  .normalize();
                const pScale0 = pred.scale[0];
                camera.position.set(
                  pred.posX[0] + smoothPredForward.x * (2.1 * pScale0),
                  pred.posY[0] +
                    smoothPredForward.y * (2.1 * pScale0) +
                    0.22 * pScale0,
                  pred.posZ[0] + smoothPredForward.z * (2.1 * pScale0),
                );
              }
            } else if (prevCameraMode === 'predatorView') {
              camera.position.copy(savedOrbitPos);
              controls.target.copy(savedOrbitTarget);
              camera.up.set(0, 1, 0);
              controls.enabled = true;
              controls.update();
            }
            prevCameraMode = curCameraMode;
          }

          for (let p = 0; p < pCount; p++) {
            const px = pred.posX[p];
            const py = pred.posY[p];
            const pz = pred.posZ[p];
            const vx = pred.velX[p];
            const vy = pred.velY[p];
            const vz = pred.velZ[p];

            dummyPos.set(px, py, pz);
            lookTarget.set(px - vx, py - vy, pz - vz);
            lookMatrix.lookAt(dummyPos, lookTarget, upVec);
            dummyQuat.setFromRotationMatrix(lookMatrix);

            bankQuat.setFromAxisAngle(zAxis, pred.bank[p]);
            dummyQuat.multiply(bankQuat);

            const s = inPredatorView && p === 0 ? 0 : pred.scale[p];
            dummyScale.set(s, s, s);
            dummyMatrix.compose(dummyPos, dummyQuat, dummyScale);
            kampachiBundle.mesh.setMatrixAt(p, dummyMatrix);
          }
          kampachiBundle.mesh.instanceMatrix.needsUpdate = true;
          kampachiBundle.phaseAttr.needsUpdate = true;
          kampachiBundle.ampAttr.needsUpdate = true;
          kampachiBundle.bendAttr.needsUpdate = true;

          const targetFov = inPredatorView ? 64 : 46;
          if (Math.abs(camera.fov - targetFov) > 0.05) {
            camera.fov += (targetFov - camera.fov) * (1 - Math.exp(-5.0 * dt));
            camera.updateProjectionMatrix();
          }

          if (inPredatorView) {
            predForward.set(pred.velX[0], pred.velY[0], pred.velZ[0]);
            if (predForward.lengthSq() > 0.0001) {
              predForward.normalize();
            }
            smoothPredForward
              .lerp(predForward, 1 - Math.exp(-9.0 * dt))
              .normalize();

            const pScale0 = pred.scale[0];
            predEyePos.set(
              pred.posX[0] + smoothPredForward.x * (2.1 * pScale0),
              pred.posY[0] +
                smoothPredForward.y * (2.1 * pScale0) +
                0.22 * pScale0,
              pred.posZ[0] + smoothPredForward.z * (2.1 * pScale0),
            );
            camera.position.lerp(predEyePos, 1 - Math.exp(-18.0 * dt));

            predRight.crossVectors(smoothPredForward, upVec).normalize();
            rolledUp
              .copy(upVec)
              .addScaledVector(predRight, pred.bank[0] * 0.42)
              .normalize();
            camera.up.copy(rolledUp);

            predLookAt
              .copy(camera.position)
              .addScaledVector(smoothPredForward, 26);
            camera.lookAt(predLookAt);
          } else {
            camera.up.set(0, 1, 0);
            if (curCameraMode === 'followSchool') {
              prevTarget.copy(controls.target);
              desiredTarget.set(
                computeEngine.schoolCenter.x,
                computeEngine.schoolCenter.y + 1.5,
                computeEngine.schoolCenter.z,
              );
              controls.target.lerp(desiredTarget, 1 - Math.exp(-2.8 * dt));
              deltaTarget.subVectors(controls.target, prevTarget);
              camera.position.add(deltaTarget);
            }
            if (controls.enabled) {
              controls.update();
            }
          }

          environment.update(elapsed, curEnv, curGraphics);

          try {
            void renderer.compute(computeEngine.stepComputePasses());
            if (curGraphics.bloom) {
              postProcessing.render();
            } else {
              renderer.render(scene, camera);
            }
          } catch (err) {
            console.error('[WebGPU] Frame render failed:', err);
            disposed = true;
            cancelAnimationFrame(rafId);
            const msg =
              err instanceof Error ? err.message : 'WebGPU render error.';
            onFallbackRef.current(msg);
            return;
          }

          const frameEnd = performance.now();
          const sample = fpsMeter.recordFrame(frameEnd - frameStart, frameEnd);
          if (sample) {
            onStatsRef.current({
              ...sample,
              boidsCount: computeEngine.activeCount,
              predatorCount: pCount,
              rendererLabel,
            });
          }
        };

        cleanup = () => {
          cancelAnimationFrame(rafId);
          window.clearInterval(stallTimer);
          document.removeEventListener('visibilitychange', onVisibilityChange);
          resizeObserver?.disconnect();
          gpuDevice?.removeEventListener('uncapturederror', onUncapturedError);
          controls.dispose();
          environment.dispose();
          scene.remove(
            sardineBundle.swarmMesh,
            sardineBundle.lowMesh,
            sardineBundle.highMesh,
            kampachiBundle.mesh,
          );
          sardineBundle.dispose();
          kampachiBundle.dispose();
          computeEngine.dispose();
          postProcessing.dispose();
          renderer.dispose();
          resetFnRef.current = null;
        };

        rafId = requestAnimationFrame(animate);
      } catch (err) {
        console.error('[WebGPU] Scene setup failed:', err);
        renderer.dispose();
        if (!disposed) {
          const msg =
            err instanceof Error ? err.message : 'WebGPU scene setup failed.';
          onFallbackRef.current(msg);
        }
      }
    };

    void boot();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      cleanup?.();
      canvas.remove();
    };
  }, []);

  return <div ref={containerRef} className="canvas-container" />;
}
