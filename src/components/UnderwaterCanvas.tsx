import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { MAX_BOIDS, MAX_PREDATORS } from '../constants/presets';
import { BoidsEngine } from '../core/boidsEngine';
import { FpsMeter } from '../core/fpsMeter';
import {
  createUnderwaterEnvironment,
  getFogDensity,
} from '../core/environment';
import { createKampachiAsset, createSardineAsset } from '../core/fishGeometry';
import type {
  BehaviorParams,
  CameraMode,
  EnvironmentParams,
  GraphicsSettings,
  SimulationStats,
} from '../types/simulation';

interface UnderwaterCanvasProps {
  behaviorParams: BehaviorParams;
  envParams: EnvironmentParams;
  graphics: GraphicsSettings;
  cameraMode: CameraMode;
  resetToken: number;
  onStatsUpdate: (stats: SimulationStats) => void;
}

export function UnderwaterCanvas({
  behaviorParams,
  envParams,
  graphics,
  cameraMode,
  resetToken,
  onStatsUpdate,
}: UnderwaterCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const behaviorRef = useRef(behaviorParams);
  const envRef = useRef(envParams);
  const graphicsRef = useRef(graphics);
  const cameraModeRef = useRef(cameraMode);
  const onStatsRef = useRef(onStatsUpdate);
  const engineRef = useRef<BoidsEngine | null>(null);

  useEffect(() => {
    behaviorRef.current = behaviorParams;
  }, [behaviorParams]);

  useEffect(() => {
    envRef.current = envParams;
    engineRef.current?.setCounts(envParams.fishCount, envParams.predatorCount);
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

  const initialResetSkipped = useRef(false);
  useEffect(() => {
    if (!initialResetSkipped.current) {
      initialResetSkipped.current = true;
      return;
    }
    engineRef.current?.reset();
  }, [resetToken]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // Create a fresh canvas per effect mount to eliminate React 19 StrictMode context collisions
    const canvas = document.createElement('canvas');
    canvas.className = 'underwater-canvas';
    container.appendChild(canvas);

    const renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: graphicsRef.current.antialias,
      powerPreference: 'high-performance',
    });
    const isWebGL2 = renderer.capabilities.isWebGL2;
    const rendererLabel = isWebGL2 ? 'WebGL2 (Three.js)' : 'WebGL (Three.js)';

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.shadowMap.enabled = graphicsRef.current.shadows;
    renderer.shadowMap.type = THREE.PCFShadowMap;

    const initialW = Math.max(container.clientWidth, 1);
    const initialH = Math.max(container.clientHeight, 1);
    const initialDpr = Math.min(graphicsRef.current.dpr, 2.5);
    renderer.setPixelRatio(initialDpr);
    renderer.setSize(initialW, initialH, false);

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

    const composer = new EffectComposer(renderer);
    composer.setPixelRatio(initialDpr);
    composer.setSize(initialW, initialH);

    const renderPass = new RenderPass(scene, camera);
    composer.addPass(renderPass);

    const bloomPass = new UnrealBloomPass(
      new THREE.Vector2(
        Math.max(1, Math.floor(initialW * initialDpr * 0.5)),
        Math.max(1, Math.floor(initialH * initialDpr * 0.5)),
      ),
      0.28,
      0.52,
      0.8,
    );
    composer.addPass(bloomPass);

    const syncBloomResolution = (w: number, h: number, dpr: number) => {
      bloomPass.setSize(
        Math.max(1, Math.floor(w * dpr * 0.5)),
        Math.max(1, Math.floor(h * dpr * 0.5)),
      );
    };

    const outputPass = new OutputPass();
    composer.addPass(outputPass);

    const environment = createUnderwaterEnvironment(scene, renderer);
    environment.applySettings(envRef.current, graphicsRef.current);

    const engine = new BoidsEngine(
      envRef.current.fishCount,
      envRef.current.predatorCount,
    );
    engineRef.current = engine;

    // Sardine InstancedMesh with continuous phase, burst-and-glide amplitude, and spine turn bend
    const sardineAsset = createSardineAsset();
    const sardinePhaseAttr = new THREE.InstancedBufferAttribute(
      engine.swimPhase,
      1,
    );
    const sardineAmpAttr = new THREE.InstancedBufferAttribute(
      engine.swimAmp,
      1,
    );
    const sardineBendAttr = new THREE.InstancedBufferAttribute(
      engine.turnBend,
      1,
    );
    sardinePhaseAttr.setUsage(THREE.DynamicDrawUsage);
    sardineAmpAttr.setUsage(THREE.DynamicDrawUsage);
    sardineBendAttr.setUsage(THREE.DynamicDrawUsage);
    sardineAsset.highGeometry.setAttribute('aPhase', sardinePhaseAttr);
    sardineAsset.highGeometry.setAttribute('aSwimAmp', sardineAmpAttr);
    sardineAsset.highGeometry.setAttribute('aTurnBend', sardineBendAttr);
    sardineAsset.lowGeometry.setAttribute('aPhase', sardinePhaseAttr);
    sardineAsset.lowGeometry.setAttribute('aSwimAmp', sardineAmpAttr);
    sardineAsset.lowGeometry.setAttribute('aTurnBend', sardineBendAttr);
    sardineAsset.swarmGeometry.setAttribute('aPhase', sardinePhaseAttr);
    sardineAsset.swarmGeometry.setAttribute('aSwimAmp', sardineAmpAttr);
    sardineAsset.swarmGeometry.setAttribute('aTurnBend', sardineBendAttr);

    const pickSardineGeo = (detail: GraphicsSettings['fishDetail']) =>
      detail === 'swarm'
        ? sardineAsset.swarmGeometry
        : detail === 'low'
          ? sardineAsset.lowGeometry
          : sardineAsset.highGeometry;

    let lastFishDetail = graphicsRef.current.fishDetail;
    let lastFishShading = graphicsRef.current.fishShading;
    const sardineMesh = new THREE.InstancedMesh(
      pickSardineGeo(lastFishDetail),
      lastFishShading === 'fast'
        ? sardineAsset.fastMaterial
        : sardineAsset.material,
      MAX_BOIDS,
    );
    sardineMesh.customDepthMaterial = sardineAsset.depthMaterial;
    sardineMesh.frustumCulled = false;
    // Skip expensive sardine depth-pass shadows; hero Kampachi still casts shadows onto the school
    sardineMesh.castShadow = false;
    sardineMesh.receiveShadow =
      lastFishShading === 'pbr' && graphicsRef.current.shadows;
    sardineMesh.count = engine.boidCount;
    sardineMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(sardineMesh);

    // Kampachi predator InstancedMesh
    const kampachiAsset = createKampachiAsset();
    const predPhaseAttr = new THREE.InstancedBufferAttribute(
      engine.predSwimPhase,
      1,
    );
    const predAmpAttr = new THREE.InstancedBufferAttribute(
      engine.predSwimAmp,
      1,
    );
    const predBendAttr = new THREE.InstancedBufferAttribute(
      engine.predTurnBend,
      1,
    );
    predPhaseAttr.setUsage(THREE.DynamicDrawUsage);
    predAmpAttr.setUsage(THREE.DynamicDrawUsage);
    predBendAttr.setUsage(THREE.DynamicDrawUsage);
    kampachiAsset.geometry.setAttribute('aPhase', predPhaseAttr);
    kampachiAsset.geometry.setAttribute('aSwimAmp', predAmpAttr);
    kampachiAsset.geometry.setAttribute('aTurnBend', predBendAttr);

    const predatorMesh = new THREE.InstancedMesh(
      kampachiAsset.geometry,
      kampachiAsset.material,
      MAX_PREDATORS,
    );
    predatorMesh.customDepthMaterial = kampachiAsset.depthMaterial;
    predatorMesh.frustumCulled = false;
    predatorMesh.castShadow = graphicsRef.current.shadows;
    predatorMesh.receiveShadow = graphicsRef.current.shadows;
    predatorMesh.count = engine.predatorCount;
    predatorMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(predatorMesh);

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
      const dpr = Math.min(graphicsRef.current.dpr, 2.5);
      lastWidth = w;
      lastHeight = h;
      lastDpr = dpr;

      camera.aspect = w / h;
      camera.updateProjectionMatrix();

      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      composer.setPixelRatio(dpr);
      composer.setSize(w, h);
      syncBloomResolution(w, h, dpr);
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    let rafId = 0;
    const fpsMeter = new FpsMeter();
    let lastFrameTime = performance.now();
    fpsMeter.reset(lastFrameTime);
    let elapsed = 0;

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
          boidsCount: engine.boidCount,
          predatorCount: engine.predatorCount,
          rendererLabel,
        });
      }
    }, 500);

    const animate = () => {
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
        composer.setPixelRatio(targetDpr);
        composer.setSize(lastWidth, lastHeight);
        syncBloomResolution(lastWidth, lastHeight, targetDpr);
      }

      if (curGraphics.fishDetail !== lastFishDetail) {
        lastFishDetail = curGraphics.fishDetail;
        sardineMesh.geometry = pickSardineGeo(lastFishDetail);
      }

      if (curGraphics.fishShading !== lastFishShading) {
        lastFishShading = curGraphics.fishShading;
        sardineMesh.material =
          lastFishShading === 'fast'
            ? sardineAsset.fastMaterial
            : sardineAsset.material;
        sardineMesh.receiveShadow =
          lastFishShading === 'pbr' && curGraphics.shadows;
      }

      if (predatorMesh.castShadow !== curGraphics.shadows) {
        sardineMesh.receiveShadow =
          curGraphics.fishShading === 'pbr' && curGraphics.shadows;
        predatorMesh.castShadow = curGraphics.shadows;
        predatorMesh.receiveShadow = curGraphics.shadows;
      }

      engine.setCounts(curEnv.fishCount, curEnv.predatorCount);
      engine.step(dt, behaviorRef.current);

      // Sync shared optical underwater scattering uniforms identically across both fish species
      const fogDensity = getFogDensity(curEnv.waterClarity);

      sardineAsset.uniforms.uTime.value = elapsed;
      sardineAsset.uniforms.uSunIntensity.value = curEnv.sunlightIntensity;
      sardineAsset.uniforms.uClarity.value = curEnv.waterClarity;
      sardineAsset.uniforms.uFogDensity.value = fogDensity;
      sardineAsset.uniforms.uBlueTint.value = curEnv.blueTint;

      kampachiAsset.uniforms.uTime.value = elapsed;
      kampachiAsset.uniforms.uSunIntensity.value = curEnv.sunlightIntensity;
      kampachiAsset.uniforms.uClarity.value = curEnv.waterClarity;
      kampachiAsset.uniforms.uFogDensity.value = fogDensity;
      kampachiAsset.uniforms.uBlueTint.value = curEnv.blueTint;

      const bCount = engine.boidCount;
      sardineMesh.count = bCount;
      for (let i = 0; i < bCount; i++) {
        const px = engine.posX[i];
        const py = engine.posY[i];
        const pz = engine.posZ[i];
        const vx = engine.velX[i];
        const vy = engine.velY[i];
        const vz = engine.velZ[i];

        dummyPos.set(px, py, pz);
        lookTarget.set(px - vx, py - vy, pz - vz);
        lookMatrix.lookAt(dummyPos, lookTarget, upVec);
        dummyQuat.setFromRotationMatrix(lookMatrix);

        bankQuat.setFromAxisAngle(zAxis, engine.bank[i]);
        dummyQuat.multiply(bankQuat);

        const s = engine.scale[i];
        dummyScale.set(s, s, s);
        dummyMatrix.compose(dummyPos, dummyQuat, dummyScale);
        sardineMesh.setMatrixAt(i, dummyMatrix);
      }
      sardineMesh.instanceMatrix.needsUpdate = true;
      sardinePhaseAttr.needsUpdate = true;
      sardineAmpAttr.needsUpdate = true;
      sardineBendAttr.needsUpdate = true;

      const pCount = engine.predatorCount;
      predatorMesh.count = pCount;
      const curCameraMode = cameraModeRef.current;
      const inPredatorView = curCameraMode === 'predatorView' && pCount > 0;

      // Transition cleanly into / out of first-person Predator View
      if (curCameraMode !== prevCameraMode) {
        if (curCameraMode === 'predatorView') {
          savedOrbitPos.copy(camera.position);
          savedOrbitTarget.copy(controls.target);
          controls.enabled = false;
          if (pCount > 0) {
            smoothPredForward
              .set(engine.predVelX[0], engine.predVelY[0], engine.predVelZ[0])
              .normalize();
            const pScale0 = engine.predScale[0];
            camera.position.set(
              engine.predPosX[0] + smoothPredForward.x * (2.1 * pScale0),
              engine.predPosY[0] +
                smoothPredForward.y * (2.1 * pScale0) +
                0.22 * pScale0,
              engine.predPosZ[0] + smoothPredForward.z * (2.1 * pScale0),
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
        const px = engine.predPosX[p];
        const py = engine.predPosY[p];
        const pz = engine.predPosZ[p];
        const vx = engine.predVelX[p];
        const vy = engine.predVelY[p];
        const vz = engine.predVelZ[p];

        dummyPos.set(px, py, pz);
        lookTarget.set(px - vx, py - vy, pz - vz);
        lookMatrix.lookAt(dummyPos, lookTarget, upVec);
        dummyQuat.setFromRotationMatrix(lookMatrix);

        bankQuat.setFromAxisAngle(zAxis, engine.predBank[p]);
        dummyQuat.multiply(bankQuat);

        // Hide host predator 0 mesh while viewing from its own eyes to prevent clipping
        const s = inPredatorView && p === 0 ? 0 : engine.predScale[p];
        dummyScale.set(s, s, s);
        dummyMatrix.compose(dummyPos, dummyQuat, dummyScale);
        predatorMesh.setMatrixAt(p, dummyMatrix);
      }
      predatorMesh.instanceMatrix.needsUpdate = true;
      predPhaseAttr.needsUpdate = true;
      predAmpAttr.needsUpdate = true;
      predBendAttr.needsUpdate = true;

      // Smoothly transition FOV (wide hunting FOV in Predator View)
      const targetFov = inPredatorView ? 64 : 46;
      if (Math.abs(camera.fov - targetFov) > 0.05) {
        camera.fov += (targetFov - camera.fov) * (1 - Math.exp(-5.0 * dt));
        camera.updateProjectionMatrix();
      }

      if (inPredatorView) {
        predForward.set(engine.predVelX[0], engine.predVelY[0], engine.predVelZ[0]);
        if (predForward.lengthSq() > 0.0001) {
          predForward.normalize();
        }
        smoothPredForward
          .lerp(predForward, 1 - Math.exp(-9.0 * dt))
          .normalize();

        const pScale0 = engine.predScale[0];
        predEyePos.set(
          engine.predPosX[0] + smoothPredForward.x * (2.1 * pScale0),
          engine.predPosY[0] +
            smoothPredForward.y * (2.1 * pScale0) +
            0.22 * pScale0,
          engine.predPosZ[0] + smoothPredForward.z * (2.1 * pScale0),
        );
        camera.position.lerp(predEyePos, 1 - Math.exp(-18.0 * dt));

        // Subtle banking roll synced to predator turns
        predRight.crossVectors(smoothPredForward, upVec).normalize();
        rolledUp
          .copy(upVec)
          .addScaledVector(predRight, engine.predBank[0] * 0.42)
          .normalize();
        camera.up.copy(rolledUp);

        predLookAt.copy(camera.position).addScaledVector(smoothPredForward, 26);
        camera.lookAt(predLookAt);
      } else {
        camera.up.set(0, 1, 0);
        if (curCameraMode === 'followSchool') {
          prevTarget.copy(controls.target);
          desiredTarget.set(
            engine.schoolCenter.x,
            engine.schoolCenter.y + 1.5,
            engine.schoolCenter.z,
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

      if (curGraphics.bloom) {
        composer.render();
      } else {
        renderer.render(scene, camera);
      }

      const frameEnd = performance.now();
      const sample = fpsMeter.recordFrame(frameEnd - frameStart, frameEnd);
      if (sample) {
        onStatsRef.current({
          ...sample,
          boidsCount: bCount,
          predatorCount: pCount,
          rendererLabel,
        });
      }
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      window.clearInterval(stallTimer);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      resizeObserver.disconnect();
      controls.dispose();
      environment.dispose();

      scene.remove(sardineMesh, predatorMesh);
      sardineAsset.dispose();
      kampachiAsset.dispose();

      composer.dispose();
      renderer.dispose();
      engineRef.current = null;
      canvas.remove();
    };
  }, []);

  return <div ref={containerRef} className="canvas-container" />;
}
