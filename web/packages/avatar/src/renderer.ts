/** three.js scene for the avatar: a pure function of (AvatarParams, state, time). */
import type { BaseState } from "@cumulus/protocol";
import * as THREE from "three";
import { StatusPill } from "./hud";
import {
  DEFAULT_PALETTE,
  type Palette,
  paletteNamed,
  type Rgb,
  STORM,
  TINT_COOL,
  TINT_MAX,
  TINT_WARM,
} from "./palettes";
import type { AvatarParams } from "./params";
import {
  BACKDROP_FRAG,
  BODY_FRAG,
  BODY_VERT,
  FULLSCREEN_VERT,
  HALO_FRAG,
  HALO_VERT,
  RAIN_FRAG,
  RAIN_VERT,
  RAINBOW_FRAG,
  RAINBOW_VERT,
} from "./shaders";
import { buildCloudGeometry, FACE } from "./shape";

export interface RendererOptions {
  width: number;
  height: number;
  /** Mesh tessellation; lower for CPU rendering. */
  quality?: "low" | "high";
  showStatus?: boolean;
  /** Color scheme name from palettes.ts. */
  palette?: string;
}

export class AvatarRenderer {
  readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly backdropScene = new THREE.Scene();
  private readonly backdropCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly rig = new THREE.Group();
  private readonly bodyUniforms;
  private palette: Palette | null = null;
  private storm = 0;
  private readonly haloUniforms;
  private readonly backdropUniforms;
  private readonly dots: THREE.Mesh[] = [];
  private readonly rain: THREE.Points;
  private readonly rainUniforms = { uTime: { value: 0 }, uRain: { value: 0 } };
  private readonly rainbow: THREE.Mesh;
  private readonly rainbowUniforms = { uRainbow: { value: 0 } };
  private readonly pill: StatusPill | null;
  private readonly disposables: { dispose(): void }[] = [];

  constructor(canvas: HTMLCanvasElement | OffscreenCanvas, opts: RendererOptions) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: opts.quality !== "low",
      alpha: false,
      powerPreference: "low-power",
      preserveDrawingBuffer: false,
    });
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(opts.width, opts.height, false);
    this.renderer.autoClear = false;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.camera = new THREE.PerspectiveCamera(30, opts.width / opts.height, 0.1, 50);
    this.camera.position.set(0, 0.08, 5.9);
    this.camera.lookAt(0, 0, 0);

    // backdrop
    this.backdropUniforms = {
      uTime: { value: 0 },
      uResolution: { value: new THREE.Vector2(opts.width, opts.height) },
      uSparkle: { value: 0 },
    };
    const backdropMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: BACKDROP_FRAG,
      uniforms: this.backdropUniforms,
      depthWrite: false,
      depthTest: false,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), backdropMat);
    this.backdropScene.add(quad);
    this.disposables.push(backdropMat, quad.geometry);

    // body
    const detail = opts.quality === "low" ? ([64, 44] as const) : ([112, 76] as const);
    const geometry = buildCloudGeometry(detail[0], detail[1]);
    this.bodyUniforms = {
      uTime: { value: 0 },
      uWobble: { value: 0.35 },
      uGlow: { value: 0.5 },
      uWarmth: { value: 0 },
      uCoreMid: { value: new THREE.Color() },
      uCoreTop: { value: new THREE.Color() },
      uBase: { value: new THREE.Color() },
      uGlass: { value: new THREE.Color() },
      uFeature: { value: new THREE.Color() },
      uHalo: { value: new THREE.Color() },
      uHue: { value: 0 },
      uTintWarm: { value: new THREE.Color(...TINT_WARM) },
      uTintCool: { value: new THREE.Color(...TINT_COOL) },
      uTintMax: { value: TINT_MAX },
      uDim: { value: 0 },
      uLook: { value: new THREE.Vector2() },
      uEye: { value: new THREE.Vector4(1, 0, 1, 0) },
      uSquint: { value: 0 },
      uMouth: { value: new THREE.Vector4(0.4, 0, 1, 0) },
      uBlush: { value: 0.2 },
      uFace: { value: new THREE.Vector3(FACE.eyeY, FACE.eyeSpacing, FACE.mouthY) },
    };
    const bodyMat = new THREE.ShaderMaterial({
      vertexShader: BODY_VERT,
      fragmentShader: BODY_FRAG,
      uniforms: this.bodyUniforms,
      transparent: true,
    });
    const body = new THREE.Mesh(geometry, bodyMat);
    body.renderOrder = 2;

    this.haloUniforms = {
      uGlow: { value: 0.5 },
      uColor: { value: new THREE.Color(0.55, 0.9, 1.0) },
      uWarm: { value: new THREE.Color() },
    };
    const haloMat = new THREE.ShaderMaterial({
      vertexShader: HALO_VERT,
      fragmentShader: HALO_FRAG,
      uniforms: this.haloUniforms,
      side: THREE.BackSide,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const halo = new THREE.Mesh(geometry, haloMat);
    halo.scale.setScalar(1.07);
    halo.renderOrder = 1;

    this.rig.add(halo, body);
    this.scene.add(this.rig);
    this.disposables.push(geometry, bodyMat, haloMat);

    // thinking dots
    const dotGeo = new THREE.SphereGeometry(0.075, 16, 12);
    const dotMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.85, 0.78, 1.0),
      transparent: true,
    });
    for (let i = 0; i < 3; i++) {
      const dot = new THREE.Mesh(dotGeo, dotMat);
      this.dots.push(dot);
      this.scene.add(dot);
    }
    this.disposables.push(dotGeo, dotMat);

    // rain: drops fall from the cloud's underside (part of the rig, so they follow it)
    const drops = 70;
    const seeds = new Float32Array(drops * 2);
    for (let i = 0; i < drops; i++) {
      seeds[2 * i] = ((i * 0.6180339) % 1) * 2 - 1;
      seeds[2 * i + 1] = (i * 0.7548776) % 1;
    }
    const rainGeo = new THREE.BufferGeometry();
    rainGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(drops * 3), 3));
    rainGeo.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 2));
    const rainMat = new THREE.ShaderMaterial({
      vertexShader: RAIN_VERT,
      fragmentShader: RAIN_FRAG,
      uniforms: this.rainUniforms,
      transparent: true,
      depthWrite: false,
    });
    this.rain = new THREE.Points(rainGeo, rainMat);
    this.rain.frustumCulled = false;
    this.rain.visible = false;
    this.rig.add(this.rain);

    // rainbow: an arc behind the cloud that stays put while the cloud twirls
    const bowGeo = new THREE.TorusGeometry(1.55, 0.2, 12, 64, Math.PI);
    const bowMat = new THREE.ShaderMaterial({
      vertexShader: RAINBOW_VERT,
      fragmentShader: RAINBOW_FRAG,
      uniforms: this.rainbowUniforms,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.rainbow = new THREE.Mesh(bowGeo, bowMat);
    this.rainbow.position.set(0, -0.35, -0.9);
    this.rainbow.renderOrder = 0;
    this.rainbow.visible = false;
    this.scene.add(this.rainbow);
    this.disposables.push(rainGeo, rainMat, bowGeo, bowMat);

    this.pill = opts.showStatus === false ? null : new StatusPill(opts.width, opts.height);
    if (!this.setPalette(opts.palette ?? DEFAULT_PALETTE)) this.setPalette(DEFAULT_PALETTE);
  }

  /** Switch the color scheme; unknown names are ignored. Returns whether it applied. */
  setPalette(name: string): boolean {
    const p = paletteNamed(name);
    if (!p) return false;
    this.palette = p;
    this.applyColors(this.storm);
    return true;
  }

  /** The palette's colors, blended toward the storm by `storm` (0..1). */
  private applyColors(storm: number): void {
    const p = this.palette;
    if (!p) return;
    const k = Math.min(1, Math.max(0, storm));
    const mix = (a: Rgb, b: Rgb): Rgb => [
      a[0] + (b[0] - a[0]) * k,
      a[1] + (b[1] - a[1]) * k,
      a[2] + (b[2] - a[2]) * k,
    ];
    const u = this.bodyUniforms;
    u.uCoreMid.value.setRGB(...mix(p.coreMid, STORM.coreMid));
    u.uCoreTop.value.setRGB(...mix(p.coreTop, STORM.coreTop));
    u.uBase.value.setRGB(...mix(p.base, STORM.base));
    u.uGlass.value.setRGB(...mix(p.glass, STORM.glass));
    u.uFeature.value.setRGB(...mix(p.feature, STORM.feature));
    u.uHalo.value.setRGB(...mix(p.halo, STORM.halo));
    this.haloUniforms.uWarm.value.setRGB(...mix(p.base, STORM.base));
  }

  render(p: AvatarParams, base: BaseState, timeMs: number): void {
    const t = timeMs / 1000;
    const storm = Math.min(1, Math.max(0, p.storm));
    if (Math.abs(storm - this.storm) > 1e-3) {
      this.storm = storm;
      this.applyColors(storm);
    }
    const bu = this.bodyUniforms;
    bu.uTime.value = t;
    bu.uWobble.value = p.wobble;
    bu.uGlow.value = p.glow;
    bu.uWarmth.value = p.warmth;
    bu.uHue.value = p.hue;
    bu.uDim.value = p.dim;
    bu.uLook.value.set(p.lookX, p.lookY);
    bu.uEye.value.set(p.eyeOpen, p.eyeSmile, p.eyeSize, p.eyeTilt);
    bu.uSquint.value = p.eyeSquint;
    bu.uMouth.value.set(p.mouthCurve, p.mouthOpen, p.mouthWidth, p.mouthSkew);
    bu.uBlush.value = p.blush;
    this.haloUniforms.uGlow.value = p.glow;
    this.backdropUniforms.uTime.value = t;
    this.backdropUniforms.uSparkle.value = p.sparkle;

    const sx = p.scale * (1 + p.squash * 0.5);
    const sy = p.scale * (1 - p.squash);
    this.rig.position.set(p.posX, p.posY - 0.05, 0);
    this.rig.rotation.set(p.rotX, p.rotY, p.rotZ);
    this.rig.scale.set(sx, sy, sx);

    this.rainUniforms.uTime.value = t;
    this.rainUniforms.uRain.value = p.rain;
    this.rain.visible = p.rain > 0.01; // skip the draw entirely when invisible (CPU budget)
    this.rainbowUniforms.uRainbow.value = p.rainbow;
    this.rainbow.visible = p.rainbow > 0.01;

    // thinking dots orbit above the head, popping in one after another
    this.dots.forEach((dot, i) => {
      const phase = t * 2.2 + (i * Math.PI * 2) / 3;
      const vis = Math.min(1, Math.max(0, p.thinkingDots * 1.6 - i * 0.25));
      dot.visible = vis > 0.02;
      dot.position.set(
        0.95 + 0.28 * Math.cos(phase) + i * 0.02,
        1.05 + 0.14 * Math.sin(phase * 1.3) + p.posY,
        0.3,
      );
      dot.scale.setScalar(vis * (0.75 + 0.25 * Math.sin(t * 5 + i)));
    });

    const r = this.renderer;
    r.clear();
    r.render(this.backdropScene, this.backdropCamera);
    r.render(this.scene, this.camera);
    if (this.pill) {
      this.pill.update(base, timeMs);
      r.clearDepth();
      r.render(this.pill.scene, this.pill.camera);
    }
  }

  dispose(): void {
    for (const d of this.disposables) d.dispose();
    this.pill?.dispose();
    this.renderer.dispose();
  }
}
