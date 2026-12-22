/** The status pill: a small, always-readable listening / thinking / speaking indicator. */
import type { BaseState } from "@cumulus/protocol";
import * as THREE from "three";

const FADE_MS = 160;

const LABELS: Record<BaseState, { text: string; color: string; dot: string }> = {
  idle: { text: "idle", color: "rgba(30, 40, 80, 0.35)", dot: "#cfd8ff" },
  listening: { text: "listening", color: "rgba(20, 90, 150, 0.72)", dot: "#7fe3ff" },
  thinking: { text: "thinking", color: "rgba(95, 60, 170, 0.78)", dot: "#d6b8ff" },
  speaking: { text: "speaking", color: "rgba(200, 95, 60, 0.82)", dot: "#ffd27a" },
  raised: { text: "has something", color: "rgba(190, 140, 20, 0.85)", dot: "#fff1a8" },
};

export class StatusPill {
  readonly scene = new THREE.Scene();
  readonly camera: THREE.OrthographicCamera;
  private readonly canvas = document.createElement("canvas");
  private readonly texture: THREE.CanvasTexture;
  private readonly sprite: THREE.Mesh;
  private shown: BaseState | null = null;
  private fadeOutFrom: number | null = null;
  private fadeInFrom = Number.NEGATIVE_INFINITY;

  constructor(width: number, height: number) {
    this.camera = new THREE.OrthographicCamera(0, width, height, 0, -1, 1);
    this.canvas.width = 256;
    this.canvas.height = 64;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    const material = new THREE.MeshBasicMaterial({
      map: this.texture,
      transparent: true,
      depthTest: false,
    });
    this.sprite = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material);
    this.scene.add(this.sprite);
    this.layout(width, height);
  }

  layout(width: number, height: number): void {
    const w = Math.round(Math.min(width * 0.3, 190));
    const h = Math.round(w / 4);
    this.camera.right = width;
    this.camera.top = height;
    this.camera.updateProjectionMatrix();
    const margin = Math.round(height * 0.035);
    this.sprite.scale.set(w, h, 1);
    this.sprite.position.set(margin + w / 2, margin + h / 2, 0);
  }

  update(state: BaseState, timeMs: number): void {
    // Cross-fade on change: the old label fades out, then the new one fades in.
    if (state !== this.shown && this.fadeOutFrom === null) this.fadeOutFrom = timeMs;
    let fade = Math.min(1, (timeMs - this.fadeInFrom) / FADE_MS);
    if (this.fadeOutFrom !== null) {
      fade = Math.max(0, 1 - (timeMs - this.fadeOutFrom) / FADE_MS);
      if (fade === 0) {
        this.shown = state;
        this.draw(state);
        this.fadeOutFrom = null;
        this.fadeInFrom = timeMs;
      }
    }
    // Pulse the pill gently while active, so a frozen frame is noticeable.
    const mat = this.sprite.material as THREE.MeshBasicMaterial;
    const base = this.shown === "idle" ? 0.7 : 0.85 + 0.15 * Math.sin(timeMs / 260);
    mat.opacity = base * fade;
  }

  private draw(state: BaseState): void {
    const ctx = this.canvas.getContext("2d");
    if (!ctx) return;
    const { text, color, dot } = LABELS[state];
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(2, 2, W - 4, H - 4, (H - 4) / 2);
    ctx.fill();
    ctx.fillStyle = dot;
    ctx.beginPath();
    ctx.arc(H / 2 + 2, H / 2, H * 0.17, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgba(255,255,255,0.96)";
    ctx.font = `600 ${Math.round(H * 0.46)}px system-ui, sans-serif`;
    ctx.textBaseline = "middle";
    ctx.fillText(text, H * 0.95, H / 2 + 1);
    this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
    (this.sprite.material as THREE.Material).dispose();
    this.sprite.geometry.dispose();
  }
}
