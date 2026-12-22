/**
 * The avatar: animator (state, leases, motion) + renderer (three.js).
 *
 *   const avatar = createAvatar(canvas, { width: 640, height: 480 });
 *   avatar.setSnapshot(msg);         // from the core
 *   avatar.setPlaying(true);         // local playback truth
 *   avatar.setLevel(0.4);            // voice loudness
 *   avatar.frame(performance.now()); // every animation frame
 */
import type { AvatarMessage } from "@cumulus/protocol";
import { Animator, type AnimatorState } from "./animator";
import type { AvatarParams } from "./params";
import { AvatarRenderer, type RendererOptions } from "./renderer";

export { Animator, type AnimatorState } from "./animator";
export { DEFAULT_PALETTE, PALETTES, type Palette } from "./palettes";
export { type AvatarParams, NEUTRAL, PARAM_KEYS } from "./params";
export {
  EMOTIONS as EMOTION_PRESETS,
  STATES as STATE_PRESETS,
  TRICKS as TRICK_CURVES,
} from "./presets";
export { AvatarRenderer } from "./renderer";

export interface Avatar {
  setSnapshot(msg: AvatarMessage): void;
  setPlaying(playing: boolean): void;
  setLevel(level: number): void;
  /** Switch the color scheme (palettes.ts); returns false for an unknown name. */
  setPalette(name: string): boolean;
  /** Advance and draw. Returns what was drawn, for stats and the studio. */
  frame(
    nowMs: number,
    override?: (p: AvatarParams) => AvatarParams,
  ): { state: AnimatorState; params: AvatarParams };
  dispose(): void;
}

export function createAvatar(
  canvas: HTMLCanvasElement | OffscreenCanvas,
  opts: RendererOptions & { seed?: number; clock?: () => number },
): Avatar {
  const clock = opts.clock ?? (() => performance.now());
  const animator = new Animator(opts.seed);
  const renderer = new AvatarRenderer(canvas, opts);
  return {
    setSnapshot: (msg) => animator.setSnapshot(msg, clock()),
    setPlaying: (playing) => animator.setPlaying(playing, clock()),
    setLevel: (level) => animator.setLevel(level),
    setPalette: (name) => renderer.setPalette(name),
    frame(nowMs, override) {
      let params = animator.step(nowMs);
      if (override) params = override(params);
      const state = animator.state(nowMs);
      renderer.render(params, state.base, nowMs);
      return { state, params };
    },
    dispose: () => renderer.dispose(),
  };
}
