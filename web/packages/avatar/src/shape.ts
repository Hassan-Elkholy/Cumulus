/**
 * The cloud's body: a smooth union of spheres, turned into a mesh once at start-up.
 *
 * The shape is star-shaped around its center, so each vertex of a sphere
 * mesh is pushed out along its direction to the first point where the signed
 * distance field turns positive. Normals come from the SDF gradient, which is
 * smoother than mesh-derived normals.
 */
import * as THREE from "three";

interface Blob {
  c: [number, number, number];
  r: number;
}

// Proportions follow the mascot icon: a big center crown, smaller lobes left and
// right, round puffs all the way around the bottom, and a soft dome in front
// where the face sits. About 1.55 : 1 wide to tall.
const BLOBS: Blob[] = [
  { c: [0.06, 0.56, -0.08], r: 0.5 }, // crown
  { c: [-0.6, 0.4, -0.06], r: 0.41 },
  { c: [0.68, 0.37, -0.06], r: 0.38 },
  { c: [0, 0.08, 0.02], r: 0.66 }, // face dome
  { c: [-0.96, -0.06, -0.06], r: 0.38 }, // side puffs
  { c: [0.98, -0.08, -0.06], r: 0.36 },
  { c: [-0.5, -0.2, 0], r: 0.44 }, // bottom puffs
  { c: [0.52, -0.21, 0], r: 0.43 },
];
const SMOOTH_K = 0.16;
const FLOOR_Y = -0.56; // only a gently flattened bottom

function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}

export function cloudSdf(x: number, y: number, z: number): number {
  let d = Number.POSITIVE_INFINITY;
  for (const b of BLOBS) {
    const dx = x - b.c[0];
    const dy = y - b.c[1];
    const dz = (z - b.c[2]) * 1.08; // a touch flatter front-to-back
    d = smin(d, Math.hypot(dx, dy, dz) - b.r, SMOOTH_K);
  }
  return smax(d, FLOOR_Y - y, 0.3);
}

function surfacePoint(dir: THREE.Vector3, center: THREE.Vector3): number {
  // March outward from the center to the first exit, then bisect for precision.
  const step = 0.01;
  let t = 0;
  while (t < 3) {
    const p = center.clone().addScaledVector(dir, t);
    if (cloudSdf(p.x, p.y, p.z) > 0) break;
    t += step;
  }
  let lo = Math.max(0, t - step);
  let hi = t;
  for (let i = 0; i < 18; i++) {
    const mid = (lo + hi) / 2;
    const p = center.clone().addScaledVector(dir, mid);
    if (cloudSdf(p.x, p.y, p.z) > 0) hi = mid;
    else lo = mid;
  }
  return (lo + hi) / 2;
}

function sdfNormal(p: THREE.Vector3): THREE.Vector3 {
  const e = 0.002;
  return new THREE.Vector3(
    cloudSdf(p.x + e, p.y, p.z) - cloudSdf(p.x - e, p.y, p.z),
    cloudSdf(p.x, p.y + e, p.z) - cloudSdf(p.x, p.y - e, p.z),
    cloudSdf(p.x, p.y, p.z + e) - cloudSdf(p.x, p.y, p.z - e),
  ).normalize();
}

/** Build the body mesh. `detail` controls the sphere tessellation (CPU render budget). */
export function buildCloudGeometry(widthSegments = 96, heightSegments = 64): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(1, widthSegments, heightSegments);
  const pos = geo.getAttribute("position");
  const normals = new Float32Array(pos.count * 3);
  const center = new THREE.Vector3(0, 0.08, 0);
  const dir = new THREE.Vector3();
  const p = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    dir.set(pos.getX(i), pos.getY(i), pos.getZ(i)).normalize();
    const t = surfacePoint(dir, center);
    p.copy(center).addScaledVector(dir, t);
    pos.setXYZ(i, p.x, p.y, p.z);
    const n = sdfNormal(p);
    normals.set([n.x, n.y, n.z], i * 3);
  }
  geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  geo.computeBoundingSphere();
  return geo;
}

/** Where facial features sit, in body object space (front surface, z+). */
export const FACE = {
  eyeY: 0.27,
  eyeSpacing: 0.3,
  mouthY: 0.03,
} as const;
