// Adapted from PEAR ikScene.ts (Apache-2.0). See harness/NOTICE.
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

import type {ArmView, IKFeedback, IKPlan, Side} from './protocol';

export const sides: Side[] = ['left', 'right'];

const matrix = (pose: number[][]) => new T.Matrix4().fromArray(pose.flat()).transpose();

export function errors(current: number[][], target: number[][]) {
  const a = matrix(current),
    b = matrix(target);
  const mm = new T.Vector3().setFromMatrixPosition(a).distanceTo(new T.Vector3().setFromMatrixPosition(b)) * 1000;
  const angle = new T.Quaternion().setFromRotationMatrix(a).angleTo(new T.Quaternion().setFromRotationMatrix(b));
  return `${mm.toFixed(1)} mm · ${T.MathUtils.radToDeg(angle).toFixed(1)}°`;
}

// The source URDF is compiled once with the vendor's visual meshes. All four instances share buffers.
let model: Promise<T.Group> | undefined;
export function loadModel() {
  return (model ??= readModel().catch((error) => {
    model = undefined;
    throw error;
  }));
}

async function readModel() {
  const parts = await Promise.all(
    [0, 1, 2, 3].map(async (i) => {
      const response = await fetch('/model/piper.0' + i);
      if (!response.ok) throw Error('无法加载 piper 模型');
      return response.arrayBuffer();
    }),
  );
  const data = new Blob(parts).stream().pipeThrough(new DecompressionStream('gzip'));
  const gltf = await new GLTFLoader().parseAsync(await new Response(data).arrayBuffer(), '');
  return gltf.scene;
}

function arm(scene: T.Scene, template: T.Group, ghost: boolean) {
  const group = template.clone();
  const material = new T.MeshStandardMaterial({
    color: ghost ? 0x00bd75 : 0xffffff,
    vertexColors: !ghost,
    roughness: 0.48,
    transparent: ghost,
    opacity: ghost ? 0.48 : 1,
    // Keep coplanar housings from flickering where the two poses overlap.
    polygonOffset: ghost,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 2,
  });
  group.traverse((obj) => {
    if (obj instanceof T.Mesh) obj.material = material;
  });
  const joints = Array.from({length: 6}, (_, i) => group.getObjectByName(`link${i + 1}`)!);
  const flange = group.getObjectByName('flange_link')!;
  const fingers = ['gripper_link1', 'gripper_link2'].map((name) => group.getObjectByName(name)!);
  const tool = new T.AxesHelper(0.065);
  tool.matrixAutoUpdate = false;
  scene.add(group, tool);
  return (data?: ArmView) => {
    group.visible = tool.visible = !!data?.joints_rad;
    if (!data?.joints_rad) return;
    group.position.fromArray(data.points[0]);
    joints.forEach((link, i) => (link.rotation.z = data.joints_rad[i]));
    flange.rotation.z = data.mount_rad;
    // The mirrored URDF finger frames both translate along their local +Z.
    for (const finger of fingers) finger.position.z = data.opening_m / 2;
    tool.matrix.copy(matrix(data.tcp));
    tool.matrixWorldNeedsUpdate = true;
  };
}

function marker(scene: T.Scene) {
  const group = new T.Group();
  group.matrixAutoUpdate = false;
  const material = new T.MeshBasicMaterial({depthTest: false, transparent: true});
  for (let i = 0; i < 3; i++) {
    const bar = new T.Mesh(new T.BoxGeometry(0.006, 0.006, 0.006), material);
    bar.scale.setComponent(i, 11);
    bar.renderOrder = 2;
    group.add(bar);
  }
  group.add(new T.AxesHelper(0.095));
  scene.add(group);
  return (target?: number[][], rejected?: boolean) => {
    group.visible = !!target;
    if (!target) return;
    material.color.setHex(rejected ? 0xe63745 : 0xf28a13);
    group.matrix.copy(matrix(target));
    group.matrixWorldNeedsUpdate = true;
  };
}

export function createScene(canvas: HTMLCanvasElement, template: T.Group) {
  const renderer = new T.WebGLRenderer({canvas, antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 50);
  camera.up.set(0, 0, 1);
  // OrbitControls cancels the browser's native wheel scroll. Only send it intentional zoom gestures.
  const routeWheel = (event: WheelEvent) => {
    if (!event.ctrlKey && !event.metaKey) event.stopImmediatePropagation();
  };
  canvas.addEventListener('wheel', routeWheel, {capture: true, passive: true});
  const controls = new OrbitControls(camera, canvas);
  const grid = new T.GridHelper(3, 30, 0xa5bcb7, 0xd5dfdb);
  grid.rotation.x = Math.PI / 2;
  const light = new T.DirectionalLight(0xffffff, 2.2);
  light.position.set(2, -2, 5);
  const fill = new T.DirectionalLight(0xe5efff, 1.9);
  fill.position.set(-3, -4, 2);
  scene.add(grid, new T.AxesHelper(0.13), light, fill, new T.HemisphereLight(0xffffff, 0xc7e2fe, 2.1));
  function line(color: number) {
    const line = new T.Line(
      new T.BufferGeometry(),
      new T.LineBasicMaterial({color, depthTest: false, transparent: true}),
    );
    line.renderOrder = 1;
    scene.add(line);
    return (path: number[][]) => {
      line.geometry.dispose();
      line.geometry = new T.BufferGeometry().setFromPoints(path.map((p) => new T.Vector3().fromArray(p)));
      line.visible = path.length > 1;
    };
  }
  const arms = sides.map((side) => ({
    side,
    planned: line(0xe19523),
    measured: line(0x0379ee),
    trail: [] as number[][],
    live: arm(scene, template, false),
    ghost: arm(scene, template, true),
    target: marker(scene),
    label: canvas.parentElement!.querySelector<HTMLElement>(`[data-side="${side}"]`)!,
  }));
  let feedback: IKFeedback, plan: IKPlan | undefined;
  const draw = () => {
    if (!feedback) return;
    renderer.render(scene, camera);
    for (const {side, label} of arms) {
      const p = new T.Vector3().fromArray(feedback.arms[side].points[0]).project(camera);
      label.style.left = (1 + p.x) * 50 + '%';
      label.style.top = (1 - p.y) * 50 + '%';
    }
  };
  const positions = () => {
    const points: T.Vector3[] = [];
    for (const side of sides) {
      const request = plan?.arms[side];
      for (const data of [feedback.arms[side], request?.solution]) {
        if (!data) continue;
        for (const p of data.points) points.push(new T.Vector3().fromArray(p));
        points.push(new T.Vector3().setFromMatrixPosition(matrix(data.tcp)));
      }
      if (request) points.push(new T.Vector3().setFromMatrixPosition(matrix(request.target)));
    }
    return points;
  };
  // Fit the projected joints, including a rejected target outside the normal workspace.
  const fit = () => {
    const points = positions();
    camera.updateMatrixWorld();
    const bounds = new T.Box3().setFromPoints(points.map((p) => p.applyMatrix4(camera.matrixWorldInverse)));
    const size = bounds.getSize(new T.Vector3());
    const center = bounds.getCenter(new T.Vector3()).applyMatrix4(camera.matrixWorld);
    const offset = camera.position.clone().sub(controls.target).normalize();
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(offset, 5 + size.z);
    camera.far = 10 + size.z * 2;
    camera.zoom = Math.min((2 * camera.right) / (size.x + 0.28), (2 * camera.top) / (size.y + 0.26));
    camera.updateProjectionMatrix();
    controls.update();
    draw();
  };
  const view = (mode: 'Top' | 'Front' | 'Reset') => {
    if (!feedback) return;
    const direction = mode === 'Top' ? [-0.001, 0, 1] : mode === 'Front' ? [1, 0, 0] : [-1, -0.82, 0.62];
    camera.position.fromArray(direction).normalize().multiplyScalar(5).add(controls.target);
    controls.update();
    fit();
  };
  const resize = () => {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.right = Math.max(1, w / h) * 0.5;
    camera.top = Math.max(1, h / w) * 0.5;
    camera.left = -camera.right;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    if (feedback) fit();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  controls.addEventListener('change', draw);
  resize();
  return {
    view,
    clear() {
      for (const arm of arms) {
        arm.trail = [];
        arm.measured([]);
        arm.planned([]);
      }
      draw();
    },
    update(next: IKFeedback, request?: IKPlan) {
      const initial = !feedback;
      const changed = request?.id !== plan?.id;
      feedback = next;
      plan = request;
      grid.position.z = feedback.floor;
      for (const {side, live, ghost, target, planned, measured, trail} of arms) {
        if (changed) planned(plan?.paths[side] || []);
        const pos = feedback.arms[side].tcp.slice(0, 3).map((r) => r[3]);
        if (!trail.length || pos.some((x, i) => Math.abs(x - trail[trail.length - 1][i]) > 0.0005)) {
          trail.push(pos);
          if (trail.length > 1500) trail.shift();
          measured(trail);
        }
        const part = plan?.arms[side];
        live(feedback.arms[side]);
        ghost(part?.solution);
        target(part?.target, !!(part?.reason || plan?.collision));
      }
      if (initial) view('Reset');
      else draw();
    },
    dispose() {
      observer.disconnect();
      canvas.removeEventListener('wheel', routeWheel, true);
      controls.dispose();
      const resources = new Set<T.Material | T.BufferGeometry>();
      scene.traverse((obj) => {
        if (obj instanceof T.Mesh || obj instanceof T.Line) {
          resources.add(obj.geometry);
          for (const mat of [obj.material].flat()) resources.add(mat);
        }
      });
      resources.forEach((resource) => resource.dispose());
      renderer.dispose();
    },
  };
}
