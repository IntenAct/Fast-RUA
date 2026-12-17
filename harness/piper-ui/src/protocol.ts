export type Side = 'left' | 'right';
export type ArmView = {
  points: number[][];
  tcp: number[][];
  angles: number[];
  joints_rad: number[];
  opening_m: number;
  mount_rad: number;
  powered?: boolean;
  enabled?: boolean;
  channel?: string;
  can?: string;
};
export type IKFeedback = {floor: number; arms: Record<Side, ArmView>};
export type IKPlan = {
  id: string;
  duration: number;
  paths: Record<Side, number[][]>;
  arms: Record<Side, {solution: ArmView; target: number[][]; reason?: string}>;
  collision?: boolean;
};
export type Robot = {
  home_id?: string;
  mode?: string;
  pending: string;
  action?: string;
  fault?: string;
  camera_error?: string;
  error: string;
  enabled: boolean;
  connected: boolean;
  images: boolean;
  age: number;
  fps: number;
  view?: IKFeedback;
  plan?: IKPlan;
  report?: {confirmed: boolean; gripper: boolean};
  task: string;
  started: number;
  run: string;
  step: number;
  turn: number;
  blockers?: string[];
};
export const names = ['vllm', 'gateway', 'sam3'] as const;
export type Name = (typeof names)[number];
export const titles = {vllm: 'vLLM', gateway: 'Gateway', sam3: 'SAM3'};
export type Service = {
  owned: boolean;
  pid: number;
  ready: boolean;
  port: number;
  started: number;
  error: string;
  busy: string;
  pending: boolean;
  active: Record<string, string>;
};
export type State = {
  robot: Robot;
  services: Record<Name, Service>;
  gpu: string[][];
  remote: {model?: boolean; sam3?: boolean};
  web_port: number;
  working: boolean;
};
export type Config = Record<string, string | number | boolean> & {
  mode: string;
  model: string;
  remote_model: string;
  remote: string;
  sam3: boolean;
  steps: number;
  remote_sam3: string;
  gpus: string;
  gateway_port: number;
  web_port: number;
};
export type Settings = {config: Config; defaults: Config; hasKey: boolean; models: string[]};
export type Run = {
  id: string;
  instruction?: string;
  model?: string;
  step: number;
  turns: number;
  seconds: number;
  end?: string;
  finish?: {status: string; summary: string};
  tokens?: {prompt: number; completion: number};
  errors?: string[];
  operator_stop?: unknown;
  replies?: {turn: number; text: string; seconds: number; usage: Record<string, number>}[];
  cells?: {cell: number; turn: number; code: string; output: string; error?: string}[];
  images?: string[];
  trajectory?: {t: number; view: IKFeedback; plan?: IKPlan}[];
  states?: unknown[];
};
export let token = '';
export function authorize(value: string) {
  token = value;
}
export async function api<T = unknown>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    '/api/' + path,
    body === undefined
      ? {}
      : {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Station': token}, body: JSON.stringify(body)},
  );
  if (!response.ok) {
    if (response.status === 401 && path !== 'login') window.dispatchEvent(new Event('unauthorized'));
    throw Error(await response.text());
  }
  return response.json();
}
export function duration(n: number) {
  return Math.floor(n / 60) + ' 分 ' + Math.floor(n % 60) + ' 秒';
}
