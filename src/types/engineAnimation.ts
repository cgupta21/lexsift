export type EngineStage = 'INPUT' | 'EXTRACTION' | 'TOKENIZATION' | 'INFERENCE';

export interface GearSpec {
  readonly x: number;
  readonly y: number;
  readonly r: number;
  readonly teeth: number;
  angle: number;
}

export interface CrankLinkage {
  readonly pinX: number;
  readonly pinY: number;
  readonly anchorX: number;
  readonly plateY: number;
}

export interface EngineState {
  driveAngle: number;
  speed: number;
  targetSpeed: number;
  cycle: number;
  readonly stages: readonly EngineStage[];
  readonly gears: [GearSpec, GearSpec, GearSpec];
}
