import type { CrankLinkage, EngineState } from '../types/engineAnimation';

export const ENGINE_COLORS = {
  gold: '#C9A85C',
  goldMuted: '#c9a85c66',
  goldConveyor: '#c9a85c70',
  goldGuide: '#c9a85c18',
  pink: '#FF2E7E',
  bg: '#17171A',
  ink: '#F5F5F5',
  tokenHighlight: '#ffffff12',
} as const;

export const CRANK_RADIUS = 12;
export const CONNECTING_ROD_LENGTH = 51;

export function createInitialEngineState(): EngineState {
  return {
    driveAngle: 0,
    speed: 0.72,
    targetSpeed: 0.72,
    cycle: 0,
    stages: ['INPUT', 'EXTRACTION', 'TOKENIZATION', 'INFERENCE'],
    gears: [
      { x: -60, y: 2, r: 32, teeth: 16, angle: 0 },
      { x: 3, y: 1, r: 25, teeth: 13, angle: 0 },
      { x: 58, y: 5, r: 23, teeth: 12, angle: 0 },
    ],
  };
}

export function computeCrankLinkage(
  angle: number,
  gx: number,
  gy: number,
  anchorX: number,
): CrankLinkage {
  const pinX = gx + CRANK_RADIUS * Math.cos(angle);
  const pinY = gy + CRANK_RADIUS * Math.sin(angle);
  const dx = anchorX - pinX;
  const plateY = pinY - Math.sqrt(Math.max(1, CONNECTING_ROD_LENGTH * CONNECTING_ROD_LENGTH - dx * dx));

  return { pinX, pinY, anchorX, plateY };
}

export function updateEngineState(engine: EngineState, dt: number): void {
  engine.cycle = (engine.cycle + dt / 11) % 1;
  const stage = Math.floor(engine.cycle * 4);
  const stagePulse = Math.sin(engine.cycle * Math.PI * 8) * 0.04;

  engine.targetSpeed = stage === 0 ? 0.55 : stage === 1 ? 0.7 : stage === 2 ? 0.95 : 0.82;
  engine.targetSpeed += stagePulse;
  engine.speed += (engine.targetSpeed - engine.speed) * Math.min(1, dt * 3.2);
  engine.driveAngle += dt * engine.speed;

  const [leftGear, midGear, rightGear] = engine.gears;
  leftGear.angle = engine.driveAngle;
  midGear.angle = -(leftGear.angle * leftGear.r) / midGear.r;
  rightGear.angle = (leftGear.angle * leftGear.r) / rightGear.r;
}

function drawGear(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  angle: number,
  teeth: number,
  active: boolean,
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.beginPath();

  const totalSteps = teeth * 4;
  for (let i = 0; i < totalSteps; i++) {
    const q = (i * Math.PI * 2) / totalSteps;
    const rr = r + (i % 4 === 1 || i % 4 === 2 ? 4 : 0);
    if (i === 0) {
      ctx.moveTo(Math.cos(q) * rr, Math.sin(q) * rr);
    } else {
      ctx.lineTo(Math.cos(q) * rr, Math.sin(q) * rr);
    }
  }

  ctx.closePath();
  ctx.fillStyle = ENGINE_COLORS.bg;
  ctx.fill();
  ctx.strokeStyle = ENGINE_COLORS.gold;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(0, 0, r * 0.76, 0, Math.PI * 2);
  ctx.arc(0, 0, r * 0.18, 0, Math.PI * 2);
  ctx.stroke();

  for (let k = 0; k < 5; k++) {
    ctx.rotate((Math.PI * 2) / 5);
    ctx.strokeRect(r * 0.27, -2, r * 0.35, 4);
  }

  if (active) {
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.42, 0, Math.PI * 2);
    ctx.strokeStyle = ENGINE_COLORS.pink;
    ctx.stroke();
  }

  ctx.restore();
}

function drawPiston(
  ctx: CanvasRenderingContext2D,
  link: CrankLinkage,
  side: -1 | 1,
  active: boolean,
): void {
  const { pinX, pinY, anchorX, plateY } = link;
  const centerX = anchorX + side * 19;

  ctx.strokeStyle = active ? ENGINE_COLORS.pink : ENGINE_COLORS.goldMuted;
  ctx.strokeRect(centerX - 14, -82, 28, 25);

  ctx.fillStyle = ENGINE_COLORS.gold;
  ctx.fillRect(centerX - 2, -70, 4, plateY + 70);
  ctx.fillRect(side < 0 ? anchorX - 38 : anchorX, plateY - 2, 38, 4);

  ctx.beginPath();
  ctx.moveTo(anchorX, plateY);
  ctx.lineTo(pinX, pinY);
  ctx.strokeStyle = ENGINE_COLORS.bg;
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = ENGINE_COLORS.gold;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.lineWidth = 1;

  const joints: readonly [number, number][] = [
    [anchorX, plateY],
    [pinX, pinY],
  ];
  for (const [px, py] of joints) {
    ctx.beginPath();
    ctx.arc(px, py, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = ENGINE_COLORS.bg;
    ctx.fill();
    ctx.strokeStyle = ENGINE_COLORS.gold;
    ctx.stroke();
  }
}

function drawConveyor(
  ctx: CanvasRenderingContext2D,
  engine: EngineState,
  w: number,
  h: number,
  t: number,
): void {
  const by = h - 24;
  ctx.strokeStyle = ENGINE_COLORS.goldConveyor;
  ctx.strokeRect(8, by, w - 16, 13);
  const stage = Math.floor(engine.cycle * 4);
  const rollerCount = Math.ceil(w / 22) + 2;
  const tokens = ['Aa', '01', 'Tx', '[]'] as const;

  for (let i = 0; i < rollerCount; i++) {
    const q = 8 + ((i * 22 + t * 26 * engine.speed) % (w - 16));
    ctx.beginPath();
    ctx.arc(q, by + 6.5, 4, 0, Math.PI * 2);
    ctx.stroke();

    const underGears = q > w * 0.42 && q < w * 0.59;
    const nearInference = q > w * 0.61;
    ctx.fillStyle = nearInference
      ? i % 3 === 0
        ? ENGINE_COLORS.pink
        : ENGINE_COLORS.gold
      : underGears
        ? ENGINE_COLORS.ink
        : ENGINE_COLORS.gold;
    ctx.fillRect(q, by - 7, 9, 2);

    if (i % 5 === 0) {
      ctx.font = '8px monospace';
      const token = tokens[i % 4] ?? 'Aa';
      ctx.fillText(token, q, by - 11);
      if (stage >= 2 && underGears) {
        ctx.fillStyle = ENGINE_COLORS.tokenHighlight;
        ctx.fillRect(q - 6, by - 17, 12, 12);
      }
    }
  }
}

export function drawLexicalEngine(
  ctx: CanvasRenderingContext2D,
  engine: EngineState,
  w: number,
  h: number,
  t: number,
): void {
  if (!w || !h) {
    return;
  }

  ctx.clearRect(0, 0, w, h);
  const x = w / 2;
  const y = h * 0.48;
  const scale = Math.min(1, w / 560, h / 172);
  const [leftGear, midGear, rightGear] = engine.gears;

  ctx.lineWidth = 1;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(scale, scale);

  // Guide line showing shared shaft plane (no sinusoidal wave behind middle gear)
  ctx.strokeStyle = ENGINE_COLORS.goldGuide;
  ctx.beginPath();
  ctx.moveTo(-122, 2);
  ctx.lineTo(122, 2);
  ctx.stroke();

  const leftActive = engine.cycle >= 0.25 && engine.cycle < 0.5;
  const midActive = engine.cycle >= 0.5 && engine.cycle < 0.75;
  const rightActive = engine.cycle >= 0.75;

  drawGear(ctx, leftGear.x, leftGear.y, leftGear.r, leftGear.angle, leftGear.teeth, leftActive);
  drawGear(ctx, midGear.x, midGear.y, midGear.r, midGear.angle, midGear.teeth, midActive);
  drawGear(ctx, rightGear.x, rightGear.y, rightGear.r, rightGear.angle, rightGear.teeth, rightActive);

  drawPiston(ctx, computeCrankLinkage(leftGear.angle, leftGear.x, leftGear.y, -94), -1, leftActive);
  drawPiston(ctx, computeCrankLinkage(rightGear.angle, rightGear.x, rightGear.y, 94), 1, rightActive);

  ctx.restore();
  drawConveyor(ctx, engine, w, h, t);
}
