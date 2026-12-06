import { describe, expect, it } from 'vitest';
import {
  CONNECTING_ROD_LENGTH,
  computeCrankLinkage,
  createInitialEngineState,
  updateEngineState,
} from './lexicalEngine';

describe('lexicalEngine', () => {
  it('preserves exact gear rotation ratios when advancing state', () => {
    const engine = createInitialEngineState();
    updateEngineState(engine, 0.04);
    updateEngineState(engine, 0.04);

    const [leftGear, midGear, rightGear] = engine.gears;
    expect(leftGear.angle).toBeGreaterThan(0);
    expect(midGear.angle).toBeCloseTo(-(leftGear.angle * leftGear.r) / midGear.r, 10);
    expect(rightGear.angle).toBeCloseTo((leftGear.angle * leftGear.r) / rightGear.r, 10);
  });

  it('maintains fixed connecting rod length for both pistons across full rotation', () => {
    const engine = createInitialEngineState();
    const [leftGear, , rightGear] = engine.gears;

    for (let deg = 0; deg < 360; deg += 15) {
      const angle = (deg * Math.PI) / 180;
      const leftLink = computeCrankLinkage(angle, leftGear.x, leftGear.y, -94);
      const rightLink = computeCrankLinkage(angle, rightGear.x, rightGear.y, 94);

      const leftRodDist = Math.hypot(
        leftLink.anchorX - leftLink.pinX,
        leftLink.pinY - leftLink.plateY,
      );
      const rightRodDist = Math.hypot(
        rightLink.anchorX - rightLink.pinX,
        rightLink.pinY - rightLink.plateY,
      );

      expect(leftRodDist).toBeCloseTo(CONNECTING_ROD_LENGTH, 6);
      expect(rightRodDist).toBeCloseTo(CONNECTING_ROD_LENGTH, 6);
      expect(leftLink.plateY).toBeLessThan(leftLink.pinY);
      expect(rightLink.plateY).toBeLessThan(rightLink.pinY);
    }
  });
});
