// Mass-conservation and CFL diagnostics for the running simulation.
//
// Water balance over the run so far:
//   stored water = rain input - evaporation - infiltration - numerical loss
// The virtual-pipe flux is pairwise conservative by construction: every face
// moves the same amount out of one cell and into another. Non-conservation can
// therefore come only from the source/sink terms and from the clamps
// (d >= 0 after evaporation, donor clamps in advection, the outflow cap).
//
// Rain is accumulated exactly. Evaporation and infiltration are applied per wet
// cell, so they are estimated from the wet fraction of the last snapshot; the
// residual reported here is therefore approximate and also absorbs that
// approximation. validate/validate.mjs does the exact balance with the sink
// terms switched off.

import { courantNumber } from './config.js';

export class Diagnostics {
  constructor() {
    this.reset();
  }

  reset() {
    this.frames = 0;
    this.cells = 0;
    this.rainIn = 0; // metres of water added per unit area, cumulative
    this.evapOut = 0; // metres removed per unit area, cumulative
    this.infOut = 0;
    this.lastWater = 0;
    this.cfl = 0;
    this.maxDepth = 0;
  }

  // Called once per readback with post-step aggregates and the number of steps
  // since the previous readback.
  update(agg, params, dt) {
    this.frames += 1;
    this.cells = agg.cells;
    this.rainIn += params.rainRate * dt;
    this.evapOut += params.evaporation * dt * agg.wetFraction;
    this.infOut += params.infiltration * dt * agg.wetFraction;
    this.lastWater = agg.water;
    this.maxDepth = agg.maxDepth;
    this.cfl = courantNumber(agg.maxDepth, { dt });
  }

  // Net water expected from the source and sink terms, in volume units.
  sourceBudget() {
    return (this.rainIn - this.evapOut - this.infOut) * this.cells;
  }

  // Stored water minus the accounted-for budget: the numerical loss.
  residual() {
    return this.lastWater - this.sourceBudget();
  }

  // Residual as a fraction of the accumulated input (0 when nothing has rained).
  relativeDrift() {
    const budget = Math.abs(this.sourceBudget());
    if (budget < 1e-9) return 0;
    return Math.abs(this.residual()) / budget;
  }
}
