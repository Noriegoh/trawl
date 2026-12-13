// Shared timeline for the trawl advert.
// Loaded by media/advert.html in the browser and by media/soundtrack.js in Node,
// so the animation and the soundtrack are driven by the same numbers.
(function (root, factory) {
  const T = factory();
  if (typeof module === 'object' && module.exports) module.exports = T;
  else root.TIMELINE = T;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  // Durations in seconds (full cut). Offsets are relative to each scene's start.
  const SCENES = [
    { id: 'intro', dur: 4.4 },
    {
      id: 'terminal', dur: 4.7,
      type: { start: 0.4, text: 'trawl research "rope scaling in long-context attention"', charMs: 32, spaceExtraMs: 40 },
      note: 2.6,
    },
    { id: 'pipeline', dur: 7.4, nodeStart: 0.38, nodeStep: 1.02 },
    { id: 'artifacts', dur: 3.6, fileStart: 0.26, fileStep: 0.3, gate: 1.94 },
    {
      id: 'setup', dur: 5.2, gif: false,
      type: { start: 0.4, text: 'trawl setup', charMs: 60, spaceExtraMs: 40 },
      checks: [1.6, 2.3, 3.0, 3.7],
    },
    { id: 'outro', dur: 3.2 },
  ];

  // The README GIF uses a faster cut; scenes marked gif:false are skipped there.
  const COMPACT = 0.55;

  function build(compact) {
    const scenes = [];
    let t = 0;
    for (const s of SCENES) {
      if (compact && s.gif === false) continue;
      const dur = compact ? s.dur * COMPACT : s.dur;
      scenes.push({ ...s, dur, start: t });
      t += dur;
    }
    const byId = Object.fromEntries(scenes.map(s => [s.id, s]));
    return { compact, duration: t, scenes, byId };
  }

  return { SCENES, COMPACT, build };
});
