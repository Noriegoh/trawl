# Media

Promo assets for trawl.

| File | What it is |
| --- | --- |
| `advert.html` | Self-contained motion piece (intro → terminal → pipeline → artifacts → outro). A `?gif=1` query plays a compressed timeline for the README loop. |
| `trawl-advert.mp4` | 25 s, 1280×720, H.264, full advert. |
| `trawl-demo.gif` | 15 s, 760×428, 10 fps, compact loop used in the README. |

## Regenerating

The animation is plain HTML/CSS/JS with no dependencies, so it plays in any
browser. Record it with Playwright's screencast:

```js
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
await page.goto('file:///path/to/media/advert.html');          // add ?gif=1 for the loop
await page.waitForFunction(() => window.__advertReady === true);
await page.screencast.start({ path: 'advert.webm', size: { width: 1280, height: 720 } });
try {
  await page.evaluate(() => window.startAdvert());
  await page.waitForFunction(() => window.__advertDone === true);
} finally {
  await page.screencast.stop();
}
```

Then encode (any ffmpeg with libx264):

```powershell
# 16:9 MP4
ffmpeg -y -i advert.webm -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart trawl-advert.mp4

# README GIF (record the ?gif=1 timeline at 960×540 first)
ffmpeg -y -i advert-gif.webm -vf "fps=10,scale=760:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 trawl-demo.gif
```

The terminal and pipeline text mirrors real trawl output
(`trawl --version`, `trawl doctor`, the pipeline stages, and the artifact names).
Update `advert.html` when the CLI output changes.
