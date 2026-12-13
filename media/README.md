# Media

Promo assets for trawl.

| File | What it is |
| --- | --- |
| `advert.html` | Self-contained motion piece: intro → terminal → pipeline → artifacts → setup → outro. Add `?gif=1` for the compressed cut used in the README. |
| `timeline.js` | Chapter durations and event offsets. Shared by the animation, the recorder and the soundtrack, so picture and sound stay in sync. |
| `record.js` | Records `advert.html` with headless Edge via Playwright at an exact viewport, capturing timestamped frames (CDP screencast) and writing a frame manifest for ffmpeg. |
| `soundtrack.js` | Synthesizes the soundtrack (pads, typing clicks, pipeline pings, chimes) from the same timeline into a 16-bit stereo WAV. |
| `trawl-advert.mp4` | 29 s, 1280×720, 30 fps, H.264 + AAC stereo. The full advert. |
| `trawl-demo.gif` | 13 s, 540×304, 7 fps, silent. The compact loop used in the README. |

## Timeline

| Chapter | Full | GIF |
| --- | --- | --- |
| intro | 4.4 s | 2.4 s |
| terminal | 4.7 s | 2.6 s |
| pipeline | 7.4 s | 4.1 s |
| artifacts | 3.6 s | 2.0 s |
| setup | 5.2 s | skipped |
| outro | 3.2 s | 1.8 s |

## Regenerating

Prerequisites: Node, Playwright (installed wherever `NODE_PATH` points),
ffmpeg with libx264, and Microsoft Edge (the recorder uses the `msedge`
channel; swap it for a downloaded Chromium if you prefer).

```powershell
$env:NODE_PATH = "<folder with node_modules containing playwright>"

# 1. Capture frames + manifest (exactly 1280x720, no padding)
node media/record.js --full --out capture/full
node media/record.js --gif  --out capture/gif

# 2. Synthesize the soundtrack
node media/soundtrack.js capture/soundtrack.wav

# 3. Encode the MP4 (video + audio)
ffmpeg -y -f concat -safe 0 -i capture/full/manifest.txt -i capture/soundtrack.wav `
  -vf "fps=30,format=yuv420p" -c:v libx264 -preset slow -crf 18 `
  -c:a aac -b:a 192k -shortest -movflags +faststart media/trawl-advert.mp4

# 4. Encode the GIF (silent)
ffmpeg -y -f concat -safe 0 -i capture/gif/manifest.txt `
  -vf "fps=7,scale=540:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" `
  -loop 0 media/trawl-demo.gif
```

The terminal and pipeline copy mirrors real trawl output (`trawl --version`,
`trawl doctor`, the pipeline stages, and the artifact names). Update
`advert.html` and `timeline.js` together when the CLI output or pacing changes.
The soundtrack is synthesized, so there are no licensed audio assets; replace
it with your own track if you want a different mood.
