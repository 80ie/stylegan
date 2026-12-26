#!/home/deer/projects/stylegan/.venv/bin/python
"""Builds a single self-contained offline HTML/WebGL2 Weights Lab for any StyleGAN2/3 Folium export.

Open the generated *.html file directly on any laptop (file:// — zero server, zero Python, zero uploads):
  - Drag & drop edited weights (.png/.jpg/.webp/.bmp/.gif OR Audacity .wav/.raw)
  - Live float24 header protection, Blend %, Layer Band selector, Recenter, and GPU-JPEG Q slider (50..100)
  - 1-click export of clean .png, Audacity .wav / .raw, or repacked minimal 24-bit RGB .png
  - Generate X images (live gallery + 1-click ZIP of PNGs + Contact Sheet) in < 1s on laptop GPU
  - Generate a smooth looping Y-second latent lerp video (.mp4 / .webm) right in the browser

Example:
  ./scripts/build_weights_lab.py models/animefaces_glsl_final.zip \
    -o outputs/animefaces-512-bitrot/animefaces-512-weights-lab.html
"""
import argparse
import base64
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stylegan_folium as sf
import repack_weights as rw


def make_buffer_a_jpeg_glsl(wtex_h: int) -> str:
    """4-pass separable 8x8 GPU JPEG shader with uQuality (50..100) and uTexRev cache invalidation."""
    return f"""// Buffer A: Real-time 4-pass separable 8x8 JPEG (IJG 4:4:4, BT.601) on packed weights texture.
// Preserves the float24 header (y >= F24_Y0) and caches by (uQuality, uTexRev) in .a.
const int SRC_H = {wtex_h};

const int Q_LUMA[64] = int[](
  16, 11, 10, 16,  24,  40,  51,  61,
  12, 12, 14, 19,  26,  58,  60,  55,
  14, 13, 16, 24,  40,  57,  69,  56,
  14, 17, 22, 29,  51,  87,  80,  62,
  18, 22, 37, 56,  68, 109, 103,  77,
  24, 35, 55, 64,  81, 104, 113,  92,
  49, 64, 78, 87, 103, 121, 120, 101,
  72, 92, 95, 98, 112, 100, 103,  99
);

const int Q_CHROMA[64] = int[](
  17, 18, 24, 47, 99, 99, 99, 99,
  18, 21, 26, 66, 99, 99, 99, 99,
  24, 26, 56, 99, 99, 99, 99, 99,
  47, 66, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99
);

int bufToDiskY(int bufY) {{ return bufY < SRC_H ? (SRC_H - 1 - bufY) : bufY; }}
int diskToBufY(int diskY) {{ return diskY < SRC_H ? (SRC_H - 1 - diskY) : diskY; }}

float dctBasis(int u, int k) {{
  float a = (u == 0) ? 0.35355339 : 0.5;
  return a * cos(float((2 * k + 1) * u) * 0.19634954);
}}

void mainImage(out vec4 c, in vec2 f) {{
  if (iChannelResolution[1].x < 1.0) {{ c = vec4(0.0); return; }}
  ivec2 p = ivec2(f);
  float qInt = clamp(floor(uQuality + 0.5), 1.0, 100.0);
  float revSlot = mod(floor(uTexRev + 0.5), 15.0);
  float cacheKey = qInt + 1.0 + revSlot * 128.0;

  vec4 prev = texelFetch(iChannel0, p, 0);
  if (abs(prev.a - cacheKey) < 0.25) {{
    c = prev;
    return;
  }}
  if (qInt >= 99.5) {{
    vec3 clean = p.y < SRC_H ? texelFetch(iChannel1, p, 0).rgb : vec3(0.0);
    c = vec4(clean, cacheKey);
    return;
  }}

  int diskY = bufToDiskY(p.y);
  if (iPass == 0) {{
    int bx = (p.x / 8) * 8;
    int u = p.x - bx;
    int srcBufY = SRC_H - 1 - min(diskY, SRC_H - 1);
    vec3 acc = vec3(0.0);
    for (int k = 0; k < 8; k++) {{
      vec3 rgb = floor(texelFetch(iChannel1, ivec2(bx + k, srcBufY), 0).rgb * 255.0 + 0.5);
      float y  = clamp(floor( 0.299       * rgb.r + 0.587       * rgb.g + 0.114       * rgb.b +   0.5), 0.0, 255.0) - 128.0;
      float cb = clamp(floor(-0.168735892 * rgb.r - 0.331264108 * rgb.g + 0.5         * rgb.b + 128.5), 0.0, 255.0) - 128.0;
      float cr = clamp(floor( 0.5         * rgb.r - 0.418687589 * rgb.g - 0.081312411 * rgb.b + 128.5), 0.0, 255.0) - 128.0;
      acc += vec3(y, cb, cr) * dctBasis(u, k);
    }}
    c = vec4(acc, 0.0);
    return;
  }}
  if (iPass == 1) {{
    int by = (diskY / 8) * 8;
    int v = diskY - by;
    int u = p.x & 7;
    vec3 acc = vec3(0.0);
    for (int k = 0; k < 8; k++) {{
      acc += texelFetch(iChannel0, ivec2(p.x, diskToBufY(by + k)), 0).rgb * dctBasis(v, k);
    }}
    float scale = qInt < 50.0 ? floor(5000.0 / qInt) : (200.0 - 2.0 * qInt);
    float qy = clamp(floor((float(Q_LUMA[v * 8 + u]) * scale + 50.0) / 100.0), 1.0, 255.0);
    float qc = clamp(floor((float(Q_CHROMA[v * 8 + u]) * scale + 50.0) / 100.0), 1.0, 255.0);
    vec3 qv = vec3(qy, qc, qc);
    vec3 t = acc / qv;
    c = vec4(sign(t) * floor(abs(t) + 0.5) * qv, 0.0);
    return;
  }}
  if (iPass == 2) {{
    int bx = (p.x / 8) * 8;
    int lx = p.x - bx;
    vec3 acc = vec3(0.0);
    for (int u = 0; u < 8; u++) {{
      acc += texelFetch(iChannel0, ivec2(bx + u, p.y), 0).rgb * dctBasis(u, lx);
    }}
    c = vec4(acc, 0.0);
    return;
  }}
  if (p.y >= F24_Y0) {{
    vec3 clean = p.y < SRC_H ? texelFetch(iChannel1, p, 0).rgb : vec3(0.0);
    c = vec4(clean, cacheKey);
    return;
  }}
  int by = (diskY / 8) * 8;
  int ly = diskY - by;
  vec3 acc = vec3(0.0);
  for (int v = 0; v < 8; v++) {{
    acc += texelFetch(iChannel0, ivec2(p.x, diskToBufY(by + v)), 0).rgb * dctBasis(v, ly);
  }}
  float yr  = clamp(floor(acc.x + 128.5), 0.0, 255.0);
  float cbr = clamp(floor(acc.y + 128.5), 0.0, 255.0) - 128.0;
  float crr = clamp(floor(acc.z + 128.5), 0.0, 255.0) - 128.0;
  vec3 rgb = vec3(
    yr + 1.402 * crr,
    yr - 0.344136286 * cbr - 0.714136286 * crr,
    yr + 1.772 * cbr
  );
  c = vec4(clamp(floor(rgb + 0.5), 0.0, 255.0) / 255.0, cacheKey);
}}"""


def make_buffer_b_latent_glsl(orig_buf_a: str) -> str:
    """Wraps StyleGAN Buffer A (latent walk) so uExtMode >= 0.5 reads exact external latent from iChannel2."""
    needle = "  if (p.x >= K_GROUPS || p.y > 2) { c = vec4(0.0); return; }"
    inject = """  if (p.x >= K_GROUPS || p.y > 2) { c = vec4(0.0); return; }
  if (uExtMode >= 0.5) {
    c = texelFetch(iChannel2, ivec2(p.x, 0), 0);
    return;
  }"""
    assert needle in orig_buf_a, "Unexpected Buffer A shader structure"
    return orig_buf_a.replace(needle, inject, 1)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__ — Offline Weights Lab</title>
<style>
:root {
  --bg: #0f1014;
  --panel: #171921;
  --panel2: #1f222d;
  --border: #2c3040;
  --text: #e6e8ef;
  --muted: #9399ad;
  --accent: #7c9cff;
  --accent2: #d87cff;
  --ok: #5dd39e;
  --warn: #ffbe55;
  --danger: #ff6b7d;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  min-height: 100vh;
}
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 16px;
  padding: 10px 16px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
header h1 {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  letter-spacing: 0.2px;
}
header .meta {
  font-size: 12px;
  color: var(--muted);
  display: flex;
  gap: 12px;
  align-items: center;
}
.badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  background: var(--panel2);
  border: 1px solid var(--border);
  font-size: 11px;
  color: var(--text);
}
.badge.ok { border-color: var(--ok); color: var(--ok); }
.badge.warn { border-color: var(--warn); color: var(--warn); }
main {
  display: grid;
  grid-template-columns: minmax(320px, 540px) minmax(340px, 1fr);
  gap: 16px;
  padding: 16px;
  max-width: 1440px;
  margin: 0 auto;
}
main.webgl-off {
  grid-template-columns: 1fr;
  max-width: 960px;
}
main.webgl-off #livePreviewCol {
  display: none;
}
.video-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 10px;
  margin-top: 10px;
}
.video-item {
  background: #12141a;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}
.video-item video {
  display: block;
  width: 100%;
  aspect-ratio: 1;
  background: #000;
}
.video-item .vmeta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 8px;
  font-size: 11.5px;
  color: var(--muted);
}
.video-item .vmeta a {
  color: var(--accent);
  text-decoration: none;
  font-weight: 600;
}
.video-item .vmeta a:hover { text-decoration: underline; }
.header-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--panel2);
  border: 1px solid var(--border);
  font-size: 11.5px;
  color: var(--text);
  cursor: pointer;
  user-select: none;
}
.header-toggle:hover { border-color: var(--accent); }
@media (max-width: 920px) {
  main { grid-template-columns: 1fr; }
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
  margin-bottom: 12px;
}
.card h2 {
  margin: 0 0 10px;
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.7px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.canvas-wrap {
  position: relative;
  width: 100%;
  max-width: 512px;
  aspect-ratio: 1;
  background: #000;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
  margin: 0 auto 10px;
}
canvas#glCanvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: grab;
  touch-action: none;
}
canvas#glCanvas:active { cursor: grabbing; }
.dropzone {
  border: 1.5px dashed var(--border);
  border-radius: 6px;
  padding: 12px;
  text-align: center;
  background: var(--panel2);
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
  margin-bottom: 10px;
}
.dropzone:hover, .dropzone.dragover {
  border-color: var(--accent);
  background: #23283a;
}
.dropzone .big { font-weight: 600; color: var(--text); }
.dropzone .sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
body.dragging::after {
  content: "Drop PNG / JPG / WebP / BMP / WAV / RAW weights anywhere";
  position: fixed;
  inset: 12px;
  display: grid;
  place-items: center;
  background: rgba(15, 16, 20, 0.86);
  border: 2px dashed var(--accent);
  border-radius: 12px;
  font-size: 18px;
  font-weight: 600;
  color: var(--accent);
  pointer-events: none;
  z-index: 999;
}
.row {
  display: grid;
  grid-template-columns: 112px 1fr 48px;
  align-items: center;
  gap: 8px;
  margin: 6px 0;
}
.row.inline {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.row label { color: var(--muted); font-size: 12px; }
.row .val {
  text-align: right;
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  color: var(--text);
}
input[type="range"] { width: 100%; accent-color: var(--accent); margin: 0; }
input[type="number"], select {
  background: var(--panel2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 4px 6px;
  font-size: 12px;
}
input[type="number"] { width: 68px; }
select { max-width: 100%; }
button {
  background: var(--panel2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.12s, background 0.12s;
}
button:hover:not(:disabled) { border-color: var(--accent); background: #262b3d; }
button.primary {
  background: #2b3a67;
  border-color: var(--accent);
  color: #fff;
}
button.primary:hover:not(:disabled) { background: #364980; }
button.danger { border-color: var(--danger); color: var(--danger); }
button:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-group { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.stats {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  color: var(--muted);
  background: #12141a;
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 7px 9px;
  margin-top: 8px;
  white-space: pre-wrap;
}
.field-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(118px, 1fr));
  gap: 8px;
  margin-bottom: 8px;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.field span { font-size: 11px; color: var(--muted); }
.field input[type="number"], .field select { width: 100%; }
.progress-wrap {
  margin-top: 8px;
  display: none;
}
.progress-wrap.active { display: block; }
.progress-bar {
  width: 100%;
  height: 7px;
  background: var(--panel2);
  border-radius: 999px;
  overflow: hidden;
  border: 1px solid var(--border);
}
.progress-fill {
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  transition: width 0.08s linear;
}
.progress-text { font-size: 11.5px; color: var(--muted); margin-top: 4px; display: flex; justify-content: space-between; }
.gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(96px, 1fr));
  gap: 6px;
  margin-top: 10px;
  max-height: 420px;
  overflow-y: auto;
}
.gallery a {
  display: block;
  position: relative;
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow: hidden;
  text-decoration: none;
}
.gallery a:hover { border-color: var(--accent); }
.gallery img { display: block; width: 100%; height: auto; aspect-ratio: 1; }
.gallery .tag {
  position: absolute;
  left: 3px;
  top: 3px;
  font-size: 10px;
  padding: 1px 4px;
  border-radius: 3px;
  background: rgba(0, 0, 0, 0.72);
  color: #fff;
  font-family: ui-monospace, monospace;
}
details summary {
  cursor: pointer;
  color: var(--muted);
  font-size: 12px;
  user-select: none;
}
.toggle-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin: 6px 0;
  font-size: 12px;
}
.toggle-row label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  color: var(--text);
}
#errorBox {
  display: none;
  margin: 12px 16px 0;
  padding: 10px 12px;
  background: #2b1418;
  border: 1px solid var(--danger);
  border-radius: 6px;
  color: #ffd0d6;
  white-space: pre-wrap;
  font-family: ui-monospace, monospace;
  font-size: 12px;
}
</style>
</head>
<body>
<header>
  <h1>__TITLE__ <span style="color:var(--muted);font-weight:400;">— Offline Weights Lab</span></h1>
  <div class="meta">
    <label class="header-toggle" title="Pause and hide the continuous 60 FPS WebGL canvas to save laptop GPU/battery"><input type="checkbox" id="chkLiveWebgl" checked /> Live WebGL preview</label>
    <span id="statusBadge" class="badge">Loading…</span>
    <span id="fpsBadge" class="badge">-- fps</span>
    <span id="sourceBadge" class="badge">Clean weights</span>
  </div>
</header>
<div id="errorBox"></div>

<main id="mainGrid">
  <!-- Left column: Live WebGL2 Canvas + Latent Controls -->
  <div id="livePreviewCol">
    <div class="card">
      <div class="canvas-wrap">
        <canvas id="glCanvas" width="512" height="512"></canvas>
      </div>
      <div class="toggle-row">
        <label><input type="checkbox" id="uAutoWalk" checked /> Auto walk</label>
        <label><input type="checkbox" id="uSnapGrid" /> Snap to seeds</label>
        <button id="btnSnapSingle" style="margin-left:auto;">Save current PNG</button>
      </div>
      <div class="row"><label>Walk speed</label><input type="range" id="uWalkSpeed" min="-2" max="2" step="0.05" value="0.35" /><span class="val" id="vWalkSpeed">0.35</span></div>
      <details style="margin-top:6px;">
        <summary>Style mix &amp; PCA sliders</summary>
        <div class="row"><label>Drag speed</label><input type="range" id="uDragSpeed" min="0.5" max="8" step="0.1" value="3.0" /><span class="val" id="vDragSpeed">3.0</span></div>
        <div class="row"><label>Fine style mix</label><input type="range" id="uFineMix" min="0" max="1" step="0.01" value="0" /><span class="val" id="vFineMix">0.00</span></div>
        <div class="row"><label>Fine seed</label><input type="range" id="uFineSeed" min="0" max="__MAX_SEED__" step="1" value="2" /><span class="val" id="vFineSeed">2</span></div>
        <div class="row"><label>PCA #1</label><input type="range" id="uPca0" min="-2.5" max="2.5" step="0.05" value="0" /><span class="val" id="vPca0">0.00</span></div>
        <div class="row"><label>PCA #2</label><input type="range" id="uPca1" min="-2.5" max="2.5" step="0.05" value="0" /><span class="val" id="vPca1">0.00</span></div>
        <div class="row"><label>PCA #3</label><input type="range" id="uPca2" min="-2.5" max="2.5" step="0.05" value="0" /><span class="val" id="vPca2">0.00</span></div>
        <div class="row"><label>PCA #4</label><input type="range" id="uPca3" min="-2.5" max="2.5" step="0.05" value="0" /><span class="val" id="vPca3">0.00</span></div>
      </details>
    </div>
  </div>

  <!-- Right column: Glitch / Weights Input + Batch Images + Latent Walk Video -->
  <div>
    <div class="card">
      <h2>1. Weights &amp; Glitch Lab <span style="font-weight:400;text-transform:none;">float24 header always protected</span></h2>
      <div class="dropzone" id="dropzone">
        <div class="big">Drop edited weights here (or click to choose)</div>
        <div class="sub">PNG, JPG, WebP, BMP, GIF — or Audacity WAV (8/16/24/32f) &amp; headerless .raw</div>
        <input type="file" id="fileInput" accept="image/*,.wav,.raw,.pcm" style="display:none;" />
      </div>

      <div class="row">
        <label>Live JPEG (Q)</label>
        <input type="range" id="uQuality" min="50" max="100" step="1" value="100" />
        <span class="val" id="vQuality">100</span>
      </div>
      <div class="row">
        <label>Edit blend</label>
        <input type="range" id="blendSlider" min="0" max="1" step="0.01" value="1.0" />
        <span class="val" id="vBlend">100%</span>
      </div>
      <div class="row">
        <label>Truncation ψ</label>
        <input type="range" id="uTruncation" min="0" max="1.2" step="0.02" value="__DEFAULT_PSI__" />
        <span class="val" id="vTruncation">__DEFAULT_PSI__</span>
      </div>
      <div class="row" style="grid-template-columns: 112px 1fr;">
        <label>Target band</label>
        <select id="bandSelect"></select>
      </div>
      <div class="toggle-row">
        <label><input type="checkbox" id="recenterChk" /> Recenter mean (~128)</label>
        <button id="btnResetClean" style="margin-left:auto;">Reset to clean</button>
      </div>

      <div class="btn-group">
        <button id="btnExportPng" title="Clean 24-bit RGB weights PNG to open in KolourPaint/GIMP">Export clean .png</button>
        <button id="btnExportWav" title="Unsigned 8-bit PCM WAV of selected band — File -> Open directly in Audacity">Export .wav (Audacity)</button>
        <button id="btnExportRaw" title="Headerless Unsigned 8-bit PCM .raw of selected band">Export .raw</button>
        <button id="btnSaveRepacked" class="primary" title="Save current combined weights (edit + band + blend + JPEG Q) as minimal 24-bit RGB PNG">Save repacked .png</button>
      </div>
      <div class="stats" id="weightsStats">Clean weights loaded. Drop an edited file or drag Live JPEG (Q) below 100 to start.</div>
    </div>

    <div class="card">
      <h2>2. Batch Images</h2>
      <div class="field-grid">
        <label class="field"><span>Count</span><input type="number" id="imgCount" min="1" max="256" value="16" /></label>
        <label class="field"><span>Start seed</span><input type="number" id="imgStartSeed" min="0" max="__MAX_SEED__" value="0" /></label>
        <label class="field"><span>Size</span><select id="imgSize"><option value="256">256 × 256</option><option value="512" selected>512 × 512</option></select></label>
        <label class="field"><span>Mode</span><select id="imgMode"><option value="seq" selected>Sequential seeds</option><option value="random">Random blend</option></select></label>
      </div>
      <div class="btn-group">
        <button id="btnGenImages" class="primary">Generate Images</button>
        <button id="btnRandSeeds">Shuffle start</button>
        <button id="btnDownloadZip" disabled>Download ZIP</button>
        <button id="btnDownloadSheet" disabled>Download Contact Sheet</button>
      </div>
      <div class="progress-wrap" id="imgProgWrap">
        <div class="progress-bar"><div class="progress-fill" id="imgProgFill"></div></div>
        <div class="progress-text"><span id="imgProgLabel"></span><span id="imgProgPct"></span></div>
      </div>
      <div class="gallery" id="imgGallery"></div>
    </div>

    <div class="card">
      <h2>3. Latent Walk Video</h2>
      <div class="field-grid">
        <label class="field"><span>Duration (sec)</span><input type="number" id="lerpSec" min="1" max="120" step="0.5" value="10" /></label>
        <label class="field"><span>FPS</span><select id="lerpFps"><option value="24">24 fps</option><option value="30" selected>30 fps</option><option value="60">60 fps</option></select></label>
        <label class="field"><span>Keyframes</span><input type="number" id="lerpKeys" min="2" max="64" value="8" /></label>
        <label class="field"><span>Start seed</span><input type="number" id="lerpStartSeed" min="0" max="__MAX_SEED__" value="2" /></label>
        <label class="field"><span>Size</span><select id="lerpSize"><option value="256">256 × 256</option><option value="512" selected>512 × 512</option></select></label>
      </div>
      <div class="toggle-row">
        <label><input type="checkbox" id="lerpLoop" checked /> Seamless loop</label>
        <label><input type="checkbox" id="lerpRandom" /> Randomize keyframes</label>
        <label><input type="checkbox" id="lerpAutoDl" /> Auto-download when done</label>
      </div>
      <div class="btn-group">
        <button id="btnGenLerp" class="primary">Render Video</button>
        <button id="btnCancelLerp" class="danger" style="display:none;">Cancel</button>
      </div>
      <div class="progress-wrap" id="lerpProgWrap">
        <div class="progress-bar"><div class="progress-fill" id="lerpProgFill"></div></div>
        <div class="progress-text"><span id="lerpProgLabel"></span><span id="lerpProgPct"></span></div>
      </div>
      <div class="video-gallery" id="videoGallery"></div>
    </div>
  </div>
</main>

<script>
(() => {
'use strict';

const CONFIG = __CONFIG_JSON__;
const SHADERS = __SHADERS_JSON__;
const CLEAN_PNG_B64 = "__CLEAN_PNG_B64__";

const $ = (id) => document.getElementById(id);
const showError = (msg) => {
  const el = $('errorBox');
  el.style.display = 'block';
  el.textContent = String(msg);
  $('statusBadge').textContent = 'Error';
};

// ---- Base64 + CRC32 + Exact Filter-0 RGB PNG Decode/Encode ----
function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function zlibDecompress(compressed) {
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  writer.write(compressed);
  writer.close();
  const chunks = [];
  const reader = ds.readable.getReader();
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
  }
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function zlibCompress(raw) {
  const cs = new CompressionStream('deflate');
  const writer = cs.writable.getWriter();
  writer.write(raw);
  writer.close();
  const chunks = [];
  const reader = cs.readable.getReader();
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
  }
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function decodeCleanPngRgb(pngBytes, w, h) {
  // Fast bit-exact decode of our filter-0 24-bit RGB PNG via DecompressionStream('deflate')
  try {
    if (typeof DecompressionStream === 'function') {
      const idats = [];
      const dv = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
      let pos = 8;
      while (pos + 12 <= pngBytes.length) {
        const len = dv.getUint32(pos, false);
        const tag = String.fromCharCode(pngBytes[pos+4], pngBytes[pos+5], pngBytes[pos+6], pngBytes[pos+7]);
        if (tag === 'IDAT') idats.push(pngBytes.subarray(pos + 8, pos + 8 + len));
        pos += 12 + len;
      }
      const idatAll = new Uint8Array(idats.reduce((s, a) => s + a.length, 0));
      let o = 0;
      for (const a of idats) { idatAll.set(a, o); o += a.length; }
      const raw = await zlibDecompress(idatAll);
      const stride = w * 3 + 1;
      if (raw.length === h * stride) {
        const rgb = new Uint8Array(w * h * 3);
        let okFilter0 = true;
        for (let y = 0; y < h; y++) {
          if (raw[y * stride] !== 0) { okFilter0 = false; break; }
          rgb.set(raw.subarray(y * stride + 1, (y + 1) * stride), y * w * 3);
        }
        if (okFilter0) return rgb;
      }
    }
  } catch (e) {
    console.warn('Direct PNG decode fallback:', e);
  }
  const blob = new Blob([pngBytes], { type: 'image/png' });
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i]; rgb[j+1] = rgba[i+1]; rgb[j+2] = rgba[i+2];
  }
  return rgb;
}

async function encodeRawRgbPng(rgbTopDown, w, h) {
  // Writes minimal lossless 24-bit opaque RGB PNG (no alpha/ICC/gAMA, filter 0)
  const stride = w * 3 + 1;
  const raw = new Uint8Array(h * stride);
  for (let y = 0; y < h; y++) {
    raw[y * stride] = 0;
    raw.set(rgbTopDown.subarray(y * w * 3, (y + 1) * w * 3), y * stride + 1);
  }
  const idat = await zlibCompress(raw);
  function chunk(tagStr, data) {
    const out = new Uint8Array(12 + data.length);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, data.length, false);
    for (let i = 0; i < 4; i++) out[4 + i] = tagStr.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
    return out;
  }
  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, w, false);
  idv.setUint32(4, h, false);
  ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const parts = [sig, chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', new Uint8Array(0))];
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

// ---- Pure-JS Store ZIP Builder (Zero Dependencies, Offline) ----
function buildZip(files) {
  // files: [{ name: string, data: Uint8Array }]
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;
  for (const f of files) {
    const nameBytes = enc.encode(f.name);
    const crc = crc32(f.data);
    const sz = f.data.length;
    const lh = new Uint8Array(30 + nameBytes.length);
    const ldv = new DataView(lh.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(8, 0, true); // store (PNGs are already compressed)
    ldv.setUint32(14, crc, true);
    ldv.setUint32(18, sz, true);
    ldv.setUint32(22, sz, true);
    ldv.setUint16(26, nameBytes.length, true);
    lh.set(nameBytes, 30);
    localParts.push(lh, f.data);

    const ch = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(ch.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint32(16, crc, true);
    cdv.setUint32(20, sz, true);
    cdv.setUint32(24, sz, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint32(42, offset, true);
    ch.set(nameBytes, 46);
    centralParts.push(ch);

    offset += lh.length + sz;
  }
  const cdSize = centralParts.reduce((s, p) => s + p.length, 0);
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, files.length, true);
  edv.setUint16(10, files.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, offset, true);
  return new Blob([...localParts, ...centralParts, eocd], { type: 'application/zip' });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// ---- WAV Encode / Decode (8/16/24/32-bit int & 32-bit float PCM) ----
function encodeWavU8(bytes, sampleRate = 44100) {
  const out = new Uint8Array(44 + bytes.length);
  const dv = new DataView(out.buffer);
  const ws = (off, s) => { for (let i = 0; i < s.length; i++) out[off + i] = s.charCodeAt(i); };
  ws(0, 'RIFF'); dv.setUint32(4, 36 + bytes.length, true); ws(8, 'WAVE');
  ws(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true); dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate, true); dv.setUint16(32, 1, true); dv.setUint16(34, 8, true);
  ws(36, 'data'); dv.setUint32(40, bytes.length, true);
  out.set(bytes, 44);
  return out;
}

function decodeWavToU8(buf) {
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  const tagAt = (o) => String.fromCharCode(u8[o], u8[o+1], u8[o+2], u8[o+3]);
  if (u8.length < 12 || tagAt(0) !== 'RIFF' || tagAt(8) !== 'WAVE') throw new Error('Invalid WAV file');
  let pos = 12, fmtTag = 0, channels = 1, bits = 0, dataStart = -1, dataLen = 0;
  while (pos + 8 <= u8.length) {
    const cid = tagAt(pos);
    const csz = dv.getUint32(pos + 4, true);
    const body = pos + 8;
    if (cid === 'fmt ' && csz >= 16) {
      fmtTag = dv.getUint16(body, true);
      channels = dv.getUint16(body + 2, true);
      bits = dv.getUint16(body + 14, true);
      if (fmtTag === 0xfffe && csz >= 40) fmtTag = dv.getUint16(body + 24, true);
    } else if (cid === 'data') {
      dataStart = body;
      dataLen = Math.min(csz, u8.length - body);
    }
    pos += 8 + csz + (csz & 1);
  }
  if (dataStart < 0 || !bits) throw new Error('Incomplete WAV file');
  const bytesPerSample = bits / 8;
  const totalFrames = Math.floor(dataLen / (bytesPerSample * channels));
  const out = new Uint8Array(totalFrames);
  const step = bytesPerSample * channels;
  for (let i = 0; i < totalFrames; i++) {
    const o = dataStart + i * step;
    let v = 128;
    if (fmtTag === 1 && bits === 8) {
      v = u8[o];
    } else if (fmtTag === 1 && bits === 16) {
      v = Math.round(dv.getInt16(o, true) / 256 + 128);
    } else if (fmtTag === 1 && bits === 24) {
      let s = u8[o] | (u8[o+1] << 8) | (u8[o+2] << 16);
      if (s & 0x800000) s |= ~0xffffff;
      v = Math.round(s / 65536 + 128);
    } else if (fmtTag === 1 && bits === 32) {
      v = Math.round(dv.getInt32(o, true) / 16777216 + 128);
    } else if (fmtTag === 3 && bits === 32) {
      v = Math.round(dv.getFloat32(o, true) * 128 + 128);
    } else {
      throw new Error(`Unsupported WAV format=${fmtTag}, bits=${bits}`);
    }
    out[i] = v < 0 ? 0 : (v > 255 ? 255 : v);
  }
  return out;
}

// ---- Decode float24 seeds directly from clean origRgb (top-down) ----
function decodeSeedsFromOrig(origRgb) {
  const { wtex_w: W, wtex_h: H, f24_y0: F24_Y0, off_seeds: OFF_SEEDS, num_seeds: N, k_pca: K } = CONFIG;
  const seeds = new Array(N);
  const f32buf = new Float32Array(1);
  const u32buf = new Uint32Array(f32buf.buffer);
  for (let s = 0; s < N; s++) {
    const vec = new Float32Array(K);
    for (let k = 0; k < K; k++) {
      const idx = OFF_SEEDS + s * K + k;
      const x = idx % W;
      const yGlsl = F24_Y0 + Math.floor(idx / W);
      const yDisk = H - 1 - yGlsl;
      const o = (yDisk * W + x) * 3;
      u32buf[0] = ((origRgb[o] << 24) | (origRgb[o+1] << 16) | (origRgb[o+2] << 8)) >>> 0;
      vec[k] = f32buf[0];
    }
    seeds[s] = vec;
  }
  return seeds;
}

function buildCatmullRomWalk(seeds, keyIndices, totalFrames, psi, loop) {
  const K = CONFIG.k_pca;
  const M = keyIndices.length;
  const keys = keyIndices.map((idx) => {
    const src = seeds[((idx % seeds.length) + seeds.length) % seeds.length];
    const v = new Float32Array(K);
    let n2 = 0;
    for (let k = 0; k < K; k++) { const val = src[k] * psi; v[k] = val; n2 += val * val; }
    return { v, norm: Math.max(Math.sqrt(n2), 1e-6) };
  });
  const segs = loop ? M : Math.max(1, M - 1);
  const out = new Array(totalFrames);
  for (let f = 0; f < totalFrames; f++) {
    const t = loop ? (f / totalFrames) * segs : (f / Math.max(1, totalFrames - 1)) * segs;
    const i1 = Math.min(Math.floor(t), segs - 1);
    const u = t - i1;
    const u2 = u * u, u3 = u2 * u;
    const getK = (i) => loop ? keys[((i % M) + M) % M] : keys[Math.max(0, Math.min(M - 1, i))];
    const p0 = getK(i1 - 1).v, p1 = getK(i1).v, p2 = getK(i1 + 1).v, p3 = getK(i1 + 2).v;
    const tgtNorm = (1 - u) * getK(i1).norm + u * getK(i1 + 1).norm;
    const raw = new Float32Array(K);
    let r2 = 0;
    for (let k = 0; k < K; k++) {
      const val = 0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * u + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * u2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * u3);
      raw[k] = val;
      r2 += val * val;
    }
    const sc = tgtNorm / Math.max(Math.sqrt(r2), 1e-6);
    for (let k = 0; k < K; k++) raw[k] *= sc;
    out[f] = raw;
  }
  return out;
}

// ---- WebGL2 Multipass Engine ----
async function main() {
  const cleanPngBytes = b64ToBytes(CLEAN_PNG_B64);
  const W = CONFIG.wtex_w, H = CONFIG.wtex_h, HDR = CONFIG.header_rows;
  const origRgb = await decodeCleanPngRgb(cleanPngBytes, W, H);
  const seeds = decodeSeedsFromOrig(origRgb);

  // Populate band selector
  const bandSelect = $('bandSelect');
  for (const b of CONFIG.band_list) {
    const opt = document.createElement('option');
    opt.value = b.key;
    opt.textContent = `${b.label} (y=${b.y0}..${b.y1 - 1})`;
    bandSelect.appendChild(opt);
  }

  // State for edited weights
  let editedRgb = null; // null = clean
  let editedLabel = 'Clean weights';
  let currentCombinedRgb = new Uint8Array(origRgb);
  let texRev = 1;

  // WebGL2 Setup
  const canvas = $('glCanvas');
  const gl = canvas.getContext('webgl2', { alpha: false, preserveDrawingBuffer: true });
  if (!gl) { showError('WebGL2 is required but not available in this browser.'); return; }
  let floatFmt = null, floatFilter = gl.LINEAR;
  if (gl.getExtension('EXT_color_buffer_float')) {
    floatFmt = gl.RGBA32F;
    floatFilter = gl.getExtension('OES_texture_float_linear') ? gl.LINEAR : gl.NEAREST;
  } else if (gl.getExtension('EXT_color_buffer_half_float')) {
    floatFmt = gl.RGBA16F;
  } else {
    showError('Browser lacks EXT_color_buffer_float / half_float.');
    return;
  }

  const VERT = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`;
  const customNames = [
    'uQuality', 'uTexRev', 'uExtMode',
    'uAutoWalk', 'uWalkSpeed', 'uDragSpeed', 'uTruncation',
    'uFineMix', 'uFineSeed', 'uSnapGrid', 'uPca0', 'uPca1', 'uPca2', 'uPca3'
  ];
  const uniformValues = {
    uQuality: 100, uTexRev: 1, uExtMode: 0,
    uAutoWalk: 1, uWalkSpeed: 0.35, uDragSpeed: 3.0, uTruncation: CONFIG.default_psi,
    uFineMix: 0, uFineSeed: 2, uSnapGrid: 0, uPca0: 0, uPca1: 0, uPca2: 0, uPca3: 0
  };
  const HEADER = `#version 300 es
precision highp float;
precision highp int;
uniform vec3 iResolution;
uniform float iTime;
uniform float iTimeDelta;
uniform float iFrameRate;
uniform int iFrame;
uniform int iPass;
uniform vec4 iMouse;
uniform vec4 iDate;
uniform vec3 iChannelResolution[4];
uniform float iChannelTime[4];
#define HW_PERFORMANCE 1
uniform highp sampler2D iChannel0;
uniform highp sampler2D iChannel1;
uniform highp sampler2D iChannel2;
uniform highp sampler2D iChannel3;
${customNames.map((n) => `uniform float ${n};\n#define HAS_${n} 1`).join('\n')}
out vec4 shaderColor;
`;
  const FOOTER = `\nvoid main() { mainImage(shaderColor, gl_FragCoord.xy); }\n`;

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || 'Shader compile failed');
    }
    return s;
  }
  const vs = compileShader(gl.VERTEX_SHADER, VERT);
  function makeProgram(name, body) {
    const p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, HEADER + '#line 1 1\n' + SHADERS.Common + '\n#line 1 0\n' + body + FOOTER));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(`${name} link error: ${gl.getProgramInfoLog(p)}`);
    }
    gl.useProgram(p);
    const u = {};
    for (const k of ['iResolution','iTime','iTimeDelta','iFrameRate','iFrame','iPass','iMouse','iDate','iChannelResolution','iChannelTime', ...customNames]) {
      u[k] = gl.getUniformLocation(p, k);
    }
    for (let i = 0; i < 4; i++) gl.uniform1i(gl.getUniformLocation(p, 'iChannel' + i), i);
    return { name, program: p, u };
  }

  function makeBufferTarget(w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, floatFmt, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, floatFilter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, floatFilter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fb };
  }
  function makeBuffer(name, body, w, h, passes) {
    return {
      ...makeProgram(name, body),
      w, h, passes,
      front: makeBufferTarget(w, h),
      back: makeBufferTarget(w, h),
    };
  }

  const bufA = makeBuffer('Buffer A', SHADERS.BufferA, W, CONFIG.buf_a_h, 4);
  const bufB = makeBuffer('Buffer B', SHADERS.BufferB, CONFIG.buf_b_w, CONFIG.buf_b_h, 1);
  const bufC = makeBuffer('Buffer C', SHADERS.BufferC, CONFIG.buf_c_w, CONFIG.buf_c_h, 2);
  const bufD = makeBuffer('Buffer D', SHADERS.BufferD, CONFIG.buf_d_w, CONFIG.buf_d_h, CONFIG.buf_d_passes);
  const imgPass = makeProgram('Image', SHADERS.Image);

  // Source weights texture (RGBA8, uploaded directly from Uint8Array with UNPACK_FLIP_Y_WEBGL=true)
  const weightsTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, weightsTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const rgbaScratch = new Uint8Array(W * H * 4);

  function uploadRgbToWeightsTex(rgbTopDown) {
    for (let i = 0, j = 0; i < rgbTopDown.length; i += 3, j += 4) {
      rgbaScratch[j] = rgbTopDown[i];
      rgbaScratch[j+1] = rgbTopDown[i+1];
      rgbaScratch[j+2] = rgbTopDown[i+2];
      rgbaScratch[j+3] = 255;
    }
    gl.bindTexture(gl.TEXTURE_2D, weightsTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgbaScratch);
    texRev++;
    uniformValues.uTexRev = texRev;
  }

  // External latent texture (K_GROUPS x 1 RGBA32F)
  const extLatentTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, extLatentTex);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, CONFIG.k_groups, 1);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  function uploadExtLatent(vec128) {
    gl.bindTexture(gl.TEXTURE_2D, extLatentTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, CONFIG.k_groups, 1, gl.RGBA, gl.FLOAT, vec128);
  }

  const mouse = new Float32Array(4);
  const chanRes = new Float32Array(12);
  const chanTime = new Float32Array(4);
  let iTime = 0, iTimeDelta = 0, iFrame = 0;

  function runPass(pass, inputs, isImage = false) {
    gl.useProgram(pass.program);
    const u = pass.u;
    gl.uniform3f(u.iResolution, canvas.width, canvas.height, 1);
    gl.uniform1f(u.iTime, iTime);
    gl.uniform1f(u.iTimeDelta, iTimeDelta);
    gl.uniform1f(u.iFrameRate, iTimeDelta > 0 ? 1 / iTimeDelta : 0);
    gl.uniform1i(u.iFrame, iFrame);
    gl.uniform4fv(u.iMouse, mouse);
    for (const k of customNames) {
      if (u[k] !== null) gl.uniform1f(u[k], uniformValues[k]);
    }
    const iters = isImage ? 1 : pass.passes;
    for (let p = 0; p < iters; p++) {
      if (isImage) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, canvas.width, canvas.height);
      } else {
        gl.bindFramebuffer(gl.FRAMEBUFFER, pass.back.fb);
        gl.viewport(0, 0, pass.w, pass.h);
      }
      gl.uniform1i(u.iPass, p);
      chanRes.fill(0);
      for (let i = 0; i < 4; i++) {
        gl.activeTexture(gl.TEXTURE0 + i);
        const inp = inputs[i];
        if (!inp) {
          gl.bindTexture(gl.TEXTURE_2D, null);
        } else if (inp.isBuf) {
          gl.bindTexture(gl.TEXTURE_2D, inp.front.tex);
          chanRes[i * 3] = inp.w; chanRes[i * 3 + 1] = inp.h; chanRes[i * 3 + 2] = 1;
        } else {
          gl.bindTexture(gl.TEXTURE_2D, inp.tex);
          chanRes[i * 3] = inp.w; chanRes[i * 3 + 1] = inp.h; chanRes[i * 3 + 2] = 1;
        }
      }
      gl.uniform3fv(u.iChannelResolution, chanRes);
      gl.uniform1fv(u.iChannelTime, chanTime);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!isImage) {
        const tmp = pass.front; pass.front = pass.back; pass.back = tmp;
      }
    }
  }

  const wTexWrap = { tex: weightsTex, w: W, h: H };
  const extWrap = { tex: extLatentTex, w: CONFIG.k_groups, h: 1 };
  bufA.isBuf = bufB.isBuf = bufC.isBuf = bufD.isBuf = true;

  function renderFrame() {
    runPass(bufA, [bufA, wTexWrap, null, null], false);
    runPass(bufB, [bufB, wTexWrap, extWrap, null], false);
    runPass(bufC, [bufC, bufB, bufA, null], false);
    runPass(bufD, [bufD, bufC, bufA, null], false);
    runPass(imgPass, [bufD, null, null, null], true);
    mouse[3] = -Math.abs(mouse[3]);
    iFrame++;
  }

  // ---- Combine clean + edited weights (header protected, band, blend, recenter) ----
  function getBandRange() {
    const key = bandSelect.value;
    const found = CONFIG.band_list.find((b) => b.key === key) || CONFIG.band_list[0];
    return [Math.max(HDR, found.y0), Math.min(H, found.y1), found.label];
  }

  function applyWeightsMix() {
    const [y0, y1, bandLabel] = getBandRange();
    const alpha = Number($('blendSlider').value);
    const recenter = $('recenterChk').checked;
    currentCombinedRgb.set(origRgb);

    let sumDiff = 0, maxDiff = 0, changed = 0, bandCount = (y1 - y0) * W * 3;
    if (editedRgb) {
      const shift = [0, 0, 0];
      if (recenter) {
        const npix = (y1 - y0) * W;
        let o0=0,o1=0,o2=0, e0=0,e1=0,e2=0;
        for (let y = y0; y < y1; y++) {
          let p = y * W * 3;
          for (let x = 0; x < W; x++, p += 3) {
            o0 += origRgb[p]; o1 += origRgb[p+1]; o2 += origRgb[p+2];
            e0 += editedRgb[p]; e1 += editedRgb[p+1]; e2 += editedRgb[p+2];
          }
        }
        shift[0] = (o0 - e0) / npix;
        shift[1] = (o1 - e1) / npix;
        shift[2] = (o2 - e2) / npix;
      }
      for (let y = y0; y < y1; y++) {
        let p = y * W * 3;
        for (let x = 0; x < W; x++, p += 3) {
          for (let c = 0; c < 3; c++) {
            const ov = origRgb[p + c];
            let ev = editedRgb[p + c] + shift[c];
            if (ev < 0) ev = 0; else if (ev > 255) ev = 255;
            const mv = Math.max(0, Math.min(255, Math.round(ov * (1 - alpha) + ev * alpha)));
            currentCombinedRgb[p + c] = mv;
            const d = Math.abs(mv - ov);
            sumDiff += d;
            if (d > maxDiff) maxDiff = d;
            if (d > 0) changed++;
          }
        }
      }
      // Guarantee header bit-exact
      currentCombinedRgb.set(origRgb.subarray(0, HDR * W * 3), 0);
    }

    uploadRgbToWeightsTex(currentCombinedRgb);
    const qVal = Math.round(uniformValues.uQuality);
    $('sourceBadge').textContent = editedRgb ? `${editedLabel} (${Math.round(alpha * 100)}%)` : (qVal < 100 ? `Clean + JPEG Q=${qVal}` : 'Clean weights');
    $('sourceBadge').className = 'badge ' + ((editedRgb || qVal < 100) ? 'warn' : 'ok');

    const bpr = W * 3;
    const sec = ((y1 - y0) * bpr / 44100).toFixed(2);
    const diffLine = editedRgb
      ? `Edit: ${editedLabel} | Band: ${bandLabel} | Blend: ${Math.round(alpha*100)}%${recenter ? ' + recenter' : ''}\nBand diff: mean ${(sumDiff/bandCount).toFixed(2)}/127, max ${maxDiff}, changed ${(changed/bandCount*100).toFixed(1)}%`
      : `Clean original weights (${W}×${H}, float24 header y=0..${HDR-1} locked)`;
    const jpegLine = qVal < 100 ? `\nLive GPU-JPEG: Q=${qVal} (4:4:4, BT.601)` : '';
    const audLine = `\nAudacity band export (${bandLabel}): ${sec}s @ 44100 Hz (65.31 ms/row)`;
    $('weightsStats').textContent = diffLine + jpegLine + audLine;
  }

  // ---- Handle Dropped / Selected Files (Image OR WAV OR RAW) ----
  async function loadUserFile(file) {
    try {
      const name = file.name;
      const ext = (name.split('.').pop() || '').toLowerCase();
      const [y0, y1] = getBandRange();
      let ed = new Uint8Array(origRgb);

      if (ext === 'wav' || ext === 'raw' || ext === 'pcm') {
        const buf = await file.arrayBuffer();
        const samples = ext === 'wav' ? decodeWavToU8(buf) : new Uint8Array(buf);
        const bandBytes = (y1 - y0) * W * 3;
        const int8Bytes = (H - HDR) * W * 3;
        const fullBytes = H * W * 3;
        const cands = [
          { n: bandBytes, sy0: y0, sy1: y1 },
          { n: int8Bytes, sy0: HDR, sy1: H },
          { n: fullBytes, sy0: 0, sy1: H },
        ];
        cands.sort((a, b) => Math.abs(samples.length - a.n) - Math.abs(samples.length - b.n));
        const pick = cands[0];
        const fitted = new Uint8Array(pick.n);
        fitted.fill(128);
        fitted.set(samples.subarray(0, Math.min(samples.length, pick.n)), 0);
        ed.set(fitted, pick.sy0 * W * 3);
      } else {
        const bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
        const c = document.createElement('canvas');
        c.width = W; c.height = H;
        const ctx = c.getContext('2d', { willReadFrequently: true });
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(bmp, 0, 0, W, H);
        const rgba = ctx.getImageData(0, 0, W, H).data;
        for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
          ed[j] = rgba[i]; ed[j+1] = rgba[i+1]; ed[j+2] = rgba[i+2];
        }
      }
      ed.set(origRgb.subarray(0, HDR * W * 3), 0);
      editedRgb = ed;
      editedLabel = name;
      applyWeightsMix();
    } catch (err) {
      showError('Failed to load file: ' + err.message);
    }
  }

  // ---- Drag & Drop + File Input ----
  const dz = $('dropzone'), fi = $('fileInput');
  dz.addEventListener('click', () => fi.click());
  fi.addEventListener('change', () => { if (fi.files[0]) loadUserFile(fi.files[0]); fi.value = ''; });
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; document.body.classList.add('dragging'); });
  window.addEventListener('dragover', (e) => { e.preventDefault(); });
  window.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) document.body.classList.remove('dragging'); });
  window.addEventListener('drop', (e) => {
    e.preventDefault(); dragDepth = 0; document.body.classList.remove('dragging');
    if (e.dataTransfer.files[0]) loadUserFile(e.dataTransfer.files[0]);
  });

  // ---- Bind Sliders & Toggles ----
  const sliderSpecs = [
    ['uWalkSpeed', 'vWalkSpeed', 2], ['uTruncation', 'vTruncation', 2], ['uDragSpeed', 'vDragSpeed', 1],
    ['uFineMix', 'vFineMix', 2], ['uFineSeed', 'vFineSeed', 0],
    ['uPca0', 'vPca0', 2], ['uPca1', 'vPca1', 2], ['uPca2', 'vPca2', 2], ['uPca3', 'vPca3', 2],
  ];
  for (const [id, vid, dec] of sliderSpecs) {
    const el = $(id);
    el.addEventListener('input', () => {
      const v = Number(el.value);
      uniformValues[id] = v;
      $(vid).textContent = v.toFixed(dec);
    });
  }
  $('uAutoWalk').addEventListener('change', () => { uniformValues.uAutoWalk = $('uAutoWalk').checked ? 1 : 0; });
  $('uSnapGrid').addEventListener('change', () => { uniformValues.uSnapGrid = $('uSnapGrid').checked ? 1 : 0; });
  $('uQuality').addEventListener('input', () => {
    uniformValues.uQuality = Number($('uQuality').value);
    $('vQuality').textContent = String(Math.round(uniformValues.uQuality));
    applyWeightsMix();
  });
  $('blendSlider').addEventListener('input', () => {
    $('vBlend').textContent = Math.round(Number($('blendSlider').value) * 100) + '%';
    applyWeightsMix();
  });
  bandSelect.addEventListener('change', applyWeightsMix);
  $('recenterChk').addEventListener('change', applyWeightsMix);
  $('btnResetClean').addEventListener('click', () => {
    editedRgb = null; editedLabel = 'Clean weights';
    $('uQuality').value = '100'; $('vQuality').textContent = '100'; uniformValues.uQuality = 100;
    $('blendSlider').value = '1.0'; $('vBlend').textContent = '100%';
    $('recenterChk').checked = false;
    applyWeightsMix();
  });

  // ---- Pointer Drag on Canvas ----
  function ptrPos(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * canvas.width / r.width, (r.bottom - e.clientY) * canvas.height / r.height];
  }
  canvas.addEventListener('pointerdown', (e) => {
    if (busy) return;
    const [x, y] = ptrPos(e);
    mouse.set([x, y, x, y]);
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!busy && mouse[2] > 0) mouse.set(ptrPos(e));
  });
  for (const t of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(t, () => { mouse[2] = -Math.abs(mouse[2]); });
  }

  // ---- Export Clean / Repacked / WAV / RAW ----
  $('btnExportPng').addEventListener('click', () => {
    triggerDownload(new Blob([cleanPngBytes], { type: 'image/png' }), `${CONFIG.name}-weights.png`);
  });
  $('btnExportWav').addEventListener('click', () => {
    const [y0, y1] = getBandRange();
    const slice = origRgb.subarray(y0 * W * 3, y1 * W * 3);
    const wav = encodeWavU8(slice, 44100);
    const suffix = bandSelect.value === 'all' ? '' : `-${bandSelect.value}`;
    triggerDownload(new Blob([wav], { type: 'audio/wav' }), `${CONFIG.name}-weights${suffix}.wav`);
  });
  $('btnExportRaw').addEventListener('click', () => {
    const [y0, y1] = getBandRange();
    const slice = origRgb.subarray(y0 * W * 3, y1 * W * 3);
    const suffix = bandSelect.value === 'all' ? '' : `-${bandSelect.value}`;
    triggerDownload(new Blob([slice], { type: 'application/octet-stream' }), `${CONFIG.name}-weights${suffix}.raw`);
  });
  $('btnSaveRepacked').addEventListener('click', async () => {
    // If Live JPEG Q < 100, read back Buffer A (which has both edit + GPU-JPEG applied + lossless header!)
    let outRgb = new Uint8Array(currentCombinedRgb);
    if (uniformValues.uQuality < 99.5) {
      runPass(bufA, [bufA, wTexWrap, null, null], false);
      gl.bindFramebuffer(gl.FRAMEBUFFER, bufA.front.fb);
      const px = new Float32Array(W * H * 4);
      gl.readPixels(0, 0, W, H, gl.RGBA, gl.FLOAT, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      // Flip bottom-up GLSL -> top-down disk RGB
      for (let y = 0; y < H; y++) {
        const srcRow = (H - 1 - y) * W * 4;
        const dstRow = y * W * 3;
        for (let x = 0; x < W; x++) {
          const s = srcRow + x * 4, d = dstRow + x * 3;
          outRgb[d]   = Math.max(0, Math.min(255, Math.round(px[s] * 255)));
          outRgb[d+1] = Math.max(0, Math.min(255, Math.round(px[s+1] * 255)));
          outRgb[d+2] = Math.max(0, Math.min(255, Math.round(px[s+2] * 255)));
        }
      }
      outRgb.set(origRgb.subarray(0, HDR * W * 3), 0);
    }
    const png = await encodeRawRgbPng(outRgb, W, H);
    const qTag = uniformValues.uQuality < 100 ? `-Q${Math.round(uniformValues.uQuality)}` : '';
    triggerDownload(new Blob([png], { type: 'image/png' }), `${CONFIG.name}-repacked${qTag}.png`);
  });
  $('btnSnapSingle').addEventListener('click', () => {
    canvas.toBlob((blob) => { if (blob) triggerDownload(blob, `${CONFIG.name}-snap.png`); }, 'image/png');
  });

  // ---- Batch: Render Images ----
  let busy = false;
  let lastZipFiles = [];
  let lastSheetBlob = null;

  $('btnRandSeeds').addEventListener('click', () => {
    $('imgStartSeed').value = String(Math.floor(Math.random() * CONFIG.num_seeds));
  });

  function renderLatentToCanvas(vec128, size) {
    if (canvas.width !== size || canvas.height !== size) {
      canvas.width = size; canvas.height = size;
    }
    uniformValues.uExtMode = 1;
    uploadExtLatent(vec128);
    renderFrame();
    gl.finish();
  }

  $('btnGenImages').addEventListener('click', async () => {
    if (busy) return;
    busy = true;
    $('btnGenImages').disabled = true;
    $('btnGenLerp').disabled = true;
    $('btnDownloadZip').disabled = true;
    $('btnDownloadSheet').disabled = true;

    const count = Math.max(1, Math.min(256, parseInt($('imgCount').value, 10) || 16));
    const startSeed = Math.max(0, parseInt($('imgStartSeed').value, 10) || 0);
    const size = parseInt($('imgSize').value, 10) || 512;
    const mode = $('imgMode').value;
    const psi = uniformValues.uTruncation;

    const gal = $('imgGallery');
    gal.replaceChildren();
    lastZipFiles = [];
    const pw = $('imgProgWrap'); pw.classList.add('active');

    const cols = Math.min(count, Math.ceil(Math.sqrt(count)));
    const rows = Math.ceil(count / cols);
    const tile = Math.min(256, size);
    const sheet = document.createElement('canvas');
    sheet.width = cols * tile; sheet.height = rows * tile;
    const sctx = sheet.getContext('2d');

    const prevW = canvas.width, prevH = canvas.height;
    const t0 = performance.now();
    try {
      for (let i = 0; i < count; i++) {
        let vec, label;
        if (mode === 'random') {
          // Random variance-preserving 2-seed spherical blend for infinite novel faces
          const a = Math.floor(Math.random() * seeds.length);
          const b = Math.floor(Math.random() * seeds.length);
          const u = Math.random();
          const norm = 1 / Math.sqrt((1 - u) * (1 - u) + u * u);
          vec = new Float32Array(CONFIG.k_pca);
          for (let k = 0; k < CONFIG.k_pca; k++) vec[k] = ((1 - u) * seeds[a][k] + u * seeds[b][k]) * norm * psi;
          label = `rand_${String(i).padStart(3, '0')}`;
        } else {
          const s = (startSeed + i) % seeds.length;
          vec = new Float32Array(CONFIG.k_pca);
          for (let k = 0; k < CONFIG.k_pca; k++) vec[k] = seeds[s][k] * psi;
          label = `seed_${String(s).padStart(3, '0')}`;
        }

        renderLatentToCanvas(vec, size);
        sctx.drawImage(canvas, (i % cols) * tile, Math.floor(i / cols) * tile, tile, tile);

        const blob = await new Promise((res) => canvas.toBlob(res, 'image/png'));
        const bytes = new Uint8Array(await blob.arrayBuffer());
        const fname = `${label}.png`;
        lastZipFiles.push({ name: fname, data: bytes });

        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = fname; a.title = `Click to download ${fname}`;
        const im = document.createElement('img'); im.src = url;
        const tag = document.createElement('span'); tag.className = 'tag'; tag.textContent = label.replace('seed_', '#').replace('rand_', 'r');
        a.append(im, tag);
        gal.append(a);

        const pct = Math.round(((i + 1) / count) * 100);
        $('imgProgFill').style.width = pct + '%';
        $('imgProgLabel').textContent = `Rendered ${i + 1} / ${count} (${((performance.now() - t0) / 1000).toFixed(2)}s)`;
        $('imgProgPct').textContent = pct + '%';
        if ((i & 3) === 3) await new Promise((r) => setTimeout(r, 0));
      }
      lastSheetBlob = await new Promise((res) => sheet.toBlob(res, 'image/png'));
      $('btnDownloadZip').disabled = false;
      $('btnDownloadSheet').disabled = false;
    } catch (err) {
      showError('Image generation failed: ' + err.message);
    } finally {
      uniformValues.uExtMode = 0;
      canvas.width = prevW; canvas.height = prevH;
      busy = false;
      $('btnGenImages').disabled = false;
      $('btnGenLerp').disabled = false;
    }
  });

  $('btnDownloadZip').addEventListener('click', () => {
    if (!lastZipFiles.length) return;
    const zip = buildZip(lastZipFiles);
    triggerDownload(zip, `${CONFIG.name}-${lastZipFiles.length}imgs.zip`);
  });
  $('btnDownloadSheet').addEventListener('click', () => {
    if (!lastSheetBlob) return;
    triggerDownload(lastSheetBlob, `${CONFIG.name}-sheet-${lastZipFiles.length}.png`);
  });

  // ---- Batch: Render Latent Walk Video ----
  let cancelLerp = false;
  $('btnCancelLerp').addEventListener('click', () => { cancelLerp = true; });

  $('btnGenLerp').addEventListener('click', async () => {
    if (busy) return;
    if (typeof MediaRecorder === 'undefined' || typeof HTMLCanvasElement.prototype.captureStream !== 'function') {
      showError('MediaRecorder / canvas.captureStream is not supported in this browser.');
      return;
    }
    busy = true;
    cancelLerp = false;
    $('btnGenImages').disabled = true;
    $('btnGenLerp').disabled = true;
    $('btnCancelLerp').style.display = 'inline-block';

    const sec = Math.max(0.5, Math.min(120, parseFloat($('lerpSec').value) || 10));
    const fps = parseInt($('lerpFps').value, 10) || 30;
    const kKeys = Math.max(2, Math.min(64, parseInt($('lerpKeys').value, 10) || 8));
    const startSeed = Math.max(0, parseInt($('lerpStartSeed').value, 10) || 0);
    const size = parseInt($('lerpSize').value, 10) || 512;
    const loop = $('lerpLoop').checked;
    const randomize = $('lerpRandom').checked;
    const autoDl = $('lerpAutoDl').checked;
    const psi = uniformValues.uTruncation;

    const totalFrames = Math.max(2, Math.round(sec * fps));
    const keyIndices = [];
    for (let i = 0; i < kKeys; i++) {
      keyIndices.push(randomize ? Math.floor(Math.random() * seeds.length) : (startSeed + i) % seeds.length);
    }
    const walkVecs = buildCatmullRomWalk(seeds, keyIndices, totalFrames, psi, loop);

    const mimes = [
      ['video/mp4;codecs=avc1.42E01E', 'mp4'],
      ['video/mp4', 'mp4'],
      ['video/webm;codecs=vp9', 'webm'],
      ['video/webm;codecs=vp8', 'webm'],
      ['video/webm', 'webm'],
    ];
    let pickedMime = '', pickedExt = 'webm';
    for (const [m, e] of mimes) {
      if (MediaRecorder.isTypeSupported(m)) { pickedMime = m; pickedExt = e; break; }
    }

    const recCanvas = document.createElement('canvas');
    recCanvas.width = size; recCanvas.height = size;
    const recCtx = recCanvas.getContext('2d');
    const prevW = canvas.width, prevH = canvas.height;

    const pw = $('lerpProgWrap'); pw.classList.add('active');
    $('lerpProgFill').style.width = '0%';

    try {
      const stream = recCanvas.captureStream(fps);
      const track = stream.getVideoTracks()[0];
      const rec = new MediaRecorder(stream, {
        ...(pickedMime ? { mimeType: pickedMime } : {}),
        videoBitsPerSecond: 8_000_000,
      });
      const chunks = [];
      rec.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };
      const stopped = new Promise((res) => { rec.onstop = res; });

      rec.start();
      const frameMs = 1000 / fps;
      const t0 = performance.now();
      for (let f = 0; f < totalFrames; f++) {
        if (cancelLerp) break;
        renderLatentToCanvas(walkVecs[f], size);
        recCtx.drawImage(canvas, 0, 0, size, size);
        if (track && typeof track.requestFrame === 'function') track.requestFrame();
        const pct = Math.round(((f + 1) / totalFrames) * 100);
        $('lerpProgFill').style.width = pct + '%';
        $('lerpProgLabel').textContent = `Recording frame ${f + 1} / ${totalFrames} (${((f + 1) / fps).toFixed(1)}s / ${sec}s)`;
        $('lerpProgPct').textContent = pct + '%';
        const wait = (t0 + (f + 1) * frameMs) - performance.now();
        if (wait > 1) await new Promise((r) => setTimeout(r, wait));
        else await new Promise((r) => requestAnimationFrame(r));
      }
      rec.stop();
      await stopped;
      stream.getTracks().forEach((t) => t.stop());

      if (!cancelLerp && chunks.length) {
        const blob = new Blob(chunks, { type: pickedMime || 'video/webm' });
        const qVal = Math.round(uniformValues.uQuality);
        const tag = editedRgb ? `${editedLabel.replace(/\.[^.]+$/, '')}-${Math.round(Number($('blendSlider').value)*100)}pct` : (qVal < 100 ? `Q${qVal}` : 'clean');
        const fname = `${CONFIG.name}-${tag}-${sec}s-${fps}fps.${pickedExt}`;
        const url = URL.createObjectURL(blob);

        // Show rendered video inline in the video gallery
        const item = document.createElement('div');
        item.className = 'video-item';
        const vid = document.createElement('video');
        vid.src = url;
        vid.controls = true;
        vid.loop = true;
        vid.muted = true;
        vid.autoplay = true;
        vid.playsInline = true;
        const meta = document.createElement('div');
        meta.className = 'vmeta';
        const lbl = document.createElement('span');
        lbl.textContent = `${tag} · ${sec}s @ ${fps}fps (${(blob.size / 1e6).toFixed(2)} MB)`;
        const dl = document.createElement('a');
        dl.href = url;
        dl.download = fname;
        dl.textContent = 'Download';
        meta.append(lbl, dl);
        item.append(vid, meta);
        $('videoGallery').prepend(item);

        if (autoDl) triggerDownload(blob, fname);
        $('lerpProgLabel').textContent = `Done: ${fname} (${(blob.size / 1e6).toFixed(2)} MB)`;
      } else {
        $('lerpProgLabel').textContent = 'Cancelled';
      }
    } catch (err) {
      showError('Video render failed: ' + err.message);
    } finally {
      uniformValues.uExtMode = 0;
      canvas.width = prevW; canvas.height = prevH;
      busy = false;
      $('btnGenImages').disabled = false;
      $('btnGenLerp').disabled = false;
      $('btnCancelLerp').style.display = 'none';
    }
  });

  // ---- Live WebGL preview toggle (pause/hide continuous rendering to save laptop GPU) ----
  let livePreview = true;
  try {
    const saved = localStorage.getItem('weights-lab-live-webgl');
    if (saved === '0') livePreview = false;
  } catch (e) {}
  const chkLive = $('chkLiveWebgl');
  chkLive.checked = livePreview;

  function syncLiveToggle() {
    livePreview = chkLive.checked;
    try { localStorage.setItem('weights-lab-live-webgl', livePreview ? '1' : '0'); } catch (e) {}
    $('mainGrid').classList.toggle('webgl-off', !livePreview);
    if (!livePreview) {
      $('fpsBadge').textContent = 'WebGL paused';
    }
  }
  chkLive.addEventListener('change', syncLiveToggle);
  syncLiveToggle();

  // ---- Start Interactive Loop ----
  applyWeightsMix();
  $('statusBadge').textContent = 'WebGL2 Ready';
  $('statusBadge').className = 'badge ok';

  let lastMs = 0, fpsCount = 0, fpsWindow = 0;
  function loop(ms) {
    requestAnimationFrame(loop);
    if (!livePreview || busy || document.hidden) { lastMs = ms; return; }
    iTimeDelta = lastMs ? Math.min(0.1, (ms - lastMs) / 1000) : 0;
    lastMs = ms;
    iTime += iTimeDelta;
    renderFrame();
    fpsCount++;
    if (ms - fpsWindow >= 500) {
      $('fpsBadge').textContent = `${Math.round(fpsCount * 1000 / (ms - fpsWindow))} fps`;
      fpsCount = 0; fpsWindow = ms;
    }
  }
  requestAnimationFrame(loop);
}

main().catch((err) => showError(err.stack || err.message || String(err)));
})();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Path to *_glsl.bin or Colab export .zip")
    ap.add_argument("-o", "--output", required=True, help="Output standalone HTML path")
    ap.add_argument("--name", default=None, help="Display / file prefix name (default: run_name from bin)")
    args = ap.parse_args()

    payload = sf.load_bin_bytes(args.input)
    wtex_bu, layout = sf.parse_and_pack(payload)
    name = args.name or layout["meta"].get("run_name", "stylegan")
    tabs = sf.generate_shaders(layout, name, f"{name}-weights.png")

    wtex_w, wtex_h = layout["wtex_w"], layout["wtex_h"]
    buf_a_h = ((wtex_h + 7) // 8) * 8
    header_rows = wtex_h - layout["f24_y0"]

    # Write clean minimal 24-bit RGB PNG bytes to base64-embed
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = tf.name
    try:
        sf.write_raw_rgb_png(tmp_png, wtex_bu)
        with open(tmp_png, "rb") as f:
            clean_png_b64 = base64.b64encode(f.read()).decode("ascii")
    finally:
        if os.path.exists(tmp_png):
            os.unlink(tmp_png)

    bands = rw.compute_bands(layout)
    band_labels = [
        ("all", "All editable int8"),
        ("affine", "Affine (palette / style)"),
        ("dense", "All dense 3x3 (4..32px)"),
        ("32px", "32px dense (shading / bangs)"),
        ("16px", "16px dense (eyes / face)"),
        ("8px", "8px dense (head shape)"),
        ("4px", "4px dense (coarse pose)"),
        ("highres", "High-res 64..256px + toRGB"),
        ("torgb_coarse", "Coarse toRGB (4..32px)"),
    ]
    band_list = [
        {"key": k, "label": lbl, "y0": bands[k][0], "y1": bands[k][1]}
        for k, lbl in band_labels
        if k in bands and bands[k][1] > bands[k][0]
    ]

    config = {
        "name": name,
        "wtex_w": wtex_w,
        "wtex_h": wtex_h,
        "buf_a_h": buf_a_h,
        "header_rows": header_rows,
        "f24_y0": layout["f24_y0"],
        "off_seeds": layout["f24_offsets"]["OFF_SEEDS"],
        "num_seeds": layout["num_seeds"],
        "k_groups": layout["k_groups"],
        "k_pca": layout["k_groups"] * 4,
        "default_psi": round(float(layout["default_psi"]), 2),
        "buf_b_w": layout["buf_a_size"][0],
        "buf_b_h": layout["buf_a_size"][1],
        "buf_c_w": layout["buf_b_size"][0],
        "buf_c_h": layout["buf_b_size"][1],
        "buf_d_w": layout["buf_c_size"][0],
        "buf_d_h": layout["buf_c_size"][1],
        "buf_d_passes": len(layout["c_passes"]),
        "band_list": band_list,
    }
    shaders = {
        "Common": tabs["Common"],
        "BufferA": make_buffer_a_jpeg_glsl(wtex_h),
        "BufferB": make_buffer_b_latent_glsl(tabs["Buffer A"]),
        "BufferC": tabs["Buffer B"],
        "BufferD": tabs["Buffer C"],
        "Image": tabs["Image"],
    }

    # Prevent accidental </script> termination inside JSON
    safe_json = lambda obj: json.dumps(obj).replace("</", "<\\/")
    html = (
        HTML_TEMPLATE
        .replace("__TITLE__", name)
        .replace("__DEFAULT_PSI__", f"{config['default_psi']:.2f}")
        .replace("__MAX_SEED__", str(config["num_seeds"] - 1))
        .replace("__CONFIG_JSON__", safe_json(config))
        .replace("__SHADERS_JSON__", safe_json(shaders))
        .replace("__CLEAN_PNG_B64__", clean_png_b64)
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print(f"Built standalone Weights Lab: {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
