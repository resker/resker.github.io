// Initech coffee mug in WebGPU. No libraries: geometry is generated here,
// shading is the WGSL below. Drag to orbit; the steam rises faster while the
// pointer is over the cup.
//
// Frame: shadow pass (depth from the light) -> HDR scene pass (MSAA, GGX
// materials, procedural image-based lighting, ray-marched steam) -> bloom
// (bright pass, separable blur at quarter res) -> composite (ACES tone map,
// gamma) into the canvas, which is transparent over the page background.

const canvas = document.querySelector('canvas');
const fallback = document.querySelector('p[hidden]');

import { shadowShader, litShader, steamShader, postShader } from './shaders.js';

// ---- geometry -------------------------------------------------------------

// Surface of revolution around Y from a (radius, height) profile.
function lathe(profile, segments = 64) {
  const pos = [], nrm = [], idx = [];
  const rows = profile.length;
  for (let i = 0; i < rows; i++) {
    const [r, y] = profile[i];
    const [r0, y0] = profile[Math.max(i - 1, 0)];
    const [r1, y1] = profile[Math.min(i + 1, rows - 1)];
    // Normal is perpendicular to the profile tangent, pointing outward.
    let tx = r1 - r0, ty = y1 - y0;
    const len = Math.hypot(tx, ty) || 1;
    tx /= len; ty /= len;
    for (let j = 0; j <= segments; j++) {
      const a = (j / segments) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
      pos.push(r * c, y, r * s);
      nrm.push(ty * c, -tx, ty * s);
    }
  }
  for (let i = 0; i < rows - 1; i++) {
    for (let j = 0; j < segments; j++) {
      const a = i * (segments + 1) + j, b = a + segments + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  return { pos, nrm, idx };
}

// Tube swept along a polyline in the XY plane (the handle). `tube` may be a
// function of position along the path (0..1) for a varying radius.
function sweep(path, tubeSpec, ring = 16) {
  const pos = [], nrm = [], idx = [];
  const tubeAt = typeof tubeSpec === 'function' ? tubeSpec : () => tubeSpec;
  for (let i = 0; i < path.length; i++) {
    const [px, py] = path[i];
    const tube = tubeAt(i / (path.length - 1));
    const [ax, ay] = path[Math.max(i - 1, 0)], [bx, by] = path[Math.min(i + 1, path.length - 1)];
    let tx = bx - ax, ty = by - ay;
    const len = Math.hypot(tx, ty) || 1;
    tx /= len; ty /= len;
    const nx = -ty, ny = tx; // in-plane normal; binormal is +Z
    for (let j = 0; j <= ring; j++) {
      const b = (j / ring) * Math.PI * 2, cb = Math.cos(b), sb = Math.sin(b);
      pos.push(px + nx * cb * tube, py + ny * cb * tube, sb * tube);
      nrm.push(nx * cb, ny * cb, sb);
    }
  }
  for (let i = 0; i < path.length - 1; i++) {
    for (let j = 0; j < ring; j++) {
      const a = i * (ring + 1) + j, b = a + ring + 1;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  return { pos, nrm, idx };
}

// Box for the steam volume: front faces only are drawn; the shader marches
// through the box from there.
function box(min, max) {
  const c = [[min[0], min[1], min[2]], [max[0], min[1], min[2]], [max[0], max[1], min[2]], [min[0], max[1], min[2]],
             [min[0], min[1], max[2]], [max[0], min[1], max[2]], [max[0], max[1], max[2]], [min[0], max[1], max[2]]];
  const faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5]];
  const pos = [], nrm = [], idx = [];
  for (const f of faces) {
    const b = pos.length / 3;
    for (const v of f) { pos.push(...c[v]); nrm.push(0, 1, 0); }
    idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  return { pos, nrm, idx };
}

// Catmull-Rom spline through 2D points, sampled evenly per segment.
function spline(points, per = 8) {
  const out = [];
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(i - 1, 0)], p1 = points[i], p2 = points[i + 1], p3 = points[Math.min(i + 2, points.length - 1)];
    for (let j = 0; j < per; j++) {
      const t = j / per, t2 = t * t, t3 = t2 * t;
      out.push([0, 1].map((k) => 0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
        (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)));
    }
  }
  out.push(points.at(-1));
  return out;
}

// Cup: a smooth bowl. Outside from the foot up to the rim, then the inside
// back down. The rim is a rounded lip, as glaze rounds a real one.
const outerWall = spline([
  [0.38, 0.0], [0.46, 0.03], [0.58, 0.13], [0.72, 0.36], [0.84, 0.7],
  [0.905, 1.02], [0.93, 1.3], [0.93, 1.355],
]);
const lip = [];
for (let i = 0; i <= 10; i++) {
  const a = (i / 10) * Math.PI;
  lip.push([0.9 + Math.cos(a) * 0.03, 1.355 + Math.sin(a) * 0.03]);
}
const innerWall = spline([
  [0.87, 1.355], [0.862, 1.28], [0.82, 0.95], [0.74, 0.62], [0.6, 0.36], [0.38, 0.22], [0.0, 0.2],
]);
const cupProfile = [[0.0, 0.0], ...outerWall, ...lip.slice(1, -1), ...innerWall];
function cupOuterRadius(y) {
  for (let i = 1; i < outerWall.length; i++) {
    const [r0, y0] = outerWall[i - 1], [r1, y1] = outerWall[i];
    if (y <= y1) return r0 + (r1 - r0) * ((y - y0) / (y1 - y0 || 1));
  }
  return outerWall.at(-1)[0];
}
// Outward normal of the cup wall at a point (x, y, z) on or near it.
function cupOuterNormal(x, y, z) {
  let i = 1;
  while (i < outerWall.length - 1 && outerWall[i][1] < y) i++;
  const [r0, y0] = outerWall[i - 1], [r1, y1] = outerWall[i];
  const [nr, ny] = norm([y1 - y0, -(r1 - r0), 0]);
  const a = Math.atan2(z, x);
  return [nr * Math.cos(a), ny, nr * Math.sin(a)];
}

// Saucer. Underside: a shallow recess in the centre, a foot ring, then a
// smooth curve up to the rim. Top: rolled rim, dish curving down, the seating
// well with its ridge. Splined in two halves so the rim stays crisp.
const saucerUnder = spline([
  [0.0, -0.05], [0.3, -0.05], [0.42, -0.07], [0.5, -0.1], [0.58, -0.09], [0.66, -0.05],
  [0.9, -0.02], [1.15, 0.03], [1.36, 0.11], [1.42, 0.16],
]);
const saucerTop = spline([
  [1.41, 0.19], [1.34, 0.18], [1.12, 0.11], [0.88, 0.06], [0.78, 0.07], [0.72, 0.08], [0.69, 0.04], [0.6, 0.02], [0.0, 0.02],
]);
const saucerProfile = [...saucerUnder, ...saucerTop];
const coffeeLevel = 1.18;
const coffeeProfile = [[0.85, coffeeLevel], [0.0, coffeeLevel]]; // right-to-left so the normal faces up

// Handle: one smooth cubic Bezier that leaves the wall just below the rings,
// rises a little, arcs over, and re-enters at mid-cup. Both ends sit inside
// the wall, below the coffee, so nothing shows inside the cup.
function handlePath() {
  const top = 0.98, bottom = 0.5, inset = 0.1;
  const p0 = [cupOuterRadius(top) - inset, top], p3 = [cupOuterRadius(bottom) - inset, bottom];
  const p1 = [p0[0] + 0.5, top + 0.24], p2 = [p3[0] + 0.68, bottom - 0.12];
  const path = [];
  for (let i = 0; i <= 48; i++) {
    const t = i / 48, u = 1 - t;
    path.push([0, 1].map((k) => u * u * u * p0[k] + 3 * u * u * t * p1[k] + 3 * u * t * t * p2[k] + t * t * t * p3[k]));
  }
  return path;
}

// Blend the handle's normals into the cup wall's over the root zone so the
// shading runs continuously across the joint instead of showing a seam.
function blendRoots(mesh, zone = 0.2) {
  const ring = 17, rows = mesh.pos.length / 3 / ring;
  for (let i = 0; i < rows; i++) {
    const t = i / (rows - 1), end = Math.min(t, 1 - t) / zone;
    if (end >= 1) continue;
    const w = Math.pow(1 - end, 2);
    for (let j = 0; j < ring; j++) {
      const k = (i * ring + j) * 3;
      const wall = cupOuterNormal(mesh.pos[k], mesh.pos[k + 1], mesh.pos[k + 2]);
      const n = norm([
        mesh.nrm[k] * (1 - w) + wall[0] * w,
        mesh.nrm[k + 1] * (1 - w) + wall[1] * w,
        mesh.nrm[k + 2] * (1 - w) + wall[2] * w,
      ]);
      mesh.nrm[k] = n[0]; mesh.nrm[k + 1] = n[1]; mesh.nrm[k + 2] = n[2];
    }
  }
  return mesh;
}

// ---- tiny matrix helpers (column-major, like WGSL) ------------------------

const mat = {
  identity: () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
  multiply(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  },
  perspective(fov, aspect, near, far) {
    const f = 1 / Math.tan(fov / 2), m = new Float32Array(16);
    m[0] = f / aspect; m[5] = f; m[10] = far / (near - far); m[11] = -1;
    m[14] = (near * far) / (near - far);
    return m;
  },
  ortho(half, near, far) {
    const m = new Float32Array(16);
    m[0] = 1 / half; m[5] = 1 / half; m[10] = -1 / (far - near); m[14] = -near / (far - near); m[15] = 1;
    return m;
  },
  lookAt(eye, target, up) {
    const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
    ]);
  },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// ---- setup ------------------------------------------------------------------

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  const device = await adapter?.requestDevice();
  if (!device) { showFallback(); return; }
  // Listeners, observers and the frame loop all end with this signal, so a
  // restart after a lost device doesn't double them up.
  const teardown = new AbortController();
  const { signal } = teardown;
  device.lost.then((info) => {
    if (info.reason === 'destroyed') return;
    teardown.abort();
    if (++restarts <= 3) start(); else showFallback();
  });

  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'premultiplied' });
  const HDR = 'rgba16float';

  const upload = (m) => {
    const v = [];
    for (let i = 0; i < m.pos.length; i += 3) v.push(...m.pos.slice(i, i + 3), ...m.nrm.slice(i, i + 3));
    const f = new Float32Array(v);
    m.vbuf = device.createBuffer({ size: f.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(m.vbuf, 0, f);
    const ix = new Uint32Array(m.idx);
    m.ibuf = device.createBuffer({ size: ix.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(m.ibuf, 0, ix);
    m.count = ix.length;
    return m;
  };
  const meshes = {
    cup: upload(lathe(cupProfile)),
    saucer: upload(lathe(saucerProfile)),
    coffee: upload(lathe(coffeeProfile, 48)),
    handle: upload(blendRoots(sweep(handlePath(), (t) => {
      // A modest flare toward each root; the blend into the wall is left to
      // the normals (a convex 'fillet' reads as a lump from inside the loop).
      const end = Math.min(t, 1 - t) / 0.14;
      return 0.085 * (1 + 0.25 * Math.pow(1 - Math.min(end, 1), 2));
    }))),
    steam: upload(box([-1.1, coffeeLevel + 0.02, -1.1], [1.1, coffeeLevel + 2.02, 1.1])),
  };

  // Instance table: 0 cup, 1 saucer, 2 coffee, 3 handle. Colours are linear
  // (the composite applies gamma).
  const INST_FLOATS = 24; // mat4 (16) + color (4) + params (4)
  const instData = new Float32Array(4 * INST_FLOATS);
  const instBuf = device.createBuffer({ size: instData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const setInstance = (i, color, params) => {
    instData.set(mat.identity(), i * INST_FLOATS);
    instData.set(color, i * INST_FLOATS + 16);
    instData.set(params, i * INST_FLOATS + 20);
  };
  const ceramic = [0.86, 0.86, 0.87, 1];
  setInstance(0, ceramic, [1, 0.2, 0, 0]);
  setInstance(1, [0.78, 0.78, 0.79, 1], [3, 0.22, 0, 0]);
  setInstance(2, [0.045, 0.02, 0.008, 1], [2, 0.12, 0, 0]);
  setInstance(3, ceramic, [4, 0.2, 0, 0]);
  device.queue.writeBuffer(instBuf, 0, instData);

  const sceneData = new Float32Array(16 + 4 + 4 + 4 + 16);
  const sceneBuf = device.createBuffer({ size: sceneData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  // ---- shadow map
  const SHADOW = 2048;
  const shadowTex = device.createTexture({ size: [SHADOW, SHADOW], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const shadowSamp = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });

  // ---- bind groups and pipelines
  const shadowLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
  ] });
  const sceneLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
    { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
  ] });
  const postLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
  ] });
  const shadowBind = device.createBindGroup({ layout: shadowLayout, entries: [
    { binding: 0, resource: { buffer: sceneBuf } },
    { binding: 1, resource: { buffer: instBuf } },
  ] });
  const sceneBind = device.createBindGroup({ layout: sceneLayout, entries: [
    { binding: 0, resource: { buffer: sceneBuf } },
    { binding: 1, resource: { buffer: instBuf } },
    { binding: 2, resource: shadowTex.createView() },
    { binding: 3, resource: shadowSamp },
  ] });

  const vertexLayout = [{ arrayStride: 24, attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
  ] }];
  const shadowPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [shadowLayout] }),
    vertex: { module: device.createShaderModule({ code: shadowShader }), entryPoint: 'vs', buffers: vertexLayout },
    primitive: { cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const scenePipeLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] });
  const litModule = device.createShaderModule({ code: litShader });
  const opaque = device.createRenderPipeline({
    layout: scenePipeLayout,
    vertex: { module: litModule, entryPoint: 'vs', buffers: vertexLayout },
    fragment: { module: litModule, entryPoint: 'fs', targets: [{ format: HDR }] },
    primitive: { cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    multisample: { count: 4 },
  });
  const steamModule = device.createShaderModule({ code: steamShader });
  const translucent = device.createRenderPipeline({
    layout: scenePipeLayout,
    vertex: { module: steamModule, entryPoint: 'vs', buffers: vertexLayout },
    fragment: { module: steamModule, entryPoint: 'fs', targets: [{ format: HDR, blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    } }] },
    primitive: { cullMode: 'back' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    multisample: { count: 4 },
  });
  const postModule = device.createShaderModule({ code: postShader });
  const postPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [postLayout] });
  const postPipe = (entry, target) => device.createRenderPipeline({
    layout: postPipeLayout,
    vertex: { module: postModule, entryPoint: 'vs' },
    fragment: { module: postModule, entryPoint: entry, targets: [{ format: target }] },
    primitive: { topology: 'triangle-list' },
  });
  const brightPipe = postPipe('bright', HDR), blurHPipe = postPipe('blurH', HDR), blurVPipe = postPipe('blurV', HDR);
  const compositePipe = postPipe('composite', format);
  const linearSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

  // ---- state ----------------------------------------------------------------

  const dark = matchMedia('(prefers-color-scheme: dark)');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let yaw = 0.6, pitch = 0.42, dragging = null, hover = false, steamTime = 0;

  // Frames are drawn on demand: continuously while the scene animates and is
  // on screen, otherwise only when something changes (orbit, resize, theme).
  let pending = 0, visible = true;
  const schedule = () => { if (!pending && !signal.aborted) pending = requestAnimationFrame(frame); };
  const orbit = (dx, dy) => {
    yaw += dx;
    pitch = Math.min(1.2, Math.max(-0.2, pitch + dy));
    schedule();
  };

  // The canvas covers only the middle of the page, so a drag may start anywhere.
  addEventListener('pointerdown', (e) => { dragging = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); }, { signal });
  addEventListener('pointermove', (e) => {
    if (!dragging) return;
    orbit((e.clientX - dragging.x) * 0.01, (e.clientY - dragging.y) * 0.01);
    dragging = { x: e.clientX, y: e.clientY };
  }, { signal });
  addEventListener('pointerup', () => { dragging = null; }, { signal });
  addEventListener('pointercancel', () => { dragging = null; }, { signal });
  canvas.addEventListener('pointerenter', () => { hover = true; }, { signal });
  canvas.addEventListener('pointerleave', () => { hover = false; }, { signal });
  canvas.addEventListener('keydown', (e) => {
    const step = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
    if (!step) return;
    e.preventDefault();
    orbit(...step);
  }, { signal });
  dark.addEventListener('change', schedule, { signal });
  reducedMotion.addEventListener('change', schedule, { signal });

  // The HDR/MSAA/ray-march cost scales with pixel count, and a struggling GPU
  // drags the whole system. Start from a moderate budget and shrink it while
  // the GPU takes too long over a frame, whatever the browser. The GPU's own
  // time is measured, not the gap between frames, because a browser also
  // spaces frames out for a background tab or a low-power mode.
  let pixelBudget = 1.6e6, slowFrames = 0, timing = false;

  // Render targets, rebuilt on resize.
  let rt = null, size = [0, 0];
  const resize = () => {
    // Cap the internal resolution at 2x DPR and the pixel budget.
    let dpr = Math.min(devicePixelRatio, 2);
    const px = canvas.clientWidth * canvas.clientHeight * dpr * dpr;
    if (px > pixelBudget) dpr *= Math.sqrt(pixelBudget / px);
    const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (w === size[0] && h === size[1] || !w || !h) return;
    size = [w, h]; canvas.width = w; canvas.height = h;
    if (rt) for (const t of Object.values(rt.tex)) t.destroy();
    const tex = {
      msaa: device.createTexture({ size, sampleCount: 4, format: HDR, usage: GPUTextureUsage.RENDER_ATTACHMENT }),
      depth: device.createTexture({ size, sampleCount: 4, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT }),
      hdr: device.createTexture({ size, format: HDR, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      bloomA: device.createTexture({ size: [w >> 2, h >> 2], format: HDR, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      bloomB: device.createTexture({ size: [w >> 2, h >> 2], format: HDR, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
    };
    const bind = (a, b) => device.createBindGroup({ layout: postLayout, entries: [
      { binding: 0, resource: linearSamp }, { binding: 1, resource: a.createView() }, { binding: 2, resource: b.createView() },
    ] });
    rt = { tex, bindBright: bind(tex.hdr, tex.hdr), bindBlurH: bind(tex.bloomA, tex.bloomA), bindBlurV: bind(tex.bloomB, tex.bloomB), bindComposite: bind(tex.hdr, tex.bloomA) };
  };
  const resizes = new ResizeObserver(schedule);
  resizes.observe(canvas);
  const sightings = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) schedule(); });
  sightings.observe(canvas);
  signal.addEventListener('abort', () => { resizes.disconnect(); sightings.disconnect(); cancelAnimationFrame(pending); });

  // Fixed key light, high and to the front-left; the shadow map looks along it.
  const lightDir = norm([0.45, 0.85, 0.5]);
  const lightViewProj = mat.multiply(mat.ortho(2.6, 0.5, 14), mat.lookAt(lightDir.map((c) => c * 7), [0, 0.5, 0], [0, 1, 0]));

  let last = performance.now();
  function frame(now) {
    pending = 0;
    const dt = Math.min((now - last) / 1000, 0.1); last = now;
    resize();
    if (!rt) { schedule(); return; }

    if (!dragging && !reducedMotion.matches) yaw += dt * 0.25;
    steamTime += dt * (reducedMotion.matches ? 0 : hover ? 2.2 : 1);

    // Camera. Pulled back far enough that the saucer stays in frame at the
    // steepest pitch; FOV fits the narrower dimension so portrait isn't cropped.
    const dist = 5.9, target = [0, 0.65, 0];
    const eye = [target[0] + Math.sin(yaw) * Math.cos(pitch) * dist, target[1] + Math.sin(pitch) * dist, target[2] + Math.cos(yaw) * Math.cos(pitch) * dist];
    const aspect = size[0] / size[1];
    // Sized like the flat page: the scene spans ~40% of the page's shorter
    // dimension. The canvas is a 70vmin square (style.css), just large enough
    // to hold the steam at any angle, so its pixels go to the cup and not to
    // empty page. A wider FOV at the same distance keeps the same perspective.
    const fov = 2 * Math.atan(Math.tan(0.3) * 1.68 / Math.min(aspect, 1));
    const viewProj = mat.multiply(mat.perspective(fov, aspect, 0.1, 50), mat.lookAt(eye, target, [0, 1, 0]));
    sceneData.set(viewProj, 0);
    sceneData.set(eye, 16); sceneData[19] = dark.matches ? 0.55 : 1.0;
    sceneData.set(lightDir, 20); sceneData[23] = steamTime;
    // Steam is condensed water, seen by scattering: whitish on a dark page,
    // a cool light grey on a light one.
    sceneData.set(dark.matches ? [0.95, 0.93, 0.9, 0.6] : [0.8, 0.82, 0.86, 0.22], 24);
    sceneData.set(lightViewProj, 28);
    device.queue.writeBuffer(sceneBuf, 0, sceneData);

    const enc = device.createCommandEncoder();
    const draw = (pass, m, first = 0) => { pass.setVertexBuffer(0, m.vbuf); pass.setIndexBuffer(m.ibuf, 'uint32'); pass.drawIndexed(m.count, 1, 0, 0, first); };
    const drawOpaque = (pass) => { draw(pass, meshes.cup, 0); draw(pass, meshes.saucer, 1); draw(pass, meshes.coffee, 2); draw(pass, meshes.handle, 3); };

    // 1. Shadow map.
    {
      const pass = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: shadowTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      pass.setPipeline(shadowPipe); pass.setBindGroup(0, shadowBind); drawOpaque(pass); pass.end();
    }
    // 2. Scene into HDR (transparent where nothing is drawn).
    {
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: rt.tex.msaa.createView(), resolveTarget: rt.tex.hdr.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'discard' }],
        depthStencilAttachment: { view: rt.tex.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      });
      pass.setBindGroup(0, sceneBind);
      pass.setPipeline(opaque); drawOpaque(pass);
      pass.setPipeline(translucent); draw(pass, meshes.steam);
      pass.end();
    }
    // 3. Bloom: bright pass at quarter res, then a separable blur.
    const post = (pipe, bindGroup, target) => {
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
      pass.setPipeline(pipe); pass.setBindGroup(0, bindGroup); pass.draw(3); pass.end();
    };
    post(brightPipe, rt.bindBright, rt.tex.bloomA);
    post(blurHPipe, rt.bindBlurH, rt.tex.bloomB);
    post(blurVPipe, rt.bindBlurV, rt.tex.bloomA);
    // 4. Tone map and composite to the canvas.
    post(compositePipe, rt.bindComposite, ctx.getCurrentTexture());
    device.queue.submit([enc.finish()]);
    if (!timing) {
      timing = true;
      const submitted = performance.now();
      device.queue.onSubmittedWorkDone().then(() => {
        timing = false;
        slowFrames = performance.now() - submitted > 28 ? slowFrames + 1 : Math.max(0, slowFrames - 1);
        if (slowFrames > 12 && pixelBudget > 4e5) { pixelBudget *= 0.7; slowFrames = 0; schedule(); }
      }, () => {});
    }
    if (visible && !reducedMotion.matches) schedule();
  }
  schedule();
}

// A lost device (sleep/wake, driver reset) gets a few fresh starts before the
// page gives up and offers the flat version.
let restarts = 0;
const showFallback = () => { canvas.hidden = true; fallback.hidden = false; };
const start = () => main().catch(showFallback);
start();
