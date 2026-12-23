// WGSL for the coffee cup renderer (see cup.js for the frame layout).

const common = /* wgsl */ `
struct Scene {
  viewProj: mat4x4f,
  eye: vec3f,
  envScale: f32,      // brightness of the environment (room) lighting
  light: vec3f,       // key light direction (world)
  time: f32,
  steam: vec4f,       // rgb tint, w strength
  lightViewProj: mat4x4f,
};
struct Instance {
  model: mat4x4f,
  color: vec4f,
  params: vec4f,      // x: material (1 cup, 2 coffee, 3 saucer, 4 handle); y: roughness
};
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
// Cheap value noise, used by the crema, the glaze and the steam.
fn hash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn noise(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2f(1, 0)), u.x), mix(hash(i + vec2f(0, 1)), hash(i + vec2f(1, 1)), u.x), u.y);
}
fn hash3(p: vec3f) -> f32 { return fract(sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453); }
fn noise3(p: vec3f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash3(i), hash3(i + vec3f(1, 0, 0)), u.x), mix(hash3(i + vec3f(0, 1, 0)), hash3(i + vec3f(1, 1, 0)), u.x), u.y),
    mix(mix(hash3(i + vec3f(0, 0, 1)), hash3(i + vec3f(1, 0, 1)), u.x), mix(hash3(i + vec3f(0, 1, 1)), hash3(i + vec3f(1, 1, 1)), u.x), u.y),
    u.z);
}
`;

// Depth-only pass from the light, for the shadow map.
export const shadowShader = common + /* wgsl */ `
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) id: u32) -> @builtin(position) vec4f {
  return scene.lightViewProj * instances[id].model * vec4f(p, 1);
}`;

export const litShader = common + /* wgsl */ `
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSamp: sampler_comparison;

fn hash2(p: vec2f) -> vec2f { return vec2f(hash(p), hash(p + vec2f(19.3, 7.7))); }
// Distance to the nearest of a jittered grid of points: packed-cell texture.
fn cells(p: vec2f) -> f32 {
  let cell = floor(p);
  let f = fract(p);
  var best = 2.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let n = vec2f(f32(x), f32(y));
      best = min(best, length(n + hash2(cell + n) - f));
    }
  }
  return best;
}

// ---- environment (a neutral studio: bright soft ceiling, two window-like
// area lights, darker floor). Radiance for reflections; a blurred version
// for diffuse irradiance.
const WIN1 = vec3f(-0.55, 0.45, 0.7);
const WIN2 = vec3f(0.75, 0.35, -0.55);
fn envRadiance(d: vec3f) -> vec3f {
  let sky = mix(vec3f(0.22, 0.23, 0.26), vec3f(0.85, 0.87, 0.92), smoothstep(-0.3, 0.7, d.y));
  let floor_ = vec3f(0.12, 0.11, 0.1);
  var c = mix(floor_, sky, smoothstep(-0.6, -0.1, d.y));
  c += vec3f(1.0, 0.98, 0.95) * pow(max(dot(d, normalize(WIN1)), 0.0), 48.0) * 2.4;
  c += vec3f(0.95, 0.97, 1.0) * pow(max(dot(d, normalize(WIN2)), 0.0), 64.0) * 1.4;
  return c * scene.envScale;
}
fn envDiffuse(n: vec3f) -> vec3f {
  let sky = mix(vec3f(0.22, 0.23, 0.26), vec3f(0.85, 0.87, 0.92), smoothstep(-0.6, 0.9, n.y));
  var c = mix(vec3f(0.12, 0.11, 0.1), sky, smoothstep(-0.9, 0.1, n.y));
  c += vec3f(1.0, 0.98, 0.95) * pow(max(dot(n, normalize(WIN1)), 0.0), 2.0) * 0.28;
  c += vec3f(0.95, 0.97, 1.0) * pow(max(dot(n, normalize(WIN2)), 0.0), 2.0) * 0.14;
  return c * scene.envScale;
}

// ---- GGX / Smith / Schlick
fn D_ggx(nh: f32, a: f32) -> f32 {
  let a2 = a * a;
  let d = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (3.14159 * d * d);
}
fn G_smith(nv: f32, nl: f32, a: f32) -> f32 {
  let k = a * 0.5;
  return (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
}
fn fresnel(f0: vec3f, vh: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - vh, 5.0); }
fn fresnelRough(f0: vec3f, nv: f32, rough: f32) -> vec3f {
  return f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
}

// Shadow with 3x3 percentage-closer filtering.
fn shadowAt(world: vec3f, nl: f32) -> f32 {
  let lp = scene.lightViewProj * vec4f(world, 1);
  let uv = vec2f(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 1.0; }
  let bias = 0.0025 + 0.004 * (1.0 - nl);
  let texel = 1.0 / 2048.0;
  var s = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      s += textureSampleCompareLevel(shadowTex, shadowSamp, uv + vec2f(f32(x), f32(y)) * texel, lp.z - bias);
    }
  }
  return s / 9.0;
}

struct Out {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) localPos: vec3f,
  @location(3) @interpolate(flat) id: u32,
};

@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f,
              @builtin(instance_index) id: u32) -> Out {
  let inst = instances[id];
  let world = inst.model * vec4f(p, 1);
  var o: Out;
  o.pos = scene.viewProj * world;
  o.worldPos = world.xyz;
  o.normal = normalize((inst.model * vec4f(n, 0)).xyz);
  o.localPos = p;
  o.id = id;
  return o;
}

@fragment fn fs(i: Out) -> @location(0) vec4f {
  let inst = instances[i.id];
  var base = inst.color.rgb;
  var rough = inst.params.y;
  let material = inst.params.x;
  let r = length(i.localPos.xz);
  let e = fwidth(i.localPos.y); // derivative must be taken in uniform control flow
  var n = normalize(i.normal);
  let v = normalize(scene.eye - i.worldPos);
  var ao = 1.0;

  if (material > 1.5 && material < 2.5) {
    // Black coffee with crema. The body is dark and glossy with a faint,
    // streaked film of crema; foam collects in a band at the wall and in a
    // patch or two bulging in from it, rendered as packed micro-foam cells.
    let q = i.localPos.xz;
    let angle = atan2(q.y, q.x);
    let wall = 0.85;
    let hazelnut = vec3f(0.6, 0.38, 0.19);
    let amber = vec3f(0.36, 0.19, 0.07);
    let warp = vec2f(noise(q * 3.0 + 7.0), noise(q * 3.0 + 19.0)) - 0.5;
    let qs = vec2f(q.x, q.y * 2.4) + warp * 2.2;
    let swirl = noise(qs * 3.0) * 0.55 + noise(qs * 7.0 + 3.0) * 0.3 + noise(q * 14.0 + warp * 4.0) * 0.15;
    let d = cells(q * 170.0);
    let d2 = cells(q * 60.0 + 3.0);
    let cellTone = 0.9 + 0.28 * (1.0 - smoothstep(0.12, 0.5, d)) - 0.22 * smoothstep(0.45, 0.72, d)
                 + 0.1 * (1.0 - smoothstep(0.15, 0.45, d2));
    var foamCol = mix(amber, hazelnut, smoothstep(0.32, 0.7, swirl) * 0.8 + 0.1) * cellTone;
    let fleck = smoothstep(0.76, 0.86, noise(q * 55.0 + warp * 5.0)) * 0.5 + smoothstep(0.8, 0.9, noise(q * 110.0 + 11.0)) * 0.5;
    foamCol = mix(foamCol, amber * 0.65, fleck * 0.55);
    let bandW = 0.02 + noise(vec2f(angle * 3.0, 2.3)) * 0.05;
    let band = smoothstep(wall - bandW - 0.015, wall - bandW + 0.015, r);
    let blob = noise(q * 2.6 + 5.0) + (noise(q * 24.0) - 0.5) * 0.12;
    let blobs = smoothstep(0.69, 0.73, blob) * smoothstep(0.5, 0.72, r);
    let foam = clamp(band + blobs, 0.0, 1.0);
    // The film is faint; colours above were tuned in gamma space, so square.
    let film = smoothstep(0.35, 0.8, swirl) * 0.16 + 0.03;
    let body = mix(base, amber * amber * 1.1, film);
    base = mix(body, foamCol * foamCol, foam); // foam colours were tuned in gamma space
    rough = mix(0.12, 0.6, foam);
    // Liquid surface: a meniscus climbing the wall, and slow, faint ripples.
    let radial = normalize(vec3f(q.x, 0.0, q.y));
    let meniscus = smoothstep(0.76, wall, r) * 0.9;
    let ripple = (sin(r * 38.0 - scene.time * 0.9) * 0.6 + sin(q.x * 21.0 + q.y * 17.0 - scene.time * 0.7) * 0.4) * 0.012 * (1.0 - foam);
    n = normalize(n + radial * (meniscus + ripple) + vec3f(0.0, 0.0, 0.0));
  } else {
    // Glazed ceramic. A very subtle orange-peel undulation in the glaze and
    // a faint variation in the body colour; nothing you'd notice directly.
    let p = i.localPos * 22.0;
    let eps = 0.05;
    let n0 = noise3(p);
    let g = vec3f(noise3(p + vec3f(eps, 0, 0)) - n0, noise3(p + vec3f(0, eps, 0)) - n0, noise3(p + vec3f(0, 0, eps)) - n0);
    n = normalize(n + (g - n * dot(g, n)) * 0.05);
    base *= 0.992 + 0.016 * noise3(i.localPos * 5.0 + 3.0);
    if (material < 1.5) {
      // Two dark rings around the outside of the cup, like the artwork.
      let y = i.localPos.y;
      let ring1 = smoothstep(1.05 - e, 1.05 + e, y) - smoothstep(1.085 - e, 1.085 + e, y);
      let ring2 = smoothstep(1.13 - e, 1.13 + e, y) - smoothstep(1.165 - e, 1.165 + e, y);
      let outside = step(0.0, dot(normalize(i.normal.xz), normalize(i.localPos.xz)));
      base = mix(base, vec3f(0.02, 0.02, 0.025), clamp(ring1 + ring2, 0.0, 1.0) * outside);
      // Crevice darkening where the foot meets the saucer well.
      ao = 1.0 - 0.45 * exp(-i.localPos.y * 9.0);
    } else if (material > 2.5 && material < 3.5) {
      // Saucer: darker under the cup and inside the well ridge.
      ao = 1.0 - 0.5 * smoothstep(0.8, 0.5, r) * step(0.0, n.y);
    }
  }

  // ---- lighting: key light with shadow, plus the environment.
  let l = normalize(scene.light);
  let nv = max(dot(n, v), 1e-3);
  let nl = max(dot(n, l), 0.0);
  let h = normalize(l + v);
  let nh = max(dot(n, h), 0.0);
  let vh = max(dot(v, h), 0.0);
  let f0 = vec3f(0.04);
  let a = max(rough * rough, 0.002);
  let shadow = shadowAt(i.worldPos, nl);
  let keyRadiance = vec3f(1.0, 0.97, 0.92) * 2.6 * nl * shadow;
  let specKey = D_ggx(nh, a) * G_smith(nv, nl, a) * fresnel(f0, vh) / (4.0 * nv * max(nl, 1e-3) + 1e-4);
  let kd = 1.0 - fresnel(f0, vh);
  var color = (kd * base / 3.14159 + specKey) * keyRadiance;
  // Image-based: diffuse irradiance and a roughness-blurred reflection.
  let refl = reflect(-v, n);
  let fr = fresnelRough(f0, nv, rough);
  let specEnv = mix(envRadiance(refl), envDiffuse(refl), smoothstep(0.05, 0.7, rough));
  color += (1.0 - fr) * base * envDiffuse(n) * ao + fr * specEnv * ao;
  return vec4f(color, 1.0);
}`;

// Steam: a ray-marched volume above the cup. The density field is a rising,
// drifting plume envelope shaped by ridged noise, which gives the thin,
// curling sheets real vapour shows; Beer-Lambert absorption accumulates it
// through depth. Drawn as the front faces of a box; each fragment marches a
// ray through it.
export const steamShader = common + /* wgsl */ `
// Ridged noise: thin bright sheets where the noise crosses its midpoint.
// Octaves are rotated so value noise's grid alignment doesn't show as
// horizontal layering in the plume.
const ROT = mat3x3f(vec3f(0.36, 0.48, -0.8), vec3f(-0.8, 0.6, 0.0), vec3f(0.48, 0.64, 0.6));
fn ridged(p: vec3f) -> f32 {
  let a = 1.0 - abs(2.0 * noise3(ROT * p) - 1.0);
  let b = 1.0 - abs(2.0 * noise3(ROT * ROT * p * 2.1 + 3.7) - 1.0);
  let c = 1.0 - abs(2.0 * noise3(ROT * p * 4.3 + 9.1) - 1.0);
  return (a + b * 0.45 + c * 0.15) / 1.6;
}

const BASE: f32 = 1.2;    // just above the coffee
const HEIGHT: f32 = 2.0;

fn density(p: vec3f) -> f32 {
  let hn = (p.y - BASE) / HEIGHT;
  if (hn < 0.0 || hn > 1.0) { return 0.0; }
  let time = scene.time;
  // Plume envelope: a soft column whose axis wanders and leans with height,
  // widening as it rises; density fades in above the surface and decays.
  let axis = vec2f(sin(time * 0.08) * 0.12 + hn * sin(time * 0.13) * 0.35,
                   cos(time * 0.07) * 0.12 + hn * cos(time * 0.11) * 0.3);
  let d = length(p.xz - axis);
  // Faint and broad right at the surface (vapour has not condensed yet),
  // building over the first fifth of the height, then decaying.
  let rad = 0.3 + hn * 0.35;
  let env = exp(-(d * d) / (rad * rad) * 2.2) * smoothstep(0.0, 0.22, hn) * exp(-2.0 * hn) * (1.0 - smoothstep(0.45, 0.85, hn));
  if (env < 0.003) { return 0.0; }
  // Structure: ridged noise in coordinates that rise with time, domain-warped
  // by slower noise so the sheets fold; the warp grows with height as the
  // plume goes from laminar to turbulent.
  let q = vec3f(p.x, p.y - time * 0.24, p.z) * 2.2;
  let warp = vec3f(noise3(q * 0.5 + time * 0.07), noise3(q * 0.5 + 9.0), noise3(q * 0.5 + 17.0 - time * 0.06)) - 0.5;
  let qq = q + warp * (1.0 + hn * 2.8);
  let f = ridged(qq);
  return env * smoothstep(0.58, 0.95, f) * 2.4;
}

struct Out {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
};

@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f) -> Out {
  var o: Out;
  o.world = p;
  o.pos = scene.viewProj * vec4f(p, 1);
  return o;
}

@fragment fn fs(i: Out) -> @location(0) vec4f {
  let ro = scene.eye;
  let rd = normalize(i.world - ro);
  // Slab intersection with the steam box.
  let bmin = vec3f(-1.1, BASE, -1.1);
  let bmax = vec3f(1.1, BASE + HEIGHT, 1.1);
  let inv = 1.0 / rd;
  let t1 = (bmin - ro) * inv;
  let t2 = (bmax - ro) * inv;
  let tn = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
  let tf = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
  if (tf <= max(tn, 0.0)) { discard; }
  // The cup hides everything beyond the point where the ray meets its wall
  // below the rim: from below, that is the near wall; from above, the ray
  // enters through the opening and is stopped by the far wall.
  // Slightly larger than the cup so grazing rays at the lip are caught too.
  let RIM = 1.4;
  var tBlock = 1e9;
  {
    let qa = rd.x * rd.x + rd.z * rd.z;
    let qb = 2.0 * (ro.x * rd.x + ro.z * rd.z);
    let qc = ro.x * ro.x + ro.z * ro.z - 0.95 * 0.95;
    let disc = qb * qb - 4.0 * qa * qc;
    if (disc > 0.0 && qa > 1e-6) {
      let sq = sqrt(disc);
      let ta = (-qb - sq) / (2.0 * qa);
      let tb = (-qb + sq) / (2.0 * qa);
      let ya = ro.y + rd.y * ta;
      let yb = ro.y + rd.y * tb;
      if (ta > 0.0 && ya > -0.1 && ya < RIM) { tBlock = ta; }
      else if (tb > 0.0 && yb > -0.1 && yb < RIM) { tBlock = tb; }
    }
  }
  // Key light for self-shadowing; a backlight behind the plume for the
  // bright, forward-scattered edges of backlit vapour.
  let L = normalize(scene.light);
  let back = normalize(vec3f(-rd.x, 0.35, -rd.z));
  let cosBack = dot(rd, back);
  let g = 0.55;
  let hg = (1.0 - g * g) / (4.0 * 3.14159 * pow(1.0 + g * g - 2.0 * g * cosBack, 1.5));
  // Looking straight down the plume integrates its whole height; the real
  // thing is thin sheets, not a solid column, so thin it for vertical views.
  let viewThin = 1.0 - 0.7 * rd.y * rd.y;
  let steps = 28.0;
  let ds = (tf - max(tn, 0.0)) / steps;
  // Jitter the start per pixel to trade banding for fine grain.
  var t = max(tn, 0.0) + ds * fract(sin(dot(i.pos.xy, vec2f(12.9898, 78.233))) * 43758.5453);
  var trans = 1.0;
  var lum = 0.0;
  for (var k = 0; k < 28; k++) {
    if (t > tBlock) { break; }
    let p = ro + rd * t;
    let dens = density(p) * viewThin;
    if (dens > 0.002) {
      let a = 1.0 - exp(-dens * ds * 5.0);
      // Self-shadowing: a short march toward the key light.
      var occ = 0.0;
      for (var j = 1; j <= 2; j++) { occ += density(p + L * (0.18 * f32(j))); }
      let shadow = exp(-occ * 0.8);
      // Ambient fill + shadowed key + forward-scattered backlight, which
      // brightens the thin edges most.
      let thin = 1.0 - min(dens * 0.6, 1.0);
      let shade = 0.5 + 0.7 * shadow + hg * 3.0 * thin;
      lum += trans * a * shade;
      trans *= 1.0 - a;
      if (trans < 0.03) { break; }
    }
    t += ds;
  }
  // Coverage follows the lit brightness, so only the bright sheets show;
  // thick, shadowed vapour does not turn into a grey cloud on a light page.
  // Keep the steam under the bloom threshold: its glow must not smear
  // across the rim into the foreground.
  lum = min(lum, 1.0);
  let alpha = (1.0 - trans) * scene.steam.w * clamp(lum * 1.4, 0.0, 1.0);
  let tint = scene.steam.xyz * (0.6 + 0.4 * scene.envScale);
  return vec4f(tint * lum * scene.steam.w, alpha); // premultiplied
}`;

// Full-screen passes: bright-pass downsample, separable blur, composite.
export const postShader = /* wgsl */ `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;

struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> Out {
  let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: Out;
  o.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(xy.x, 1.0 - xy.y);
  return o;
}

// Bright pass: keep what is over ~1.0 (HDR), sampled at reduced resolution.
@fragment fn bright(i: Out) -> @location(0) vec4f {
  let c = textureSample(texA, samp, i.uv);
  let lum = dot(c.rgb, vec3f(0.2126, 0.7152, 0.0722));
  let k = smoothstep(1.3, 2.4, lum);
  return vec4f(c.rgb * k, 1.0);
}

fn blur(uv: vec2f, dir: vec2f) -> vec4f {
  let w = array<f32, 5>(0.227, 0.194, 0.121, 0.054, 0.016);
  let texel = dir / vec2f(textureDimensions(texA));
  var c = textureSample(texA, samp, uv).rgb * w[0];
  for (var k = 1; k < 5; k++) {
    c += textureSample(texA, samp, uv + texel * f32(k) * 1.5).rgb * w[k];
    c += textureSample(texA, samp, uv - texel * f32(k) * 1.5).rgb * w[k];
  }
  return vec4f(c, 1.0);
}
@fragment fn blurH(i: Out) -> @location(0) vec4f { return blur(i.uv, vec2f(1.0, 0.0)); }
@fragment fn blurV(i: Out) -> @location(0) vec4f { return blur(i.uv, vec2f(0.0, 1.0)); }

// ACES (Narkowicz fit), then gamma. Alpha carries through so the page
// background shows behind the scene.
fn aces(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
@fragment fn composite(i: Out) -> @location(0) vec4f {
  let scene = textureSample(texA, samp, i.uv);
  let bloom = textureSample(texB, samp, i.uv).rgb;
  // Bloom adds only a little coverage of its own, so it glows on a dark
  // page without smearing a grey halo onto a light one.
  let a = clamp(scene.a + dot(bloom, vec3f(0.33)) * 0.12, 0.0, 1.0);
  let rgb = aces(scene.rgb + bloom * 0.35);
  return vec4f(pow(rgb, vec3f(1.0 / 2.2)) * a, a); // premultiplied
}`;
