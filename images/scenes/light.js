// A small path tracer for the pictures of both books. scenes.js gives the shapes, materials, lights and the camera in GLSL.
const VERTEX = `#version 300 es
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0, 1); }`;
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D sumMap, t1, t2, t3, t4; uniform vec2 size; uniform int frame; out vec4 result;
const float PI = 3.14159265;
float hash(vec2 p) { p = fract(p * vec2(.1031, .1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
float noise(vec2 x) { vec2 i = floor(x), f = fract(x); f = f * f * (3. - 2. * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float hash(vec3 p) { p = fract(p * .3183 + .1); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3. - 2. * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z); }
vec3 wobble(vec3 p) { return vec3(noise(p), noise(p + 17.3), noise(p + 41.7)) - .5; }
vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }
vec3 rgb(int h) { return linear(vec3(float((h >> 16) & 255), float((h >> 8) & 255), float(h & 255)) / 255.); }
uint seed;
float random() { seed = seed * 747796405u + 2891336453u; uint word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u; return float((word >> 22u) ^ word) / 4294967296.; }
mat2 turned(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }
// distances
float box(vec3 p, vec3 b, float r) { vec3 q = abs(p) - b + r; return length(max(q, 0.)) + min(max(q.x, max(q.y, q.z)), 0.) - r; }
float rect(vec2 p, vec2 b, float r) { vec2 q = abs(p) - b + r; return length(max(q, 0.)) + min(max(q.x, q.y), 0.) - r; }
float slab(float flat_, float z, float h, float r) { vec2 w = vec2(flat_ + r, abs(z) - h + r); return length(max(w, 0.)) + min(max(w.x, w.y), 0.) - r; } // a flat shape with a thickness and a round edge
float blend(float a, float b, float k) { float h = max(k - abs(a - b), 0.) / k; return min(a, b) - h * h * k * .25; }
void near(inout vec2 best, float d, float m) { if (d < best.x) best = vec2(d, m); }
struct Surface { vec3 colour; float metal, rough, shine; vec3 glow; };
Surface matt(vec3 c) { return Surface(c, 0., .9, .02, vec3(0)); }
Surface satin(vec3 c, float rough, float shine) { return Surface(c, 0., rough, shine, vec3(0)); }
Surface metal(vec3 c, float rough) { return Surface(c, 1., rough, .04, vec3(0)); }
Surface lamp(vec3 c) { return Surface(vec3(.02), 0., .5, .03, c); }
struct Light { vec3 at, u, v, power; };
`;
const BODY = `
void axes(vec3 n, out vec3 a, out vec3 b) { a = normalize(abs(n.y) < .99 ? cross(n, vec3(0, 1, 0)) : cross(n, vec3(1, 0, 0))); b = cross(n, a); }
vec3 diffuse(vec3 n) { vec3 a, b; axes(n, a, b); float r = sqrt(random()), f = 2. * PI * random(); return normalize(a * r * cos(f) + b * r * sin(f) + n * sqrt(max(0., 1. - r * r))); }
vec3 facet(vec3 n, float rough) { vec3 a, b; axes(n, a, b); float u = random(), f = 2. * PI * random(), c = sqrt((1. - u) / (1. + (rough * rough - 1.) * u)), s = sqrt(max(0., 1. - c * c)); return normalize(a * s * cos(f) + b * s * sin(f) + n * c); }
float march(vec3 from, vec3 to, float limit, out float material) {
  float t = NEAR * 2.; material = 0.;
  for (int i = 0; i < STEPS; i++) {
    vec2 hit = map(from + to * t); float d = hit.x; if (d < NEAR * (1. + t * .12)) { material = hit.y; return t; }
    t += d * PACE; if (t > limit) break;
  }
  return -1.;
}
vec3 normalAt(vec3 p) { vec2 e = vec2(1., -1.) * FINE; return normalize(e.xyy * map(p + e.xyy).x + e.yyx * map(p + e.yyx).x + e.yxy * map(p + e.yxy).x + e.xxx * map(p + e.xxx).x); }
// 1 when nothing stands between a point and a lamp
float open(vec3 from, vec3 to, float limit) { float m; return march(from, to, limit, m) < 0. ? 1. : 0.; }
vec3 trace(vec3 from, vec3 to) {
  vec3 light = vec3(0), weight = vec3(1); bool mirror = true;
  for (int bounce = 0; bounce < BOUNCES; bounce++) {
    float material, t = march(from, to, FAR, material);
    if (t < 0.) {
      vec3 seen = sky(to, mirror);
      if (mirror) for (int i = 0; i < LIGHTS; i++) { Light L = lightAt(i); vec3 n = normalize(cross(L.u, L.v)); float d = dot(to, n); if (abs(d) < 1e-4) continue; float k = dot(L.at - from, n) / d; vec3 q = from + to * k - L.at; if (k > 0. && abs(dot(q, L.u)) < dot(L.u, L.u) && abs(dot(q, L.v)) < dot(L.v, L.v)) seen = min(L.power, vec3(SHINE)); }
      light += weight * seen; break;
    }
    vec3 p = from + to * t, flat_ = normalAt(p); if (dot(flat_, to) > 0.) flat_ = -flat_;
    vec3 n = flat_; Surface s = surfaceAt(material, p, n); if (dot(n, to) > -.02) n = flat_;
    light += weight * s.glow;
    float facing = clamp(-dot(n, to), 0., 1.), fresnel = s.shine + (1. - s.shine) * pow(1. - facing, 5.) * (1. - s.rough * .75); from = p + flat_ * NEAR * 4.;
    bool leaf = random() < s.metal;
    if (leaf || random() < fresnel) {
      vec3 r = reflect(to, facet(n, s.rough * s.rough)); float under = dot(r, flat_); if (under <= 0.) r -= 2. * under * flat_;
      if (leaf) weight *= mix(s.colour, vec3(1), pow(1. - facing, 5.)); to = r; mirror = true;
    } else {
      for (int i = 0; i < LIGHTS; i++) {
        Light L = lightAt(i); vec3 q = L.at + L.u * (random() * 2. - 1.) + L.v * (random() * 2. - 1.), d = q - from, c = cross(L.u, L.v); float far2 = dot(d, d), far = sqrt(far2), area = 4. * length(c); d /= far; vec3 ln = normalize(c);
        float in_ = dot(n, d), out_ = abs(dot(d, ln)); if (in_ > 0. && dot(flat_, d) > 0.) light += weight * s.colour / PI * L.power * in_ * out_ * area / far2 * open(from, d, far);
      }
      weight *= s.colour; to = diffuse(n); if (dot(to, flat_) <= 0.) to = reflect(to, flat_); mirror = false;
    }
    if (bounce > 1) { float keep = max(weight.r, max(weight.g, weight.b)); if (random() > keep) break; weight /= keep; }
  }
  return light;
}
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy); seed = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + uint(frame) * 26699u | 1u; for (int i = 0; i < 4; i++) random();
  vec4 sum = vec4(0);
  for (int i = 0; i < 2; i++) {
    vec2 at = (gl_FragCoord.xy + (vec2(random(), random()) + vec2(random(), random()) - 1.) * .72) / size * 2. - 1.; at.x *= size.x / size.y; vec3 from, to; camera(at, from, to);
    vec3 c = trace(from, to); if (any(isnan(c)) || any(isinf(c))) c = vec3(0); float top = max(c.r, max(c.g, c.b)); sum += vec4(top > CLIP ? c * CLIP / top : c, 1.);
  }
  result = sum + texelFetch(sumMap, pixel, 0);
}`;
// Film: keeps the colour of paint, and only bends the brightest parts.
const DEVELOP = `#version 300 es
precision highp float; uniform sampler2D sumMap; uniform float exposure, curve; out vec4 result;
vec3 film(vec3 c, float amount) { vec3 f = clamp((c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14), 0., 1.); vec3 soft = 1. - exp(-c * 1.35); return pow(mix(clamp(mix(c, soft, .5), 0., 1.), f, amount), vec3(1. / 2.2)); }
void main() { vec4 s = texelFetch(sumMap, ivec2(gl_FragCoord.xy), 0); vec2 g = fract(gl_FragCoord.xy * vec2(.1031, .1030)); g += dot(g, g.yx + 33.33); float grain = fract((g.x + g.y) * g.x) - .5; result = vec4(film(s.rgb / max(s.a, 1.) * exposure, curve) + grain * .010, 1.); }`;

const canvas = document.createElement('canvas'), gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false });
document.body.append(canvas); gl.getExtension('EXT_color_buffer_float'); gl.bindVertexArray(gl.createVertexArray());
function program(fragment) {
  if (gl.isContextLost()) throw new Error('the graphics processor stopped: close other programs that use it, then draw this picture again');
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) { const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { const log = gl.getShaderInfoLog(s), n = +(log.match(/0:(\d+)/) ?? [])[1]; throw new Error(log + '\n' + source.split('\n').slice(n - 3, n + 2).join('\n')); } gl.attachShader(p, s); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); gl.useProgram(p); return p;
}
async function texture(unit, url) {
  const image = new Image(); image.src = url; await image.decode(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D);
}
const SCENES = {};
const DEFAULTS = { CROPS: '1.', CROPX: '0.', CROPY: '0.', NEAR: '.0005', FINE: '.0006', STEPS: '150', PACE: '.95', FAR: '30.', BOUNCES: '5', CLIP: '6.', SHINE: '9.' };
async function render({ scene, w, h, frames, textures = {}, exposure, set = {} }) {
  const S = SCENES[scene], consts = { ...DEFAULTS, ...S.consts, ...set }; canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h);
  const head = HEAD + Object.entries(consts).map(([k, v]) => `const ${k === 'STEPS' || k === 'BOUNCES' || String(v).startsWith('0x') ? 'int' : 'float'} ${k} = ${v};`).join('\n') + '\n';
  const p = program(head + S.code + BODY); for (const [unit, url] of Object.entries(textures)) await texture(+unit, url);
  const sums = [0, 1].map(() => { const t = gl.createTexture(), f = gl.createFramebuffer(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, w, h); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); return { t, f }; });
  gl.useProgram(p); const u = (n) => gl.getUniformLocation(p, n); gl.uniform1i(u('sumMap'), 0); for (let i = 1; i < 5; i++) gl.uniform1i(u('t' + i), i); gl.uniform2f(u('size'), w, h); gl.activeTexture(gl.TEXTURE0);
  // Large pictures are drawn in tiles, so that one call to the graphics processor stays short.
  const tiles = Math.max(1, Math.ceil((w * h) / 700000)), px = new Float32Array(4); gl.enable(gl.SCISSOR_TEST);
  for (let i = 0; i < frames; i++) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, sums[1 - (i % 2)].f); gl.bindTexture(gl.TEXTURE_2D, sums[i % 2].t); gl.uniform1i(u('frame'), i + 1);
    for (let k = 0; k < tiles; k++) { const y0 = Math.round((h * k) / tiles), y1 = Math.round((h * (k + 1)) / tiles); gl.scissor(0, y0, w, y1 - y0); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.flush(); }
    if (i % 4 === 3) { gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, px); await new Promise((next) => setTimeout(next)); }
  }
  gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, sums[frames % 2].t); const q = program(DEVELOP); gl.uniform1i(gl.getUniformLocation(q, 'sumMap'), 0); gl.uniform1f(gl.getUniformLocation(q, 'exposure'), exposure); gl.uniform1f(gl.getUniformLocation(q, 'curve'), S.curve); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.finish();
  return canvas.toDataURL('image/png');
}
