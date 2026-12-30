// The things in the pictures of both books, as distance functions in GLSL. light.js draws them.
// t1 to t4 are the prints: the words on the machine, on the keys, around the knob, and the covers.

/* The camera of every scene. CROPS, CROPX and CROPY cut a part out of the same picture. */
const GROUNDED = `
void cameraAt(vec2 at, vec3 from_, vec3 target, float zoom, out vec3 from, out vec3 to) { at = at * CROPS + vec2(CROPX, CROPY); vec3 f = normalize(target - from_), r = normalize(cross(f, vec3(0, 1, 0))), u = cross(r, f); from = from_; to = normalize(f * zoom + r * at.x + u * at.y); }
`;

/* The machine. t1: print on the top, t2: screen, t3: words of the keys (nine in a row), t4: distance map of the letters on the front. */
const MACHINE = `
const vec2 PLAN = vec2(1.75, 1.30); const float CORNER = .36;
float plan(vec2 p, float grow) { return rect(p, PLAN + grow, CORNER + grow); }
const vec3 KNOB1 = vec3(1.12, 0., -.66), KNOB2 = vec3(1.12, 0., .16); const vec2 KEYAT = vec2(-.98, .86), SCREEN = vec2(-.50, -.28), SCREENSIZE = vec2(.98, .74);
vec2 knob(vec3 p, float turn_) {
  float a = atan(p.z, p.x), r = length(p.xz); if (r > .5 || p.y > .5) return vec2(max(r - .36, p.y - .34), 0.);
  float side = r - .245 + .0045 * cos(a * 46.) * smoothstep(.02, .06, p.y) * smoothstep(.235, .20, p.y); vec2 b = vec2(slab(side, p.y - .135, .115, .018) * .8, 30.);
  near(b, slab(r - .272, p.y - .022, .022, .008), 31.); vec2 q = turned(turn_) * p.xz; near(b, max(length(vec2(max(abs(q.y + .155) - .06, 0.), q.x)) - .014, abs(p.y - .249) - .0035), 32.); return b;
}
// The upper shell: y = 0 is its lower edge, y = TOP its face.
vec2 topShell(vec3 p, float low, float top) {
  vec2 b = vec2(slab(plan(p.xz, 0.), p.y - (top + low) * .5, (top - low) * .5, .065), 1.);
  float glass = rect(p.xz - SCREEN, SCREENSIZE, .09); b.x = max(b.x, -max(glass, top - .016 - p.y)); near(b, max(glass + .012, abs(p.y - top + .035) - .026), 2.);
  float well = rect(p.xz - KEYAT, vec2(.36, .27), .09); b.x = max(b.x, -max(well - .022, top - .06 - p.y)); near(b, slab(rect(p.xz - KEYAT, vec2(.36, .27), .085), p.y - top - .035, .085, .035), 3.);
  // small round holes of the speaker
  vec2 s = p.xz - vec2(.10, .86); vec2 c = clamp(floor(s / .085 + .5), vec2(-5., -2.), vec2(5., 2.)); float holes = length(s - c * .085) - .020; b.x = max(b.x, -max(holes, top - .05 - p.y));
  vec2 k = knob(p - KNOB1 - vec3(0, top, 0), .62); near(b, k.x, k.y); k = knob(p - KNOB2 - vec3(0, top, 0), -.85); near(b, k.x, k.y); return b;
}
Surface ink(Surface s, float a, vec3 c) { s.colour = mix(s.colour, c, a); return s; }
Surface plastic(vec3 c, vec3 p, inout vec3 n) { n = normalize(n + wobble(p * 130.) * .022); return satin(c, .42, .04); }
vec3 screenAt(vec2 p) { vec2 uv = (p - SCREEN) / SCREENSIZE * .5 + .5; return linear(textureLod(t2, uv, 0.).rgb); }
Surface shellSurface(float m, vec3 p, inout vec3 n, float top) {
  if (m < 1.5) { Surface s = plastic(rgb(BODYC), p, n); if (n.y > .9 && p.y > top - .02) { vec2 uv = p.xz / PLAN * .5 + .5; s = ink(s, 1. - textureLod(t1, uv, 0.).r, rgb(0x1b1c20)); } return s; }
  if (m < 2.5) { vec3 g = screenAt(p.xz); return Surface(vec3(.006), 0., .06, .045, n.y > .9 ? g * SCREENPOWER : vec3(0)); }
  if (m < 3.5) { Surface s = plastic(rgb(ACCENT), p, n); vec2 uv = (p.xz - KEYAT) / vec2(.72, .54) + .5; if (n.y > .8) s = ink(s, textureLod(t3, vec2((clamp(uv.x, .02, .98) + 7.) / 9., uv.y * .75 + .14), 0.).r, rgb(0xfffdf8)); return s; }
  if (m < 30.5) { n = normalize(n + wobble(p * 90.) * .03); return satin(vec3(.026, .027, .030), .34, .045); } if (m < 31.5) return satin(vec3(.02), .5, .04); return matt(rgb(ACCENT));
}
// A key with a word: half size .27.
float key(vec3 p) { float t = 1. - .10 * clamp(p.y / .16, 0., 1.); float d = slab(rect(p.xz / t, vec2(.262), .075) * t, p.y - .085, .085, .035); return max(d, -(length(p - vec3(0, 1.62, 0)) - 1.462)) * .92; }
Surface keySurface(float id, vec3 p, inout vec3 n, vec3 paint, vec3 letter) { n = normalize(n + wobble(p * 130. + id) * .02); Surface s = satin(paint, .40, .04); if (n.y > .7) { vec2 uv = p.xz / .524 + .5; s = ink(s, textureLod(t3, vec2((clamp(uv.x, .02, .98) + id) / 9., uv.y), 0.).r, letter); } return s; }
`;

/* The cover of volume 1: the machine is closed, a line of words runs through it and gives «آزاد». */
SCENES.device = { curve: 0.4, consts: { PACE: '.88', STEPS: '150', BOUNCES: '6', FAR: '60.', CLIP: '6.', NEAR: '.0006', FINE: '.0008', BODYC: '0xf4f2ec', ACCENT: '0xff5a1f', GROUND: '0xff6a2b', SCREENPOWER: '1.15', CAM_X: '-6.2', CAM_Y: '8.4', CAM_Z: '10.5', AIM_X: '.0', AIM_Y: '-.75', AIM_Z: '0.', ZOOM: '4.05' }, code: GROUNDED + MACHINE + `
const int LIGHTS = 2;
Light lightAt(int i) { if (i == 0) return Light(vec3(-5.2, 9.5, -3.6), vec3(1.5, .2, -1.3), vec3(1.0, 1.0, 1.3), vec3(23., 22., 20.)); return Light(vec3(8., 4., 7.), vec3(1.4, 0., -1.6), vec3(0., 1.8, 0.), vec3(1.6, 1.6, 1.7)); }
vec3 sky(vec3 d, bool mirror) { vec3 c = mix(vec3(.55, .52, .50), vec3(.86, .90, .98), smoothstep(-.2, .9, d.y)); if (mirror) c *= .62 + .8 * smoothstep(.35, .95, d.y); return c; }
void camera(vec2 at, out vec3 from, out vec3 to) { vec3 aim = vec3(AIM_X, AIM_Y, AIM_Z); cameraAt(at, vec3(CAM_X, CAM_Y, CAM_Z) + aim, aim, ZOOM, from, to); }
const float TOP = .84;
float letters(vec2 p) { vec2 uv = vec2(p.x / 2. + .5, .5 - p.y / .6); if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) return -.2; return (textureLod(t4, uv, 0.).r - .5) * 64. / 500.; }
vec2 map(vec3 p) {
  vec2 best = vec2(p.y, 0.);
  // belt with words, from the right to the left
  float belt = box(p - vec3(0., .055, -.10), vec3(9., .055, .40), .02); near(best, belt, 20.);
  if (p.y < .6 && abs(p.z + .10) < .6) { float c = p.x > 0. ? max(floor((p.x - 2.36) / .66 + .5), 0.) : -1.; float x = p.x > 0. ? 2.36 + c * .66 : -2.72; vec3 q = p - vec3(x, .112, -.10); near(best, key(q), 40. + (p.x > 0. ? c : 7.)); near(best, max(.30 - abs(abs(p.x) - 2.), .02) + 9., 0.); }
  float bound = box(p - vec3(0., .55, 0.), vec3(1.8, .62, 1.35), .3); if (bound > .3) { near(best, bound - .05, 1.); return best; }
  vec2 b = vec2(slab(plan(p.xz, -.03), p.y - .20, .13, .03), 5.); near(b, slab(plan(p.xz, 0.), p.y - .235, .155, .03), 4.); // lower part
  vec2 t = topShell(p, .405, TOP); near(b, t.x, t.y);
  float slot = box(p - vec3(0., .19, -.10), vec3(2.4, .20, .46), .05); b.x = max(b.x, -slot); // opening for the belt
  // letters pressed into the front, and two lamps
  if (p.z > 1.) { float l = letters(vec2(p.x + .55, p.y - .60)); b.x = max(b.x, -max(-l, 1.288 - p.z)); near(b, length((p - vec3(1.18, .60, 1.30)) * vec3(1., 1., 1.8)) - .036, 6.); near(b, length((p - vec3(1.32, .60, 1.29)) * vec3(1., 1., 1.8)) - .036, 7.); }
  if (p.x < -1.6) { vec2 s = vec2(p.z - .72, p.y - .60); vec2 c = vec2(clamp(floor(s.x / .10 + .5), -3., 3.), 0.); float vent = rect(s - c * .10, vec2(.022, .11), .022); b.x = max(b.x, -max(vent, -(p.x + 1.70))); }
  near(best, b.x, b.y); return best;
}
Surface surfaceAt(float m, vec3 p, inout vec3 n) {
  if (m < .5) return matt(rgb(GROUND));
  if (m > 39.5) { float id = m - 40.; bool last = id > 6.5; float c = id; float x = last ? -2.72 : 2.36 + c * .66; vec3 q = p - vec3(x, .112, -.10); return keySurface(last ? 6. : id < 5.5 ? 5. - id : 7., q, n, last ? rgb(ACCENT) : vec3(.90, .885, .85), last ? vec3(1.) : vec3(.02)); }
  if (m > 19.5 && m < 20.5) { float line = smoothstep(.012, .004, abs(fract(p.x / .165) - .5) * .165); n = normalize(n + wobble(p * 60.) * .05); return satin(vec3(.030, .031, .036) * (1. + 1.6 * line), .55, .04); }
  if (m < 1.5 && n.z > .4 && p.z > 1.2 && letters(vec2(p.x + .55, p.y - .60)) > -.004) return satin(vec3(.018), .5, .04);
  if (m > 3.5 && m < 4.5) return plastic(rgb(BODYC) * .97, p, n); if (m > 4.5 && m < 5.5) return satin(vec3(.05), .6, .03);
  if (m > 5.5 && m < 6.5) return lamp(rgb(ACCENT) * 2.2); if (m > 6.5 && m < 7.5) return satin(vec3(.35, .34, .32), .25, .05);
  return shellSurface(m, p, n, TOP);
}` };

/* The cover of volume 2: the same machine, taken apart. It takes in «آزاد» and gives the next word, «بشیم». ONLY shows one layer. */
SCENES.apart = { curve: 0.4, consts: { PACE: '.80', STEPS: '190', BOUNCES: '6', FAR: '80.', CLIP: '4.', NEAR: '.0007', FINE: '.0009', BODYC: '0xf4f2ec', ACCENT: '0xff5a1f', GROUND: '0x1d1f24', SCREENPOWER: '1.15', CAM_X: '-8.6', CAM_Y: '7.6', CAM_Z: '10.6', AIM_X: '0.', AIM_Y: '3.2', AIM_Z: '0.', ZOOM: '3.6', RISE: '1.02', ONLY: '-1.', BELT: '0.', BELTY: ".50", FIRST: "3.02", LEAVES: '-1.', OUTX: '-2.72' }, code: GROUNDED + MACHINE + `
const int LIGHTS = 3;
Light lightAt(int i) { if (i == 0) return Light(vec3(-7.2, 11.5, 3.6), vec3(1.2, .2, 1.3), vec3(1.0, 1.4, -.9), vec3(24., 23.5, 22.)); if (i == 1) return Light(vec3(8., 6., -5.), vec3(1.2, 0., 1.4), vec3(0., 2.6, 0.), vec3(7., 7.6, 9.)); return Light(vec3(3., 3., 11.), vec3(2.2, 0., 0.), vec3(0., 2.2, 0.), vec3(1.5, 1.5, 1.6)); }
vec3 sky(vec3 d, bool mirror) { vec3 c = mix(vec3(.10, .105, .12), vec3(.34, .36, .42), smoothstep(-.2, .9, d.y)); if (mirror) c += vec3(1.0, .98, .92) * smoothstep(.72, .96, dot(d, normalize(vec3(-.5, .75, .35)))); return c; }
void camera(vec2 at, out vec3 from, out vec3 to) { vec3 aim = vec3(AIM_X, AIM_Y, AIM_Z); cameraAt(at, vec3(CAM_X, CAM_Y, CAM_Z) + aim, aim, ZOOM, from, to); }
const float TOP = .435;
float board(vec3 p, float grow, float h) { return slab(plan(p.xz, grow), p.y - h * .5, h * .5, .015); }
float posts(vec3 p) { vec2 q = abs(p.xz) - vec2(1.52, 1.07); return length(q); }
vec2 part(vec3 p, float k) { // p.y = 0 is the lower face of the part
  vec2 b = vec2(9., 0.);
  if (k > 6.5) { b = topShell(p, 0., TOP); return b; }
  if (k < .5) { // lower shell, open, with a battery
    float outer = slab(plan(p.xz, 0.), p.y - .20, .20, .06), inner = max(plan(p.xz, -.09), .10 - p.y); b = vec2(max(outer, -inner), 4.); near(b, box(p - vec3(-.45, .22, .10), vec3(.88, .10, .62), .05), 50.); near(b, box(p - vec3(1.05, .20, -.35), vec3(.28, .08, .42), .02), 51.); near(b, max(length(p.xz - vec2(1.05, .62)) - .22, abs(p.y - .20) - .10), 52.); return b;
  }
  float hole = .075 - posts(p); b = vec2(max(board(p, -.10, .075), hole), k == 4. ? 60. : 61.); near(b, max(max(posts(p) - .105, .072 - posts(p)), abs(p.y - .037) - .043), 62.);
  float y = p.y - .075;
  if (k < 1.5) { // tokenizer: the keys
    vec2 c = clamp(floor(p.xz / vec2(.60, .60) + .5), vec2(-2., -1.), vec2(2., 1.)); vec3 q = vec3(p.x - c.x * .60, y, p.z - c.y * .60); near(b, key(q * 1.02), 200. + (c.x + 2.) + (c.y + 1.) * 5.);
  } else if (k < 2.5) { // embedding: many small columns with different heights
    vec2 c = clamp(floor(p.xz / .155 + .5), vec2(-9., -6.), vec2(9., 6.)); vec2 q = p.xz - c * .155; float h = .05 + .30 * pow(hash(c + 2.3), 2.2); near(b, min(box(vec3(q.x, y - h * .5, q.y), vec3(.055, h * .5, .055), .012), .09), 100. + step(.86, hash(c + 7.7)) + 2. * step(.955, hash(c + 1.7)));
  } else if (k < 3.5) { // KV cache: memory in rows
    float c = clamp(floor(p.x / .34 + .5), -4., 4.); vec3 q = vec3(p.x - c * .34, y, p.z); near(b, box(q - vec3(0., .20, 0.), vec3(.022, .20, .95), .008), 61.); float z = clamp(floor(q.z / .44 + .5), -2., 2.); near(b, box(q - vec3(.045, .22, z * .44), vec3(.026, .13, .18), .01), c == 1. ? 81. : 80.); near(b, box(q - vec3(0., .03, 0.), vec3(.05, .035, .98), .01), 82.);
  } else if (k < 4.5) { // attention: three coils that are connected
    for (int i = 0; i < 3; i++) { vec2 at = i == 0 ? vec2(-1.02, -.30) : i == 1 ? vec2(0., .42) : vec2(1.02, -.30); vec3 q = p - vec3(at.x, .075, at.y); float r = length(q.xz); near(b, slab(r - .40, q.y - .03, .03, .01), 83.); float ringy = length(vec2(abs(r - .255) - .075 - .0, q.y - .15)) ; vec2 w = vec2(r - .255, q.y - .16); near(b, (rect(w, vec2(.105, .095), .035) + .006 * sin(q.y * 170.)) * .8, i == 1 ? 85. : 84.); near(b, slab(r - .10, q.y - .16, .16, .02), 83.); }
    float l1 = abs(rect(p.xz - vec2(0., .06), vec2(1.02, .36), .2)) - .014; near(b, max(l1, abs(p.y - .080) - .006), 86.);
  } else if (k < 5.5) { // FFN: a block with cooling fins
    near(b, box(p - vec3(0., .115, 0.), vec3(1.42, .045, .93), .015), 87.); float c = clamp(floor(p.x / .135 + .5), -10., 10.); near(b, box(vec3(p.x - c * .135, p.y - .33, p.z), vec3(.020, .20, .93), .010), 87.);
  } else { // probabilities: bars
    for (int i = 0; i < 4; i++) { float h = i == 0 ? .20 : i == 1 ? .15 : i == 2 ? .05 : .60; near(b, box(p - vec3(-.02 + .0, .075 + .07, -.66 + float(i) * .44), vec3(1.30, .07, .15), .02), 88.); float len = 1.30 * h / .60; near(b, box(p - vec3(1.28 - len, .075 + .155, -.66 + float(i) * .44), vec3(len, .05, .11), .025), i == 1 ? 90. : 89.); }
  }
  return b;
}
vec2 map(vec3 p) {
  if (ONLY > -.5) { vec2 best = vec2(p.y + .02, 0.); float bound = box(p - vec3(0., .35, 0.), vec3(1.85, .45, 1.4), .1); if (bound > .3) return vec2(min(best.x, bound - .08), 0.); vec2 b = part(p, ONLY); near(best, b.x, b.y + ONLY * 1000.); return best; }
  vec2 best = vec2(blend(p.y + .9, 13. - dot(p.xz, vec2(.63, -.777)), 11.), 0.); if (BELT > .5) { // the line of words runs through the opened machine: the text so far on the right
    float belt = box(p - vec3(0., BELTY, -.10), vec3(16., .055, .40), .02); near(best, belt, 12020.);
    if (abs(p.y - BELTY - .15) < .5 && abs(p.z + .10) < .7 && (p.x > 1.7 || (LEAVES > -.5 && p.x < -1.7))) { bool right = p.x > 0.; float c = right ? clamp(floor((p.x - FIRST) / .66 + .5), 0., 6.) : 0.; vec3 q = p - vec3(right ? FIRST + c * .66 : OUTX, BELTY + .057, -.10); near(best, key(q), 12040. + (right ? c : 20.)); }
  }
  float bound = box(p - vec3(0., RISE * 3.7, 0.), vec3(1.85, RISE * 3.7 + .75, 1.4), .1); if (bound > .4) { if (bound - .1 < best.x) return vec2(bound - .1, 0.); return best; }
  float k = clamp(floor(p.y / RISE), 0., 7.);

  for (float i = 0.; i < 1.5; i++) { float q = k + i * (fract(p.y / RISE) > .5 ? 1. : -1.); if (q < 0. || q > 7.) continue; vec3 w = vec3(p.x, p.y - q * RISE, p.z); vec2 b = part(w, q); near(best, b.x, b.y + q * 1000.); }
  float gone = min(abs(p.y - (k - 1.) * RISE), abs(p.y - (k + 2.) * RISE)); best.x = min(best.x, max(gone - .75, .06));
  float line = max(posts(p) - .010, max(-p.y + .3, p.y - RISE * 7.1)); near(best, line, 1.5 + 9000.); return best;
}
Surface surfaceAt(float m, vec3 p, inout vec3 n) {
  if (m > 12039.) { float c = m - 12040.; bool left = c > 19.5; vec3 q = p - vec3(left ? OUTX : FIRST + c * .66, BELTY + .057, -.10); bool hot = left || c < .5; return keySurface(left ? LEAVES : c < 6.5 ? 6. - c : 7., q, n, hot ? rgb(ACCENT) : vec3(.90, .885, .85), hot ? vec3(1.) : vec3(.02)); }
  if (m > 12000.) { float line = smoothstep(.012, .004, abs(fract(p.x / .165) - .5) * .165); n = normalize(n + wobble(p * 60.) * .05); return satin(vec3(.075, .077, .086) * (1. + 1.2 * line), .55, .04); }
  if (m > 9000.) return metal(vec3(.62, .62, .64), .3);
  float k = floor(m / 1000. + .0001); m -= k * 1000.; vec3 q = vec3(p.x, p.y - (ONLY > -.5 ? 0. : k * RISE), p.z);
  if (m > 199.5) { float id = mod(m - 200., 5.), row = floor((m - 200.) / 5.); vec3 w = vec3(q.x - (id - 2.) * .60, q.y - .075, q.z - (row - 1.) * .60); float word = 4. - id + (2. - row); bool hot = word > 5.5; return keySurface(word, w * 1.02, n, hot ? rgb(ACCENT) : vec3(.88, .87, .84), hot ? vec3(1) : vec3(.02)); }
  if (k > 6.5) return shellSurface(m, q, n, TOP); if (m < .5) return satin(rgb(GROUND), .6, .03);
  if (m < 4.5) return plastic(rgb(BODYC) * .96, p, n); if (m < 50.5) return satin(rgb(ACCENT), .35, .04); if (m < 51.5) return satin(vec3(.03), .4, .04); if (m < 52.5) return metal(vec3(.78, .78, .80), .3);
  if (m < 61.5) { float t = smoothstep(.012, .006, abs(fract(q.x / .11 + floor(q.z / .4) * .37) - .5) * .11) * step(.45, noise(floor(vec2(q.x / .11, q.z / .4)) + k)); vec3 c = mix(rgb(PCB), rgb(PCB) * 1.9, t * .5); return satin(c, .38, .045); }
  if (m < 62.5) return metal(vec3(.95, .70, .34), .28);
  if (m < 80.5) return satin(vec3(.028, .029, .033), .35, .045); if (m < 81.5) return satin(rgb(ACCENT), .35, .04); if (m < 82.5) return satin(vec3(.05), .5, .04); if (m < 83.5) return satin(vec3(.06, .062, .07), .4, .045); if (m < 84.5) return metal(vec3(.86, .46, .24), .30); if (m < 85.5) return satin(rgb(ACCENT), .38, .04); if (m < 86.5) return metal(vec3(.95, .70, .34), .28);
  if (m < 87.5) { n = normalize(n + wobble(q * vec3(8., 160., 160.)) * .05); return metal(vec3(.80, .81, .84), .30); }
  if (m < 88.5) return satin(vec3(.07, .072, .08), .4, .04); if (m < 89.5) return satin(vec3(.70, .71, .74), .35, .04); if (m < 90.5) return lamp(rgb(ACCENT) * 1.3);
  if (m < 100.5) return metal(vec3(.80, .81, .84), .3); if (m < 101.5) return satin(vec3(.84, .83, .80), .4, .04); return satin(rgb(ACCENT), .38, .04);
}` };
SCENES.apart.consts.PCB = '0x23262d';

/* First page of a part: a knob that points at the number of the part. t1: the numbers on the plate. */
SCENES.dial = { curve: 0.4, consts: { PACE: '.8', STEPS: '150', BOUNCES: '6', FAR: '60.', CLIP: '6.', NEAR: '.0006', FINE: '.0008', PLATE: '0xf4f2ec', ACCENT: '0xff5a1f', INKC: '0x1b1c20', KNOB: '0.', AT: '0.', CAM_X: '-2.2', CAM_Y: '9.', CAM_Z: '6.2', AIM_X: '0.', AIM_Y: '0.', AIM_Z: '0.', ZOOM: '3.' }, code: GROUNDED + `
const int LIGHTS = 2;
Light lightAt(int i) { if (i == 0) return Light(vec3(-5.2, 7.5, -4.6), vec3(1.2, .2, -1.1), vec3(.9, .9, 1.1), vec3(30., 29., 26.5)); return Light(vec3(8., 4., 7.), vec3(1.4, 0., -1.6), vec3(0., 1.8, 0.), vec3(1.4, 1.4, 1.5)); }
vec3 sky(vec3 d, bool mirror) { vec3 c = mix(vec3(.50, .48, .47), vec3(.78, .82, .90), smoothstep(-.2, .9, d.y)); if (mirror) c *= .55 + .9 * smoothstep(.35, .95, d.y); return c; }
void camera(vec2 at, out vec3 from, out vec3 to) { vec3 aim = vec3(AIM_X, AIM_Y, AIM_Z); cameraAt(at, vec3(CAM_X, CAM_Y, CAM_Z) + aim, aim, ZOOM, from, to); }
vec2 map(vec3 p) {
  vec2 best = vec2(p.y, 0.); if (p.y > 1.2) return vec2(p.y - 1.0, 0.); float a = atan(p.z, p.x), r = length(p.xz);
  float side = r - 1.02 + .018 * cos(a * 60.) * smoothstep(.10, .20, p.y) * smoothstep(.88, .78, p.y); near(best, slab(side, p.y - .50, .42, .05) * .8, 1.); near(best, slab(r - 1.13, p.y - .07, .07, .02), 2.); near(best, slab(r - .80, p.y - .92, .035, .015), 4.);
  vec2 q = turned(AT) * p.xz; near(best, max(rect(q - vec2(0., -.58), vec2(.045, .26), .045), abs(p.y - .955) - .012), 3.); return best;
}
Surface surfaceAt(float m, vec3 p, inout vec3 n) {
  if (m < .5) { n = normalize(n + wobble(p * 70.) * .02); vec3 c = rgb(PLATE); if (max(abs(p.x), abs(p.z)) < 3.) { vec4 k = textureLod(t1, p.xz / 6. + .5, 0.); c = mix(c, rgb(INKC), k.r); c = mix(c, rgb(ACCENT), k.g * (1. - k.r)); } return satin(c, .5, .035); }
  if (m < 1.5) { n = normalize(n + wobble(p * 60.) * .03); return satin(KNOB > .5 ? vec3(.86, .84, .80) : vec3(.026, .027, .030), .34, .045); } if (m < 2.5) return satin(vec3(.02), .5, .04); if (m < 3.5) return matt(rgb(ACCENT)); n = normalize(n + wobble(vec3(length(p.xz) * 90., 0., 0.)) * .05); return satin(KNOB > .5 ? vec3(.90, .885, .85) : vec3(.040, .041, .046), .30, .05);
}` };

/* First page of a chapter: a key with the number of the chapter. t1: the number. */
SCENES.cap = { curve: 0.4, consts: { PACE: '.85', STEPS: '130', BOUNCES: '6', FAR: '60.', CLIP: '6.', NEAR: '.0006', FINE: '.0008', GROUND: '0xff6a2b', KEYC: '0xf4f2ec', INKC: '0x1b1c20', BASEC: '0x2d2e31', CAM_X: '-8.4', CAM_Y: '8.8', CAM_Z: '8.6', AIM_X: '0.', AIM_Y: '.3', AIM_Z: '0.', ZOOM: '6.' }, code: GROUNDED + `
const int LIGHTS = 2;
Light lightAt(int i) { if (i == 0) return Light(vec3(-5.2, 9.5, -3.6), vec3(1.5, .2, -1.3), vec3(1.0, 1.0, 1.3), vec3(23., 22., 20.)); return Light(vec3(8., 4., 7.), vec3(1.4, 0., -1.6), vec3(0., 1.8, 0.), vec3(1.6, 1.6, 1.7)); }
vec3 sky(vec3 d, bool mirror) { vec3 c = mix(vec3(.55, .52, .50), vec3(.86, .90, .98), smoothstep(-.2, .9, d.y)); if (mirror) c *= .62 + .8 * smoothstep(.35, .95, d.y); return c; }
void camera(vec2 at, out vec3 from, out vec3 to) { vec3 aim = vec3(AIM_X, AIM_Y, AIM_Z); cameraAt(at, vec3(CAM_X, CAM_Y, CAM_Z) + aim, aim, ZOOM, from, to); }
vec2 map(vec3 p) { vec2 best = vec2(p.y, 0.); if (p.y > 1.3) return vec2(p.y - 1.1, 0.); near(best, slab(rect(p.xz, vec2(1.22), .30), p.y - .17, .17, .05), 1.); float t = 1. - .09 * clamp((p.y - .3) / .6, 0., 1.); float d = slab(rect(p.xz / t, vec2(1.02), .24) * t, p.y - .62, .34, .13); d = max(d, -(length(p - vec3(0., 7.35, 0.)) - 6.46)); near(best, d * .92, 2.); return best; }
Surface surfaceAt(float m, vec3 p, inout vec3 n) {
  if (m < .5) return matt(rgb(GROUND)); n = normalize(n + wobble(p * 60.) * .02); if (m < 1.5) return satin(rgb(BASEC), .4, .045);
  vec3 c = rgb(KEYC); if (n.y > .7) { vec2 uv = p.xz / 2.04 + .5; c = mix(c, rgb(INKC), textureLod(t1, uv, 0.).r); } return satin(c, .40, .04);
}` };

/* A printed book, 17 x 24 cm (one unit is 10 cm). t1: cover, t2: spine. The spine is on the right, as in a Persian book. */
const BOOK = `
const float W = BOOKW, H = 2.40, BOARD = .036;
vec2 book(vec3 p, float T) { // distance and material: 2 cover, 3 pages. The book stands on y = 0, its front looks to +z.
  vec3 q = p - vec3(0, H * .5, 0); float far_ = box(q, vec3(W * .5 + .08, H * .5 + .02, T * .5 + .08), .02); if (far_ > .25) return vec2(far_, 2.);
  float side = abs(q.z), round_ = 1. - min(1., (q.z * q.z) / (T * T * .25));
  float board = box(vec3(q.x, q.y, side - T * .5 + BOARD * .5), vec3(W * .5, H * .5, BOARD * .5), .011);
  float groove = length(vec2(q.x - (W * .5 - .115), side - T * .5 - .004)) - .021; board = -blend(-board, groove, .025);
  float spine = box(vec3(q.x - (W * .5 - BOARD * .5) - .05 * T * round_, q.y, q.z), vec3(BOARD * .55, H * .5, T * .5 - .003), .016);
  float cover = blend(board, spine, .018), hollow = .035 * T * round_;
  float pages = box(vec3(q.x - hollow, q.y, q.z), vec3(W * .5 - .032 - hollow, H * .5 - .030, T * .5 - BOARD + .004), .003);
  return cover < pages ? vec2(cover, 2.) : vec2(pages, 3.);
}
Surface bookSurface(float m, vec3 q, vec3 side, inout vec3 n, float T) {
  if (m > 2.5) { float sheets = abs(side.y) > .7 ? noise(vec3(q.z * 230., q.x * .7, 3.)) : noise(vec3(q.z * 230., q.y * .7, q.x * .7)) * .6 + noise(vec3(q.z * 80., q.y * 1.3, 1.)) * .4; return Surface(vec3(.90, .86, .77) * (.72 + .34 * sheets), 0., .95, .02, vec3(0)); }
  vec2 uv = vec2(clamp(q.x / W + .5, .003, .997), clamp(1. - q.y / H, .003, .997)); vec3 c = textureLod(t1, uv, 0.).rgb;
  if (side.x > .45 && q.x > W * .5 - .05) c = textureLod(t2, vec2(q.y / H, .5 - q.z / T), 0.).rgb; else if (side.z < -.5) c = textureLod(t1, vec2(.012, .985), 0.).rgb;
  n = normalize(n + wobble(q * 110.) * .016); return satin(linear(c), PRINT, .032);
}`;

/* One book on a ground of one colour. */
SCENES.book = { curve: 0.35, consts: { BOOKW: '1.813', PACE: '.92', STEPS: '140', BOUNCES: '6', FAR: '60.', CLIP: '6.', NEAR: '.0005', FINE: '.0007', GROUND: '0xffffff', THICK: '.22', TURN: '-.42', PRINT: '.38', KEY: '1.', FILL: '1.', LAMPX: '-4.6', CAM_X: '0.', CAM_Y: '1.15', CAM_Z: '11.', AIM_X: '0.', AIM_Y: '1.16', AIM_Z: '0.', ZOOM: '6.6' }, code: GROUNDED + BOOK + `
const int LIGHTS = 2;
Light lightAt(int i) { if (i == 0) return Light(vec3(LAMPX, 6.4, 4.6), vec3(.95, 0., .85), vec3(-.55, 1.0, .55), vec3(25., 24., 22.) * KEY); return Light(vec3(-LAMPX * 1.3, 3.2, 5.), vec3(1.4, 0., 1.4), vec3(0., 1.8, 0.), vec3(2.2, 2.3, 2.6) * FILL); }
vec3 sky(vec3 d, bool mirror) { return mix(vec3(.50, .51, .54), vec3(.84, .88, .96), smoothstep(-.3, .9, d.y)) * FILL; }
void camera(vec2 at, out vec3 from, out vec3 to) { vec3 aim = vec3(AIM_X, AIM_Y, AIM_Z); cameraAt(at, vec3(CAM_X, CAM_Y, CAM_Z) + aim, aim, ZOOM, from, to); }
vec3 toBook(vec3 p) { p.xz = turned(TURN) * p.xz; return p - vec3(0, .004, 0); }
vec2 map(vec3 p) { vec2 best = vec2(blend(p.y, p.z + 5.5, 5.), 0.); if (p.y > 2.9) return vec2(min(best.x, p.y - 2.6), 0.); vec2 b = book(toBook(p), THICK); near(best, b.x, b.y); return best; }
Surface surfaceAt(float m, vec3 p, inout vec3 n) { if (m < 1.) { n = normalize(n + wobble(p * 70.) * .02); return matt(rgb(GROUND)); } vec3 q = toBook(p); return bookSurface(m, q, toBook(p + n) - q, n, THICK); }` };
