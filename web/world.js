// The 3D world: a sleigh on Qwen's music roll. Plain WebGL2, without a library.
// It only shows the song it is given; it never changes or adds a note.
const World = (() => {
  const canvas = document.getElementById("world");
  const gl = canvas.getContext("webgl2", { antialias: true, powerPreference: "high-performance" });
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const STEP = 1.55, ROAD = 6, FAR = 118;  // Metres per sixteenth, half the road, how far you see.

  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const C = Object.fromEntries(Object.entries({
    paper: "#c8202f", edge: "#a51625", ink: "#14323f", snow: "#f5fafd", shade: "#dbe8f3", lamp: "#ffc83d",
    spruce: "#1f5c4d", pine: "#2c7a5f", wood: "#9a5b34", dark: "#5b3420", skin: "#f0c9a0", gold: "#f0b429",
    mint: "#7fe0c0", pink: "#ff8fa8", sky: "#74c4f5", brick: "#b5533c", night: "#253a5e", coal: "#20262b",
    carrot: "#f2802b", plum: "#7b4b94", white: "#ffffff",
  }).map(([k, v]) => [k, rgb(v)]));
  const BAUBLES = [C.lamp, C.mint, C.pink, C.sky, C.snow, C.carrot, C.lamp, C.mint, C.pink, C.sky, C.snow, C.carrot];
  const SKIES = {
    pop: { top: "#1f2f5c", low: "#f0a58c", fog: "#a9a3bd", sun: "#f2b795", air: "#8191c6", stars: 0.35, moon: 0 },
    march: { top: "#1f6796", low: "#cfe9f7", fog: "#bcdcee", sun: "#fff3dc", air: "#8fb4d4", stars: 0, moon: 0 },
    swing: { top: "#0b1836", low: "#33578c", fog: "#2c4a78", sun: "#b9d0ff", air: "#4a6499", stars: 1, moon: 1 },
  };
  for (const s of Object.values(SKIES)) for (const k of ["top", "low", "fog", "sun", "air"]) s[k] = rgb(s[k]);

  // Matrices, column by column.
  const mul = (a, b) => {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  };
  const place = (x, y, z, sx, sy, sz, ry = 0, rx = 0, rz = 0) => {
    const a = Math.cos(ry), b = Math.sin(ry), c = Math.cos(rx), d = Math.sin(rx), e = Math.cos(rz), f = Math.sin(rz);
    return new Float32Array([
      (a * e + b * d * f) * sx, c * f * sx, (-b * e + a * d * f) * sx, 0,
      (-a * f + b * d * e) * sy, c * e * sy, (b * f + a * d * e) * sy, 0,
      b * c * sz, -d * sz, a * c * sz, 0, x, y, z, 1,
    ]);
  };
  const unit = (v) => { const n = Math.hypot(...v); return v.map((i) => i / n); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const look = (eye, to) => {
    const z = unit(eye.map((v, i) => v - to[i])), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  };
  const lens = (angle, aspect, near, far) => {
    const f = 1 / Math.tan(angle / 2);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1,
      0, 0, 2 * far * near / (near - far), 0]);
  };
  const flat = (w, h, near, far) => new Float32Array([1 / w, 0, 0, 0, 0, 1 / h, 0, 0, 0, 0, -2 / (far - near), 0,
    0, 0, -(far + near) / (far - near), 1]);

  if (!gl) return { ok: false };

  // Shapes are plain triangles; each face is lit flat, like cut and painted wood.
  const quad = (a, b, c, d) => [...a, ...b, ...c, ...a, ...c, ...d];
  const shapes = {
    box: (() => {
      const p = (x, y, z) => [x - 0.5, y - 0.5, z - 0.5];
      return [
        quad(p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)), quad(p(1, 0, 0), p(0, 0, 0), p(0, 1, 0), p(1, 1, 0)),
        quad(p(0, 1, 1), p(1, 1, 1), p(1, 1, 0), p(0, 1, 0)), quad(p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)),
        quad(p(1, 0, 1), p(1, 0, 0), p(1, 1, 0), p(1, 1, 1)), quad(p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)),
      ].flat();
    })(),
    ball: (() => {
      const out = [], U = 12, V = 8;
      const p = (u, v) => {
        const a = u / U * 2 * Math.PI, b = v / V * Math.PI;
        return [Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a)];
      };
      for (let u = 0; u < U; u++) for (let v = 0; v < V; v++) out.push(...quad(p(u, v), p(u + 1, v), p(u + 1, v + 1), p(u, v + 1)));
      return out;
    })(),
    ...Object.fromEntries([["cone", 0, 9], ["tube", 1, 12]].map(([name, top, n]) => {
      const out = [], p = (i, r, y) => [Math.cos(i / n * 2 * Math.PI) * r, y, Math.sin(i / n * 2 * Math.PI) * r];
      for (let i = 0; i < n; i++) {
        out.push(...quad(p(i, 1, 0), p(i, top, 1), p(i + 1, top, 1), p(i + 1, 1, 0)));
        if (top) out.push(...p(i, 1, 1), 0, 1, 0, ...p(i + 1, 1, 1));
      }
      return [name, out];
    })),
    ground: (() => {
      const out = [], n = 4;
      for (let x = -80; x < 80; x += n) for (let z = -132; z < 72; z += n) {
        out.push(...quad([x, 0, z + n], [x + n, 0, z + n], [x + n, 0, z], [x, 0, z]));
      }
      return out;
    })(),
  };

  const BEND = `
    uniform float scroll, curve;
    float hill(float x, float z) {
      return smoothstep(13., 34., abs(x)) * (3.4 + 2.2 * sin(x * .17 + z * .05) + 1.6 * sin(z * .11 - x * .13));
    }
    vec3 bend(vec3 w) {
      float d = max(0., -w.z);
      return vec3(w.x + curve * d * d, w.y - d * d * .0011, w.z);
    }`;
  const compile = (vertex, fragment) => {
    const p = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, `#version 300 es\nprecision highp float;\n${code}`);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    const at = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const { name } = gl.getActiveUniform(p, i);
      at[name] = gl.getUniformLocation(p, name);
    }
    return { p, at };
  };
  const solid = compile(`
    layout(location=0) in vec3 p; layout(location=1) in mat4 m; layout(location=5) in vec4 c;
    uniform mat4 eye, light; out vec3 w; out vec4 col; out vec4 sh; ${BEND}
    void main() {
      vec4 q = m * vec4(p, 1.);
      if (c.a < -.5) q.y += hill(q.x, q.z - scroll) + .12 * sin(q.x * 1.7 + (q.z - scroll) * .9) * step(7., abs(q.x));
      w = bend(q.xyz); col = c; sh = light * vec4(w, 1.); gl_Position = eye * vec4(w, 1.);
    }`, `
    in vec3 w; in vec4 col; in vec4 sh; out vec4 o;
    uniform vec3 from, sunAt, sun, air, fog; uniform highp sampler2DShadow map;
    void main() {
      vec3 n = normalize(cross(dFdx(w), dFdy(w))), v = from - w;
      if (dot(n, v) < 0.) n = -n;
      float lit = max(dot(n, sunAt), 0.), open = 1.;
      vec3 s = sh.xyz * .5 + .5;
      if (all(greaterThan(s, vec3(0.))) && all(lessThan(s, vec3(1.)))) {
        open = 0.;
        for (int i = 0; i < 4; i++) open += texture(map, vec3(s.xy + (vec2(i & 1, i >> 1) - .5) / 1400., s.z - .0022)) * .25;
      }
      vec3 c = col.rgb * (air * (.72 + .28 * n.y) + sun * lit * open * .78);
      c = mix(c, col.rgb * 1.12, clamp(col.a, 0., 1.));
      float far = smoothstep(34., 112., length(v));
      o = vec4(mix(c, fog, far * (1. - .45 * clamp(col.a, 0., 1.))), 1.);
    }`);
  const shadow = compile(`
    layout(location=0) in vec3 p; layout(location=1) in mat4 m; uniform mat4 light; ${BEND}
    void main() { gl_Position = light * vec4(bend((m * vec4(p, 1.)).xyz), 1.); }`, "void main() {}");
  const glow = compile(`
    layout(location=0) in vec3 p; layout(location=1) in vec4 at; layout(location=2) in vec4 c;
    uniform mat4 view, proj; out vec2 uv; out vec4 col; ${BEND}
    void main() { vec4 q = view * vec4(bend(at.xyz), 1.); q.xy += p.xy * at.w; uv = p.xy; col = c; gl_Position = proj * q; }`, `
    in vec2 uv; in vec4 col; out vec4 o;
    void main() { float d = max(0., 1. - length(uv)); o = vec4(col.rgb * col.a * d * d, 1.); }`);
  const sky = compile(`
    layout(location=0) in vec3 p; out vec2 uv; void main() { uv = p.xy; gl_Position = vec4(p.xy, .9999, 1.); }`, `
    in vec2 uv; out vec4 o; uniform vec3 top, low; uniform float stars, moon, aspect, line, time, turn;
    float rnd(vec2 v) { return fract(sin(dot(v, vec2(127.1, 311.7))) * 43758.5453); }
    void main() {
      float h = clamp((uv.y - line) / (1. - line), 0., 1.);
      vec3 c = mix(low, top, pow(h, .62));
      vec2 a = vec2(uv.x * aspect + turn, uv.y) * 26., cell = floor(a), in_ = fract(a) - .5;
      float r = rnd(cell);
      c += stars * step(.86, r) * smoothstep(.13, .0, length(in_ - (vec2(rnd(cell + 3.), rnd(cell + 7.)) - .5) * .7))
        * (.6 + .4 * sin(time * 1.6 + r * 90.)) * smoothstep(.05, .5, h);
      float m = length(vec2((uv.x - .3) * aspect + turn * .25, uv.y - .52));
      c = mix(c, vec3(1., .96, .84), moon * smoothstep(.135, .128, m));
      c += moon * vec3(.35, .42, .6) * .5 * smoothstep(.75, .12, m) * step(.13, m);
      o = vec4(c, 1.);
    }`);

  // Everything is drawn many times in one call: one matrix and colour for each copy.
  const models = {};
  for (const [name, points] of Object.entries(shapes)) {
    const vao = gl.createVertexArray(), shape = gl.createBuffer(), copies = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, shape);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(points), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, copies);
    for (let i = 0; i < 5; i++) {
      gl.enableVertexAttribArray(1 + i);
      gl.vertexAttribPointer(1 + i, 4, gl.FLOAT, false, 80, i * 16);
      gl.vertexAttribDivisor(1 + i, 1);
    }
    models[name] = { vao, copies, size: points.length / 3, data: new Float32Array(20 * 512), n: 0 };
  }
  const halo = { vao: gl.createVertexArray(), copies: gl.createBuffer(), data: new Float32Array(8 * 1024), n: 0 };
  {
    gl.bindVertexArray(halo.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(quad([-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0])), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, halo.copies);
    for (let i = 0; i < 2; i++) {
      gl.enableVertexAttribArray(1 + i);
      gl.vertexAttribPointer(1 + i, 4, gl.FLOAT, false, 32, i * 16);
      gl.vertexAttribDivisor(1 + i, 1);
    }
  }
  const SIZE = 2048, depth = gl.createTexture(), frame = gl.createFramebuffer();
  gl.bindTexture(gl.TEXTURE_2D, depth);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, SIZE, SIZE, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
  gl.drawBuffers([gl.NONE]);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  let base = null;
  function put(shape, x, y, z, sx, sy, sz, color, shine = 0, ry = 0, rx = 0, rz = 0) {
    const m = models[shape];
    if ((m.n + 1) * 20 > m.data.length) {
      const more = new Float32Array(m.data.length * 2);
      more.set(m.data);
      m.data = more;
    }
    const local = place(x, y, z, sx, sy, sz, ry, rx, rz);
    m.data.set(base ? mul(base, local) : local, m.n * 20);
    m.data.set(color, m.n * 20 + 16);
    m.data[m.n * 20 + 19] = shine;
    m.n++;
  }
  function shine(x, y, z, size, color, power) {
    if ((halo.n + 1) * 8 > halo.data.length) return;
    if (base) [x, y, z] = [0, 1, 2].map((r) => base[r] * x + base[4 + r] * y + base[8 + r] * z + base[12 + r]);
    halo.data.set([x, y, z, size, ...color, power], halo.n++ * 8);
  }
  const within = (x, y, z, ry, s, draw, rz = 0, rx = 0) => {
    const before = base, own = place(x, y, z, s, s, s, ry, rx, rz);
    base = before ? mul(before, own) : own;
    draw();
    base = before;
  };

  const mixed = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const random = (n) => { const v = Math.sin(n * 127.1 + 311.7) * 43758.5453; return v - Math.floor(v); };
  const ramp = (a, b, v) => { const t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
  const hill = (x, z) => ramp(13, 34, Math.abs(x)) * (3.4 + 2.2 * Math.sin(x * 0.17 + z * 0.05) + 1.6 * Math.sin(z * 0.11 - x * 0.13));

  // Scenery along the road. The beat Qwen was asked for decides what kind of place it is.
  function tree(x, y, z, s, turn) {
    within(x, y, z, turn, s, () => {
      put("tube", 0, 0, 0, 0.28, 0.9, 0.28, C.dark);
      for (let i = 0; i < 3; i++) {
        put("cone", 0, 0.7 + i * 1.05, 0, 1.7 - i * 0.42, 1.9, 1.7 - i * 0.42, i % 2 ? C.pine : C.spruce, 0, i);
        put("cone", 0, 1.5 + i * 1.05, 0, 1.02 - i * 0.24, 1.13, 1.02 - i * 0.24, C.snow, 0, i);
      }
    });
  }
  function house(x, y, z, seed, side) {
    const w = 4 + random(seed) * 2, h = 3.2 + random(seed + 1) * 2.6;
    const wall = [C.brick, C.gold, C.mint, C.pink, C.sky][Math.floor(random(seed + 2) * 5)];
    within(x, y - 0.6, z, side > 0 ? -Math.PI / 2 : Math.PI / 2, 1, () => {
      put("box", 0, h / 2, 0, w, h, 4.4, mixed(wall, C.night, 0.25));
      for (const s of [-1, 1]) put("box", 0, h + 0.75, s * 1.28, w + 0.7, 0.35, 3.3, C.snow, 0, 0, s * 0.62);
      put("box", w * 0.28, h + 1.6, -0.4, 0.6, 1.7, 0.6, C.dark);
      put("box", 0, 0.95, 2.24, 0.95, 1.9, 0.1, C.dark);
      for (const [a, b] of [[-0.3, 0.72], [0.3, 0.72], [-0.3, 0.35], [0.3, 0.35]]) {
        const on = random(seed + a * 9 + b * 5) > 0.2;
        put("box", a * w, b * h, 2.24, 0.75, 0.9, 0.08, on ? C.lamp : C.ink, on ? 1 : 0);
        if (on) shine(a * w, b * h, 2.6, 1.7, C.lamp, 0.28);
      }
    });
  }
  function soldier(x, y, z, turn, hop) {
    within(x, y + hop, z, turn, 1.5, () => {
      for (const s of [-1, 1]) {
        put("box", s * 0.2, 0.4, 0, 0.3, 0.8, 0.34, C.ink);
        put("box", s * 0.52, 1.25, 0, 0.2, 0.85, 0.26, C.paper);
      }
      put("box", 0, 1.25, 0, 0.8, 0.95, 0.5, C.paper);
      put("box", 0, 1.25, 0.26, 0.1, 0.9, 0.04, C.lamp);
      put("ball", 0, 2.02, 0, 0.36, 0.38, 0.36, C.skin);
      put("box", 0, 1.86, 0.32, 0.3, 0.1, 0.06, C.white);
      put("tube", 0, 2.25, 0, 0.38, 0.85, 0.38, C.coal);
      put("box", 0, 2.6, 0.38, 0.18, 0.24, 0.05, C.lamp);
    });
  }
  function lantern(x, y, z, on) {
    put("tube", x, y, z, 0.1, 3.4, 0.1, C.ink);
    put("box", x, y + 3.6, z, 0.55, 0.7, 0.55, C.lamp, 1);
    put("cone", x, y + 3.95, z, 0.6, 0.45, 0.6, C.ink);
    shine(x, y + 3.6, z, 3.2, C.lamp, 0.4 + on * 0.4);
  }
  function scenery(beat, at, pulse) {
    const gap = 7, first = Math.floor((at * STEP - 30) / gap);
    for (let i = first; i < first + (FAR + 30) / gap; i++) {
      for (const side of [-1, 1]) {
        const seed = i * 7.3 + side * 31, z = at * STEP - i * gap, world = -i * gap;
        const near = side * (17 + random(seed) * 4), wide = side * (27 + random(seed + 1) * 22);
        if (beat === "pop" && random(seed + 5) > 0.3) house(near + side * 2, hill(near + side * 2, world), z, seed, side);
        else if (beat === "march" && ((i % 2) + 2) % 2 === 0) soldier(side * 14.5, hill(side * 14.5, world), z, -side * 0.7, pulse * 0.25);
        else if (beat === "swing" && ((i % 2) + 2) % 2 === 0) lantern(side * 14, hill(side * 14, world), z, pulse);
        else tree(near, hill(near, world) - 0.2, z, 1 + random(seed + 2) * 0.7, seed);
        tree(wide, hill(wide, world) - 0.3, z + 2, 1.3 + random(seed + 3) * 1.3, seed);
        if (beat === "swing") tree(side * (21 + random(seed + 7) * 5), hill(side * 23, world) - 0.4, z + 4, 1.5, seed + 2);
      }
    }
  }

  // Toy musicians. Which one you see depends on the instrument Qwen picked.
  const COATS = { Chords: C.sky, Bass: C.plum, Pad: C.mint, "Second voice": C.pink, Sparkle: C.snow, Drums: C.lamp, Tune: C.spruce };
  const BIG = ["cello", "double bass", "harp"];
  const KEYS = ["piano", "harpsichord", "organ", "accordion", "music box", "bells"];
  const BRASS = ["trumpet", "trombone", "tuba", "horn", "brass"];
  const WIND = ["flute", "clarinet", "oboe", "bassoon", "saxophone"];
  const STRINGS = ["violin", "viola", "strings", "pizzicato", "guitar", "bass guitar"];
  const SEATS = { Chords: [-9.6, -3], Bass: [-9.9, -10], Pad: [-10.2, -17], Drums: [9.6, -3], "Second voice": [9.9, -10], Sparkle: [10.2, -17] };

  function instrument(who, e, time) {
    const swing = Math.sin(time * 9) * e;
    if (who === "drums") {
      for (const [x, y, r, h] of [[-0.75, 0.5, 0.42, 0.45], [0.75, 0.5, 0.42, 0.45]]) {
        put("tube", x, y, 1, r, h, r, C.paper);
        put("tube", x, y + h, 1, r * 1.05, 0.06, r * 1.05, C.snow);
      }
      put("tube", 0, 0.62, 1.35, 0.68, 0.5, 0.68, C.paper, 0, 0, Math.PI / 2);
      put("tube", 0, 0.62, 1.84, 0.62, 0.04, 0.62, C.snow, 0, 0, Math.PI / 2);
      for (const s of [-1, 1]) {
        put("tube", s * 1.25, 1.75 - e * 0.1, 0.8, 0.5, 0.05, 0.5, C.gold, e * 0.5, 0, 0, s * (0.2 + e * 0.2));
        put("tube", s * 0.55, 1.35, 0.4, 0.05, 0.9, 0.05, C.wood, 0, 0, 1.1 + (s > 0 ? e : 1 - e) * 0.7);
      }
    } else if (who === "choir") {
      put("box", 0, 1.15, 0.72, 0.95, 0.08, 0.62, C.paper, 0, 0, 0.6);
      put("box", 0, 1.2, 0.72, 0.85, 0.06, 0.55, C.snow, 0, 0, 0.6);
      put("ball", 0, 1.93, 0.45, 0.13, 0.06 + e * 0.14, 0.08, C.dark);
    } else if (KEYS.includes(who)) {
      put("box", 0, 0.75, 1.05, 1.9, 0.6, 0.75, who === "organ" ? C.wood : who === "piano" ? C.coal : C.brick);
      for (let i = 0; i < 9; i++) {
        put("box", -0.8 + i * 0.2, 1.09 - (i % 3 === Math.floor(time * 6) % 3 ? e * 0.07 : 0), 0.85, 0.17, 0.08, 0.4, C.snow);
      }
      if (who === "organ") for (let i = 0; i < 6; i++) put("tube", -0.75 + i * 0.3, 1.05, 1.3, 0.1, 0.9 + (i % 3) * 0.3, 0.1, C.gold);
      if (who === "music box" || who === "bells") for (let i = 0; i < 4; i++) put("ball", -0.6 + i * 0.4, 1.35 + e * 0.15 * (i % 2), 1.2, 0.15, 0.17, 0.15, C.gold, e);
    } else if (BRASS.includes(who)) {
      const s = who === "tuba" ? 1.5 : who === "trumpet" ? 0.85 : 1.1;
      put("tube", 0.12, 1.75, 0.45, 0.07, 1.1 * s, 0.07, C.gold, e * 0.4, 0, Math.PI / 2 - 0.15 - e * 0.25);
      put("cone", 0.12, 1.85 + e * 0.25, 0.5 + 1.55 * s, 0.42 * s, 0.75 * s, 0.42 * s, C.gold, e * 0.4, 0, -Math.PI / 2 - 0.15 - e * 0.25);
    } else if (WIND.includes(who)) {
      if (who === "flute") put("tube", -0.2, 1.8, 0.5, 0.06, 1.5, 0.06, C.snow, e * 0.4, 0, 0, -Math.PI / 2 + swing * 0.15);
      else put("tube", 0, 1.78, 0.45, 0.09, 1.25, 0.09, who === "saxophone" ? C.gold : C.coal, 0, 0, 2.3 - e * 0.35);
      put("cone", 0, 0.95 + e * 0.2, 1.45, 0.2, 0.3, 0.2, C.gold, 0, 0, -0.8);
    } else if (BIG.includes(who)) {
      const s = who === "cello" ? 0.85 : 1.1;
      within(0.2, 0.15, 0.85, 0, s, () => {
        put("ball", 0, 0.6, 0, 0.55, 0.55, 0.2, C.wood);
        put("ball", 0, 1.15, 0, 0.42, 0.42, 0.18, C.wood);
        put("box", 0, 1.9, 0.08, 0.12, 1.3, 0.1, C.dark);
        put("box", swing * 0.5, 0.95, 0.3, 1.5, 0.05, 0.05, C.snow, 0, 0, 0, 0.12);
      });
    } else if (STRINGS.includes(who)) {
      const s = who.includes("guitar") ? 1.15 : 0.8;
      within(-0.05, 1.25, 0.72, 0, s, () => {
        put("ball", -0.28, 0, 0, 0.36, 0.36, 0.13, who === "bass guitar" ? C.paper : C.wood);
        put("ball", 0.12, 0, 0, 0.27, 0.27, 0.12, who === "bass guitar" ? C.paper : C.wood);
        put("box", 0.72, 0, 0.05, 1, 0.1, 0.07, C.dark);
        if (s < 1) put("box", swing * 0.4, 0.05, 0.2, 0.05, 1.3, 0.05, C.snow, 0, 0, 0, 0.3);
      }, 0.35);
    }
  }
  function musician(name, who, x, z, e, covered, time) {
    const hop = calm ? 0 : e * 0.55, lean = calm ? 0 : Math.sin(time * 5) * 0.05 * (e + 0.2);
    within(x, 0.1, z, x < 0 ? 0.5 : -0.5, 1.12, () => {
      put("box", 0, 0.22, 0.4, 2.6, 0.14, 2.7, C.wood);
      for (const s of [-1, 1]) {
        put("box", s * 1.05, 0.05, 0.4, 0.12, 0.14, 3, C.gold);
        put("box", s * 1.05, 0.28, 1.95, 0.12, 0.5, 0.12, C.gold, 0, 0, 0.5);
      }
      if (covered > 0.02) {
        put("ball", 0, 0.55, 0.35, 1.45 * covered, 1.35 * covered, 1.4 * covered, C.snow);
        put("ball", 0.15, 1.5 * covered, 0.2, 0.85 * covered, 0.75 * covered, 0.85 * covered, C.snow);
      }
      within(0, 0.25 + hop, 0, 0, 1, () => {
        put("cone", 0, 0, 0, 0.78, 2.1, 0.78, COATS[name]);
        put("tube", 0, 0.02, 0, 0.8, 0.14, 0.8, C.snow);
        put("ball", 0, 1.88, 0, 0.47, 0.47, 0.47, C.skin);
        for (const s of [-1, 1]) {
          put("ball", s * 0.17, 1.96, 0.42, 0.06, e > 0.6 ? 0.03 : 0.075, 0.05, C.coal);
          put("ball", s * 0.29, 1.8, 0.37, 0.09, 0.06, 0.05, C.pink);
        }
        put("ball", 0, 1.86, 0.48, 0.08, 0.08, 0.08, C.carrot);
        if (name === "Drums" || name === "Bass") {
          put("tube", 0, 2.2, 0, 0.45, 0.7, 0.45, C.coal);
          put("tube", 0, 2.22, 0, 0.47, 0.14, 0.47, C.lamp);
          put("tube", 0, 2.17, 0, 0.68, 0.06, 0.68, C.coal);
        } else {
          put("cone", 0, 2.1, 0, 0.5, 1.05, 0.5, C.paper, 0, 0, 0, 0.16);
          put("tube", 0, 2.06, 0, 0.53, 0.15, 0.53, C.snow);
          put("ball", -0.17, 3.12, 0, 0.14, 0.14, 0.14, C.snow);
        }
        if (covered < 0.5) instrument(who, e, time);
      }, lean);
    });
  }

  function sleigh(x, z, lean, hop, time, spark) {
    within(x, 0.16 + hop, z, -lean * 0.35, 1, () => {
      for (const s of [-1, 1]) {
        put("box", s * 0.62, 0.08, 0, 0.13, 0.13, 2.7, C.gold, 0.25);
        put("box", s * 0.62, 0.36, -1.42, 0.13, 0.62, 0.13, C.gold, 0.25, 0, -0.5);
      }
      put("box", 0, 0.42, 0.05, 1.45, 0.34, 2.2, C.spruce);
      put("box", 0, 0.8, 1.02, 1.5, 0.95, 0.2, C.spruce, 0, 0, 0.16);
      put("box", 0, 0.72, -1.02, 1.4, 0.5, 0.18, C.pine, 0, 0, -0.35);
      put("box", 0, 1.28, 1.1, 1.56, 0.1, 0.26, C.gold, 0.25, 0, 0.16);
      put("ball", 0, 1.02, 0.25, 0.62, 0.58, 0.6, C.snow);
      put("ball", 0, 1.86, 0.2, 0.44, 0.44, 0.44, C.snow);
      put("cone", 0, 1.88, -0.2, 0.09, 0.5, 0.09, C.carrot, 0, 0, -Math.PI / 2);
      for (const s of [-1, 1]) {
        put("ball", s * 0.16, 2, -0.2, 0.06, 0.06, 0.05, C.coal);
        put("tube", s * 0.5, 1.15, 0.1, 0.05, 0.85, 0.05, C.dark, 0, 0, -0.9, -s * (0.5 + lean * s * 0.4));
      }
      put("tube", 0, 1.48, 0.2, 0.44, 0.16, 0.44, C.paper);
      put("box", 0.3, 1.4, 0.75 + 0.1 * Math.sin(time * 11), 0.2, 0.12, 0.9, C.paper, 0, 0.25 * Math.sin(time * 9), 0.2);
      put("tube", 0, 2.2, 0.2, 0.66, 0.06, 0.66, C.coal);
      put("tube", 0, 2.24, 0.2, 0.42, 0.62, 0.42, C.coal);
      put("tube", 0, 2.27, 0.2, 0.44, 0.13, 0.44, C.paper);
      if (spark) shine(0, 1.2, 0, 2.6 + spark * 2, C.lamp, spark * 0.6);
    }, lean * 0.22);
  }

  // Things that fly: sparks from caught notes and snowballs on their way.
  const sparks = [], balls = [];
  function burst(x, y, z, color, count = 14, force = 7) {
    if (calm) return;
    for (let i = 0; i < count; i++) {
      const a = random(performance.now() + i) * 6.283, b = random(i * 3.7 + performance.now());
      sparks.push({ x, y, z, u: Math.cos(a) * force * b, v: force * (0.5 + b * 0.8), w: Math.sin(a) * force * b * 0.6, age: 0, color });
    }
  }
  function toss(from, name, landed) {
    const [x, z] = SEATS[name];
    balls.push({ from, to: [x, 1.7, z], age: 0, landed });
  }
  const flakes = Array.from({ length: 240 }, (_, i) => [random(i) * 60 - 30, random(i + 500) * 22, random(i + 900) * 70 - 62, random(i + 77)]);

  let shot = { eye: [0, 6, 12], to: [0, 1, -14] }, camera = null, curve = 0;
  const SHOTS = {
    ride: (x) => [[x * 0.2, 6.3, 11.5], [x * 0.26, -0.9, -12]],
    above: (x) => [[x * 0.1, 22, 11], [x * 0.1, 0, -6]],
    parade: (x, t) => [[12.5 * Math.sin(t * 0.13), 3.6, -27], [0, 1.7, -3]],
  };
  const project = (x, y, z) => {
    if (!camera) return null;
    const d = Math.max(0, -z), q = [x + curve * d * d, y - d * d * 0.0011, z, 1], m = camera;
    const [a, b, , w] = [0, 1, 2, 3].map((r) => m[r] * q[0] + m[4 + r] * q[1] + m[8 + r] * q[2] + m[12 + r]);
    return w > 0.5 ? [(a / w + 1) / 2, (1 - b / w) / 2] : null;
  };

  const covered = {};
  let skyNow = null;

  function render(state) {
    const { song, at, dt, time, beat, view, sleighX, lean, hop, spark, energy, muted, tune, writing, streak } = state;
    const box = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    const wide = Math.max(1, Math.round(box.width * dpr)), high = Math.max(1, Math.round(box.height * dpr));
    if (canvas.width !== wide || canvas.height !== high) [canvas.width, canvas.height] = [wide, high];
    for (const m of Object.values(models)) m.n = 0;
    halo.n = 0;
    const pulse = Math.max(0, 1 - (((at % 4) + 4) % 4) / 2.5) * (state.playing ? 1 : 0.3);
    curve = calm ? 0 : Math.sin(at * 0.017) * 0.0021;

    put("ground", 0, -0.06, (at * STEP) % 4, 1, 1, 1, C.snow, -1);
    scenery(beat, at, pulse);

    // The road is the paper roll: slots for the band's notes, feed holes along both edges.
    const end = song?.tracks.length ? song.length : 0, zAt = (t) => -(t - at) * STEP;
    const from = Math.max(-28, Math.floor((at - 36 / STEP) / 4) * 4), to = Math.min(end + 8, at + FAR / STEP);
    if (end) {
      for (let t = from; t < to; t += 4) {
        const bar = ((t % song.bar) + song.bar) % song.bar === 0;
        put("box", 0, 0.03, zAt(t + 2), ROAD * 2, 0.1, 4 * STEP + 0.02, C.paper);
        if (bar && t >= 0) put("box", 0, 0.09, zAt(t), ROAD * 2 - 1.8, 0.02, 0.1, C.pink);
        for (const s of [-1, 1]) {
          put("tube", s * (ROAD - 0.42), 0.075, zAt(t), 0.2, 0.02, 0.2, C.ink);
          put("tube", s * (ROAD + 0.55), 0, zAt(t), 0.07, 1.25, 0.07, C.snow);
          const past = t < at, lit = past ? 1 : 0.25 + pulse * 0.75;
          const bulb = BAUBLES[((t / 4 + (s > 0 ? 2 : 0)) % 4 + 4) % 4];
          put("ball", s * (ROAD + 0.55), 1.42, zAt(t), 0.2, 0.25, 0.2, bulb, lit);
          shine(s * (ROAD + 0.55), 1.42, zAt(t), 0.9 + (streak > 7 ? 0.6 : 0), bulb, lit * 0.5);
        }
      }
      put("tube", -ROAD, 1.15, zAt(end + 8), 1.2, ROAD * 2, 1.2, C.edge, 0, 0, at * 0.6, -Math.PI / 2);
      for (const track of song.tracks) {
        if (["Tune", "Drums", "Sparkle"].includes(track.name)) continue;
        const { notes } = track;
        for (let i = after(notes, at - 24); i < notes.length && notes[i][0] < to; i++) {
          const [start, length, pitch] = notes[i], on = at >= start && at < start + length && state.playing;
          const long = Math.max(0.5, length * STEP - 0.35), z = zAt(start) - long / 2 - 0.1;
          if (z - long / 2 > 12) continue;
          const x = Math.max(-5, Math.min(5, (pitch - 58) * 0.24));
          put("box", x, 0.082, z, 0.17, 0.02, long, on ? C.lamp : C.ink, on ? 1 : 0);
          if (on && !muted.has(track.name)) shine(x, 1, Math.min(0, zAt(start)), 1, C.lamp, 0.35);
        }
      }
      for (const t of state.gates) {
        const z = zAt(t);
        if (z > 13 || z < -FAR) continue;
        for (const s of [-1, 1]) {
          for (let i = 0; i < 9; i++) put("tube", s * (ROAD + 1.3), i * 0.7, z, 0.36, 0.7, 0.36, i % 2 ? C.snow : C.paper);
          put("ball", s * (ROAD + 1.3), 6.6, z, 0.6, 0.6, 0.6, C.lamp, 1);
          shine(s * (ROAD + 1.3), 6.6, z, 3, C.lamp, 0.5);
        }
        put("box", 0, 5.9, z, ROAD * 2 + 2.6, 0.75, 0.3, C.spruce);
        for (let i = -5; i <= 5; i++) put("ball", i * 1.2, 5.5, z + 0.2, 0.2, 0.2, 0.2, BAUBLES[(i + 10) % 5], 0.8);
      }
    }

    // The tune: baubles to catch. A long note has a ribbon behind it.
    for (let i = Math.max(0, after(tune, at - 24)); i < tune.length && tune[i].t < to; i++) {
      const n = tune[i], z = zAt(n.t), color = BAUBLES[n.pitch % 12];
      const drop = n.seen ? Math.max(0, 1 - (time - n.seen) / 0.55) : 0;
      const y = 0.75 + drop * drop * 16 + (calm ? 0 : Math.sin(time * 3 + i) * 0.07);
      const long = Math.max(0, n.length * STEP - 1.1), tail = z - long / 2 - 0.4, rest = Math.min(long, long + (at - n.t) * -STEP + 0.4);
      if (n.caught === false) {
        put("ball", n.x, 0.16, z, 0.42, 0.16, 0.42, C.shade);
        continue;
      }
      if (long > 0.4 && rest > 0.1) {
        const front = Math.min(z - 0.4, 0);
        put("box", n.x, 0.2 + drop * drop * 16, (front + z - 0.4 - long) / 2, 0.3, 0.08, Math.max(0.05, front - (z - 0.4 - long)), color, 0.75);
      }
      if (n.caught || tail > 14 || (at > n.t && state.playing)) continue;
      for (const x of n.all) {
        put("ball", x, y, z, 0.5, 0.5, 0.5, color, 0.55, time + i);
        put("tube", x, y + 0.46, z, 0.13, 0.16, 0.13, C.gold, 0.3);
        shine(x, y, z, 1.35, color, 0.42);
      }
    }

    for (const [name, [x, z]] of Object.entries(SEATS)) {
      const track = song?.tracks.find((t) => t.name === name);
      const aim = muted.has(name) ? 1 : 0;
      if (!track) { delete covered[name]; continue; }
      if (writing && covered[name] === undefined) burst(x, 1.5, z, C.snow, 30, 8);
      covered[name] ??= writing ? 1.3 : aim;  // A new musician comes out of the snow.
      covered[name] += (aim - covered[name]) * Math.min(1, dt * (writing ? 3 : 9));
      musician(name, track.who, x, z, aim ? 0 : energy[name] ?? 0, covered[name], time);
    }
    sleigh(sleighX, 0, lean, hop, time, spark);

    for (let i = balls.length - 1; i >= 0; i--) {
      const b = balls[i];
      b.age += dt / 0.42;
      if (b.age >= 1) {
        balls.splice(i, 1);
        burst(...b.to, C.snow, 26, 6);
        b.landed();
        continue;
      }
      const [x, y, z] = b.from.map((v, k) => v + (b.to[k] - v) * b.age);
      put("ball", x, y + Math.sin(b.age * Math.PI) * 3, z, 0.4, 0.4, 0.4, C.snow, 0.3, time * 9);
    }
    for (let i = sparks.length - 1; i >= 0; i--) {
      const s = sparks[i];
      s.age += dt;
      if (s.age > 0.8) { sparks.splice(i, 1); continue; }
      s.x += s.u * dt; s.y += s.v * dt; s.z += s.w * dt; s.v -= 17 * dt;
      const size = 0.17 * (1 - s.age / 0.8);
      put("box", s.x, s.y, s.z, size, size, size, s.color, 1, s.age * 9, s.age * 7);
      shine(s.x, s.y, s.z, size * 4, s.color, 0.5);
    }
    for (const [x, y, z, r] of flakes) {
      const t = calm ? 0 : time, fall = (((y - t * (1.3 + r)) % 22) + 22) % 22;
      const zz = ((z + at * STEP + 62) % 76 + 76) % 76 - 62;
      if (zz > 4) continue;
      put("box", x + Math.sin(t * 0.8 + r * 40) * 0.7, fall, zz, 0.09, 0.09, 0.09, C.white, 0.8, r * 6, r * 9);
    }

    // The camera glides between its viewpoints.
    const aspect = wide / high, back = Math.max(1, Math.min(2, 1.45 / aspect));
    const [eye, target] = writing ? [[7, 9, 13], [0, 0, -16]] : state.playing || view !== "ride" || high > wide ? SHOTS[view](sleighX, calm ? 0 : time) : [[-5, 3.6, 11], [-1.4, 4.6, -12]];
    const ease = 1 - Math.exp(-dt * (view === "ride" && !writing ? 5 : 3));
    const wanted = eye.map((v, i) => target[i] + (v - target[i]) * (i === 0 ? 1 : back));
    shot.eye = shot.eye.map((v, i) => v + (wanted[i] - v) * ease);
    shot.to = shot.to.map((v, i) => v + (target[i] - v) * ease);
    const see = look(shot.eye, shot.to), proj = lens(0.87, aspect, 0.3, 260);
    camera = mul(proj, see);
    const sunAt = unit([0.55, 0.85, 0.42]), middle = [0, 0, -20];
    const light = mul(flat(34, 42, 1, 130), look(middle.map((v, i) => v + sunAt[i] * 62), middle));

    const aim = SKIES[beat] ?? SKIES.pop;
    skyNow ??= structuredClone(aim);
    for (const k of Object.keys(aim)) {
      const s = Math.min(1, dt * 2.2);
      skyNow[k] = Array.isArray(aim[k]) ? mixed(skyNow[k], aim[k], s) : skyNow[k] + (aim[k] - skyNow[k]) * s;
    }

    for (const m of Object.values(models)) {
      gl.bindBuffer(gl.ARRAY_BUFFER, m.copies);
      gl.bufferData(gl.ARRAY_BUFFER, m.data.subarray(0, m.n * 20), gl.DYNAMIC_DRAW);
    }
    const all = (skip) => {
      for (const [name, m] of Object.entries(models)) {
        if (name === skip || !m.n) continue;
        gl.bindVertexArray(m.vao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, m.size, m.n);
      }
    };
    const shared = (program) => {
      gl.useProgram(program.p);
      gl.uniform1f(program.at.scroll, at * STEP);
      gl.uniform1f(program.at.curve, curve);
    };
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.viewport(0, 0, SIZE, SIZE);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    shared(shadow);
    gl.uniformMatrix4fv(shadow.at.light, false, light);
    all("ground");

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, wide, high);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    shared(solid);
    gl.uniformMatrix4fv(solid.at.eye, false, camera);
    gl.uniformMatrix4fv(solid.at.light, false, light);
    gl.uniform3fv(solid.at.from, shot.eye);
    gl.uniform3fv(solid.at.sunAt, sunAt);
    for (const k of ["sun", "air", "fog"]) gl.uniform3fv(solid.at[k], skyNow[k]);
    gl.bindTexture(gl.TEXTURE_2D, depth);
    all();

    gl.depthFunc(gl.LEQUAL);
    gl.useProgram(sky.p);
    gl.bindVertexArray(halo.vao);
    for (let i = 1; i < 3; i++) gl.disableVertexAttribArray(i);
    gl.uniform3fv(sky.at.top, skyNow.top);
    gl.uniform3fv(sky.at.low, skyNow.low);
    const pitch = Math.atan2(shot.eye[1] - shot.to[1], Math.hypot(shot.eye[0] - shot.to[0], shot.eye[2] - shot.to[2]));
    const settings = { stars: skyNow.stars, moon: skyNow.moon, aspect, time: calm ? 0 : time, turn: curve * 60 };
    settings.line = Math.max(-1, Math.min(0.9, Math.tan(pitch - 0.05) / Math.tan(0.435)));
    for (const [k, v] of Object.entries(settings)) gl.uniform1f(sky.at[k], v);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    for (let i = 1; i < 3; i++) gl.enableVertexAttribArray(i);

    shared(glow);
    gl.uniformMatrix4fv(glow.at.view, false, see);
    gl.uniformMatrix4fv(glow.at.proj, false, proj);
    gl.bindBuffer(gl.ARRAY_BUFFER, halo.copies);
    gl.bufferData(gl.ARRAY_BUFFER, halo.data.subarray(0, halo.n * 8), gl.DYNAMIC_DRAW);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.depthMask(false);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, halo.n);
    gl.depthMask(true);
  }

  // First note at or after a moment, in a list sorted by time.
  function after(notes, t) {
    let a = 0, b = notes.length;
    while (a < b) {
      const m = (a + b) >> 1;
      (notes[m].t ?? notes[m][0]) < t ? a = m + 1 : b = m;
    }
    return a;
  }

  return { ok: true, render, project, burst, toss, after, SEATS, STEP, ROAD, BAUBLES, canvas };
})();
