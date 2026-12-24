const $ = (id) => document.getElementById(id);

let library, sampleIndex, live = false, source = null;
let song = null, at = 0, playing = false, writing = false, waiting = false;
const slots = { trained: {}, original: {} }, taken = {}, muted = new Set(), buffers = {}, buses = {};

// Sound: recorded instruments, shifted by at most a tone to fill the gaps between samples.
let ctx, out, voicesOn = [];
let origin = 0, next = 0, timer = 0;

// iPhones treat a page's own sound as a ringtone: the silent switch mutes it. This says it is music.
let quiet;
function asMusic() {
  if (navigator.audioSession) navigator.audioSession.type = "playback";
  // Some iPhones only listen while an audio element plays, so loop five seconds of silence.
  const phone = /iP(hone|ad|od)/.test(navigator.userAgent) || (/Mac/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
  if (phone && !quiet) {
    const bytes = new Uint8Array(40044).fill(128), head = new DataView(bytes.buffer);
    [..."RIFF"].forEach((c, i) => { bytes[i] = c.charCodeAt(); });
    head.setUint32(4, 40036, true);
    [..."WAVEfmt "].forEach((c, i) => { bytes[8 + i] = c.charCodeAt(); });
    head.setUint32(16, 16, true);
    head.setUint16(20, 1, true);
    head.setUint16(22, 1, true);
    head.setUint32(24, 8000, true);
    head.setUint32(28, 8000, true);
    head.setUint16(32, 1, true);
    head.setUint16(34, 8, true);
    [..."data"].forEach((c, i) => { bytes[36 + i] = c.charCodeAt(); });
    head.setUint32(40, 40000, true);
    quiet = new Audio(URL.createObjectURL(new Blob([bytes], { type: "audio/wav" })));
    quiet.loop = true;
  }
  quiet?.play().catch(() => {});
}

function audio() {
  asMusic();
  if (ctx) return;
  ctx = new AudioContext();
  out = ctx.createGain();
  const limit = ctx.createDynamicsCompressor();
  const room = ctx.createConvolver(), wet = ctx.createGain();
  const size = ctx.sampleRate * 2.2, wave = ctx.createBuffer(2, size, ctx.sampleRate);
  for (let c = 0; c < 2; c++) {
    const data = wave.getChannelData(c);
    for (let i = 0; i < size; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / size) ** 3.2;
  }
  room.buffer = wave;
  wet.gain.value = 0.2;
  out.gain.value = 1.1;
  out.connect(limit);
  out.connect(room).connect(wet).connect(limit);
  limit.connect(ctx.destination);
}

function load(name) {
  buffers[name] ??= fetch(`sounds/${name.replace(" ", "-")}.mp3`)
    .then((file) => file.ok ? file.arrayBuffer() : Promise.reject(new Error(name)))
    .then((data) => ctx.decodeAudioData(data))
    .catch((error) => { delete buffers[name]; throw error; });
  return buffers[name];
}

// Every part has its own volume, so a musician goes quiet the moment a snowball lands.
function bus(name) {
  if (!buses[name]) {
    buses[name] = ctx.createGain();
    buses[name].gain.value = muted.has(name) ? 0 : 1;
    buses[name].connect(out);
  }
  return buses[name];
}

const seconds = (steps) => steps * 15 / $("speed").value;

// Each file holds one instrument: a note every third semitone, a fixed number of seconds apart.
function strike(buffer, track, [, steps, pitch, loud], when) {
  const pitches = sampleIndex.pitches[track.who], drum = track.who === "drums";
  const base = pitches.reduce((a, b) => Math.abs(b - pitch) < Math.abs(a - pitch) ? b : a);
  const node = ctx.createBufferSource(), gain = ctx.createGain(), side = ctx.createStereoPanner();
  const rate = drum ? 1 : 2 ** ((pitch - base) / 12);
  const length = drum ? 1.6 : Math.min(seconds(steps) * 0.94, 3.3);
  node.buffer = buffer;
  node.playbackRate.value = rate;
  side.pan.value = track.pan;
  const peak = track.gain * (loud / sampleIndex.loud) ** 2;
  gain.gain.setValueAtTime(peak, when);
  gain.gain.setValueAtTime(peak, when + length);
  gain.gain.linearRampToValueAtTime(0, when + length + 0.16);
  node.connect(gain).connect(side).connect(bus(track.name));
  node.start(when, pitches.indexOf(base) * sampleIndex.slot, (length + 0.2) * rate);
  const entry = { node, gain };
  voicesOn.push(entry);
  node.onended = () => { voicesOn = voicesOn.filter((v) => v !== entry); };
}

function silence() {
  for (const { node, gain } of voicesOn) {
    gain.gain.cancelScheduledValues(ctx.currentTime);
    gain.gain.setTargetAtTime(0, ctx.currentTime, 0.03);
    node.stop(ctx.currentTime + 0.2);
  }
  voicesOn = [];
}

async function play() {
  if (!song?.tracks.length || writing) return;
  audio();
  ctx.resume();
  const asked = song, band = {};
  try {
    await Promise.all(song.tracks.map(async ({ who }) => { band[who] = await load(who); }));
  } catch {
    $("status").textContent = "An instrument didn't load. Check your connection and press Play again.";
    return;
  }
  if (song !== asked || playing) return;  // Another song was chosen while the band was loading.
  if (at >= song.length) at = 0;
  at ||= Math.min(...song.tracks.flatMap((t) => t.notes.map((n) => n[0])));
  playing = true;
  $("play").textContent = "Pause";
  origin = ctx.currentTime + 0.08 - seconds(at);
  next = at;
  clearInterval(timer);
  const schedule = () => {
    const until = Math.min(song.length, (ctx.currentTime + 0.35 - origin) / seconds(1));
    for (const track of song.tracks) {
      for (const note of track.notes) {
        if (note[0] >= next && note[0] < until) strike(band[track.who], track, note, origin + seconds(note[0]));
      }
    }
    next = Math.max(next, until);
  };
  schedule();
  timer = setInterval(schedule, 90);
  if (at === Math.min(...song.tracks.flatMap((t) => t.notes.map((n) => n[0])))) restart();
  document.body.classList.add("riding");
  $("result").hidden = true;
  setTimeout(() => {
    if (!playing || ctx.state === "running") return;
    pause();
    $("status").textContent = "Your phone blocked the sound. Press Play again.";
  }, 1500);
}

function pause() {
  clearInterval(timer);
  if (playing) silence();
  playing = false;
  quiet?.pause();
  $("play").textContent = "Play";
  document.body.classList.remove("riding");
}

function seek(to) {
  if (!song?.tracks.length || writing) return;
  const was = playing;
  pause();
  at = Math.max(0, Math.min(song.length - 1, to));
  restart();
  mark();
  if (was) play();
}

// The ride. The sleigh follows the tune by itself until you steer; from then on, catches count.
const HINT = "Move the mouse or use the arrow keys to steer";
const game = { tune: [], gates: [], energy: {}, x: 0, speed: 0, goal: 0, steering: false, caught: 0, passed: 0, streak: 0, best: 0, points: 0, spark: 0, hop: 0, last: 0, view: "ride" };
const held = new Set(), seen = new Map();
let cursor = null;  // Where the mouse is, as a share of the width.

function restart() {
  cursor = null;
  Object.assign(game, { steering: false, caught: 0, passed: 0, streak: 0, best: 0, points: 0 });
  for (const n of game.tune) n.caught = undefined;
  score();
}

// Lay the tune out over the road: low notes left, high notes right.
function lay() {
  const starts = new Map();
  for (const track of song?.tracks ?? []) {
    track.notes.sort((a, b) => a[0] - b[0]);
    if (track.name !== "Tune") continue;
    for (const [t, length, pitch] of track.notes) {
      const n = starts.get(t) ?? { t, length, pitch, pitches: [] };
      n.length = Math.max(n.length, length);
      n.pitch = Math.max(n.pitch, pitch);
      n.pitches.push(pitch);
      starts.set(t, n);
    }
  }
  const tune = [...starts.values()].sort((a, b) => a.t - b.t);
  const all = tune.flatMap((n) => n.pitches), low = Math.min(...all), high = Math.max(...all);
  const wide = Math.min(0.9, 9 / Math.max(1, high - low)), x = (p) => (p - (low + high) / 2) * wide;
  for (const n of tune) {
    n.x = x(n.pitch);
    n.all = n.pitches.map(x);
    if (writing) {
      const key = `${n.t} ${n.pitch}`;
      if (!seen.has(key)) seen.set(key, performance.now() / 1000 + (seen.size % 8) * 0.05);
      n.seen = seen.get(key);
    }
  }
  game.tune = tune;
  // A gate wherever a new verse begins.
  game.gates = [];
  (song?.marks ?? []).forEach((m, i, list) => {
    if (m.length > 1 && !song.abc && list[i - 1]?.[0] !== m[0]) game.gates.push(i * song.bar);
  });
}

function score() {
  $("score").hidden = !game.steering;
  $("points").textContent = game.points.toLocaleString("en");
  $("streak").textContent = game.streak > 2 ? `${game.streak} in a row, ×${times()}` : `${game.caught} of ${game.passed} caught`;
}
const times = () => Math.min(4, 1 + Math.floor(game.streak / 8));

function judge(before) {
  for (let i = World.after(game.tune, before); i < game.tune.length && game.tune[i].t <= at; i++) {
    const n = game.tune[i];
    if (n.caught !== undefined) continue;
    const hit = !game.steering || n.all.some((x) => Math.abs(x - game.x) < 1.3);
    n.caught = hit;
    if (hit) {
      World.burst(n.x, 0.9, -0.3, World.BAUBLES[n.pitch % 12], game.steering ? 16 : 7);
      game.spark = 1;
      game.hop = 1;
    }
    if (!game.steering) continue;
    game.passed++;
    if (hit) {
      game.caught++;
      game.streak++;
      game.best = Math.max(game.best, game.streak);
      game.points += 10 * times();
    } else game.streak = 0;
    score();
  }
}

function finish() {
  at = 0;
  pause();
  if (game.steering && game.passed) {
    const share = game.caught / game.passed;
    $("verdict").textContent = share === 1 ? "Every single note!" : share > 0.8 ? "What a ride!" : share > 0.5 ? "Nicely steered!" : "Bumpy ride!";
    const other = who() === "trained" ? "original" : "trained";
    $("tally").textContent = `You caught ${game.caught} of ${game.passed} notes for ${game.points.toLocaleString("en")} points. Your longest run was ${game.best}.`;
    $("other").textContent = `Ride ${other} Qwen's song`;
    $("result").hidden = false;
    $("again").focus({ preventScroll: true });
  }
  const { steering } = game;
  restart();
  if (steering) $("score").hidden = true;
}

const labels = {};
let previous = 0;
function loop(now) {
  requestAnimationFrame(loop);
  const time = now / 1000, dt = Math.min(0.05, time - previous);
  previous = time;
  const before = game.last;
  if (playing) {
    at = Math.max(0, (ctx.currentTime - origin) / seconds(1));
    if (at >= song.length + 2) finish();
  }
  // While it is being written, travel along with the end of the road.
  if (writing && song) game.trip = (game.trip ?? 0) + (Math.max(0, song.length - 26) - (game.trip ?? 0)) * Math.min(1, dt * 1.6);
  const here = writing ? game.trip ?? 0 : at;
  for (const [name, e] of Object.entries(game.energy)) game.energy[name] = e * Math.exp(-dt * 6);
  if (playing && at > before && at - before < 8) {
    for (const { name, notes } of song.tracks) {
      const i = World.after(notes, before + 1e-6);
      if (i < notes.length && notes[i][0] <= at) game.energy[name] = 1;
    }
    judge(before + 1e-6);
  }
  game.last = playing ? at : here;
  const keys = held.has("ArrowRight") - held.has("ArrowLeft");
  if (keys) cursor = null;
  else if (cursor !== null && game.steering) chase();
  if (keys) game.goal = Math.max(-5.2, Math.min(5.2, game.goal + keys * dt * 17));
  const upcoming = game.tune[World.after(game.tune, at)];
  if (!game.steering) game.goal = playing && upcoming && upcoming.t - at < 12 ? upcoming.x : playing ? game.goal : 0;
  const old = game.x;
  game.x += (game.goal - game.x) * (1 - Math.exp(-dt * (game.steering ? 20 : 9)));
  game.speed += ((game.x - old) / Math.max(dt, 0.001) - game.speed) * Math.min(1, dt * 12);
  game.spark *= Math.exp(-dt * 5);
  game.hop *= Math.exp(-dt * 7);
  $("position").value = song?.length && !writing ? 1000 * at / song.length : 0;
  mark();
  const box = World.canvas?.getBoundingClientRect();
  if (!World.ok || box.bottom < 0 || document.hidden) return;
  World.render({
    song, at: here, dt, time, playing, writing, muted, tune: game.tune, gates: game.gates, energy: game.energy,
    beat: song?.prompt?.match(/with a (\w+) beat/)?.[1] ?? $("beat").value,
    view: game.view, sleighX: game.x, lean: Math.max(-1, Math.min(1, game.speed / 14)), hop: game.hop * 0.25, spark: game.spark, streak: game.streak,
  });
  for (const [name, [x, z]] of Object.entries(World.SEATS)) {
    const label = labels[name], spot = label.hidden ? null : World.project(x, 0, z + 2.2);
    if (!spot) { label.style.visibility = "hidden"; continue; }
    const inside = spot[0] > 0.02 && spot[0] < 0.98 && spot[1] < (playing ? 0.82 : 0.78);
    label.style.visibility = inside ? "visible" : "hidden";
    label.style.transform = `translate(${spot[0] * box.width}px, ${spot[1] * box.height}px) translate(-50%, 0)`;
  }
}

// Steering, by mouse, finger or keys.
const stage = $("stage");
function steer() {
  if (game.steering || !playing) return;
  game.steering = true;
  score();
}
stage.addEventListener("pointermove", (event) => {
  // Reaching for a button isn't steering.
  if (!playing || event.target.closest("#dash") || (!game.steering && Math.abs(event.movementX) < 2)) return;
  const box = stage.getBoundingClientRect();
  cursor = (event.clientX - box.left) / box.width;
  steer();
});
// Put the sleigh under the cursor, whatever the view.
function chase() {
  const [a, b] = [0, 1].map((x) => World.project?.(x, 0.5, 0));
  if (a && b && Math.abs(b[0] - a[0]) > 0.002) game.goal = Math.max(-5.2, Math.min(5.2, (cursor - a[0]) / (b[0] - a[0])));
}
addEventListener("keydown", (event) => {
  if (event.target.matches("select, input, pre") || event.metaKey || event.ctrlKey || event.altKey) return;
  if (["ArrowLeft", "ArrowRight"].includes(event.key) && playing) {
    event.preventDefault();
    held.add(event.key);
    steer();
  }
  if (event.key === " " && !event.target.matches("button")) { event.preventDefault(); $("play").click(); }
  if (event.key === "v") $("view").click();
});
addEventListener("keyup", (event) => held.delete(event.key));
addEventListener("blur", () => held.clear());

const VIEWS = { ride: "From the sleigh", above: "From above", parade: "Around the band" };
$("view").addEventListener("click", () => {
  const all = Object.keys(VIEWS);
  game.view = all[(all.indexOf(game.view) + 1) % all.length];
  $("view").textContent = VIEWS[game.view];
});

// Text of both songs, with the lines that are sounding picked out.
const lines = { trained: [], original: [] };
let current = -1, verse = -1, hush = 0;
function announce(text) {
  $("call").textContent = text;
  $("call").classList.add("on");
  clearTimeout(hush);
  hush = setTimeout(() => $("call").classList.remove("on"), 2200);
}
const who = () => $("who").value;

function show(text, name = who()) {
  lines[name] = text.split("\n").map((line) => {
    const span = document.createElement("span");
    span.textContent = line || " ";
    return span;
  });
  current = -1;
  $(`text-${name}`).replaceChildren(...lines[name]);
}

function mark() {
  const bar = song?.marks && !writing && (at > 0 || playing) ? Math.min(song.marks.length - 1, Math.floor(at / song.bar)) : -1;
  if (bar === current) return;
  current = bar;
  const now = song?.marks?.[bar] ?? [];
  lines[who()].forEach((line, i) => line.classList.toggle("now", now.includes(i)));
  $("line").textContent = now.length ? lines[who()][now.at(-1)]?.textContent ?? "" : "";
  if (!now.length) return;
  if (now.length > 1 && !song.abc && now[0] !== verse) {
    verse = now[0];
    const lead = lines[who()][verse]?.textContent.match(/^verse (?:\d+ )?(.+?)(?: (?:up|down) \d)?:/)?.[1];
    if (lead && playing) announce(`${lead[0].toUpperCase()}${lead.slice(1)} takes the tune`);
  }
  const pre = $(`text-${who()}`), line = lines[who()][now.at(-1)];
  pre.scrollTop = line.offsetTop - pre.offsetTop - pre.clientHeight / 2;
}

// The public page's composer sleeps on a rented GPU until somebody asks for a song.
const far = document.body.dataset.composer;
const request = () => `This is a Christmas song in the key of ${$("key").value} in 4/4 time with a ${$("beat").value} beat.`;

// Each composer keeps its latest song; the roll shows the one that is chosen.
function present() {
  const { piece, status } = slots[who()];
  song = piece;
  at = 0;
  lines[who()].forEach((line) => line.classList.remove("now"));
  current = -1;
  $("status").textContent = status;
  $("play").disabled = !piece.tracks.length;
  if (piece.tracks.length) {
    const speed = $("speed");
    speed.min = Math.min(60, piece.bpm);
    speed.max = Math.max(200, piece.bpm);
    speed.value = piece.bpm;
    $("bpm").textContent = speed.value;
  }
  verse = -1;
  $("result").hidden = true;
  $("line").textContent = "";
  lay();
  restart();
  band(piece);
}

function keep(name, piece, status) {
  slots[name] = { piece, status };
  show(piece.text, name);
  $(`prompt-${name}`).textContent = (piece.asked ?? "").trimEnd();
  for (const i of piece.skipped ?? []) lines[name][i]?.classList.add("unread");
}

// What is wrong with a song. It is played as written, whatever this says.
function flaws({ ok, reason, tracks, skipped, more, abc }) {
  let text = "";
  if (abc) {
    return " It used standard ABC notation, which names no instruments, so a piano plays exactly what it wrote."
      + (skipped.length ? " The red lines aren't music." : "");
  }
  if (!ok && !tracks.length) {
    text += " It wrote no notes, so there is nothing to hear. You can read what it wrote below.";
  } else if (!ok) {
    text += ` It breaks the format: ${reason}`;
    text += skipped.length
      ? " You hear it as written. Parts of the red lines can't be read and stay silent."
      : " You hear it as written, mistakes included.";
  }
  if (more) text += " It kept writing after the song's end; that part isn't played.";
  return text;
}

function finished(name, prompt) {
  if (!library[name][prompt]) {
    keep(name, { prompt, text: "", tracks: [] }, `${name === "trained" ? "Trained" : "Original"} Qwen hasn't written this one yet. Press Compose.`);
    return;
  }
  if (far) {
    const piece = library[name][prompt].songs[0];
    const start = name === "trained" ? "Written earlier from one sentence, first try." : "Written earlier after a long explanation, first try.";
    keep(name, piece, `${start} ${piece.ok ? "It follows the notation from start to end." : "It breaks the notation somewhere, and you hear it as written."}`);
    return;
  }
  const { attempts, playable, songs, failed } = library[name][prompt];
  const model = name === "trained" ? "Trained Qwen" : "Original Qwen";
  if (!songs.length) {
    keep(name, failed, `Written earlier. ${model} tried this request ${attempts} times and none can be played. ${failed.reason}`);
    return;
  }
  const id = name + prompt, i = taken[id] = ((taken[id] ?? -1) + 1) % songs.length;
  if (name === "original") {
    keep(name, songs[i], `Written earlier${attempts > 1 ? `, try ${i + 1} of ${attempts}` : ""}.${flaws(songs[i])}`);
    return;
  }
  const kept = playable === attempts ? "All of them" : playable;
  keep(name, songs[i], `Written earlier. ${model} tried this request ${attempts} times. ${kept} can be played; this is number ${i + 1}.${flaws(songs[i])}`);
}

function stopWriting() {
  source?.close();
  source = null;
  writing = waiting = false;
  $("compose").textContent = "Compose";
  for (const id of ["who", "key", "beat"]) $(id).disabled = false;
}

function verdict(piece) {
  const before = piece.failed.map((why, i) => ` Try ${i + 1} failed: ${why}`).join("");
  return `Written just now.${piece.tracks.length ? " Press Play to hear it." : ""}${flaws(piece)}${before}`;
}

// Who has joined the band so far, while Qwen is still writing the setup.
function hired(text) {
  const names = text.match(/^I: ?(.+)\n/m)?.[1].split(", ") ?? [];
  const tracks = ["Bass", "Chords", "Pad", "Second voice"].flatMap((name, i) => names[i] ? [{ name, who: names[i], notes: [] }] : []);
  if (/^drums A .+\n/m.test(text)) tracks.push({ name: "Drums", who: "drums", notes: [] });
  if (/^bells .+\n/m.test(text)) tracks.push({ name: "Sparkle", who: "bells", notes: [] });
  return tracks;
}

function compose(prompt) {
  const name = who();
  let again = "";
  const clear = () => {
    song = null;
    show("");
    $("status").textContent = `${again}Qwen is choosing the band and the beat…`;
    seen.clear();
    game.trip = 0;
    lay();
    band({ tracks: [] });
  };
  const begin = () => {
    pause();
    $("who").value = name;
    $("result").hidden = true;
    waiting = false;
    writing = true;
    clear();
    $("play").disabled = true;
  };
  if (far) {
    waiting = true;
    $("status").textContent = "Waking Qwen up. That usually takes less than a minute. Ride this one while you wait.";
  } else begin();
  $("compose").textContent = "Stop";
  for (const id of ["who", "key", "beat"]) $(id).disabled = true;
  const query = new URLSearchParams({ who: name, key: $("key").value, beat: $("beat").value });
  source = new EventSource(`${far || "api"}/compose?${query}`);
  source.onmessage = ({ data }) => {
    const event = JSON.parse(data);
    if (event.awake) return;
    if (event.busy) {
      $("status").textContent = "Qwen is writing somebody else's song. You're in line.";
      return;
    }
    if (waiting) begin();
    if (event.song) {
      stopWriting();
      keep(name, event.song, verdict(event.song));
      present();
      return;
    }
    if (event.retry) {
      again = `${event.retry} Trying again. `;
      clear();
      return;
    }
    show(event.text);
    const pre = $(`text-${name}`);
    pre.scrollTop = pre.scrollHeight;
    if (event.partial) {
      song = { ...event.partial, text: event.text };
      $("status").textContent = `${again}Qwen is writing… ${Math.ceil(song.length / song.bar)} bars so far`;
      lay();
      band(song);
    } else if (!song?.length) {
      song = { tracks: hired(event.text), length: 0, bar: 16 };
      band(song);
    }
    $("line").textContent = event.text.trimEnd().split("\n").at(-1);
  };
  source.onerror = () => {
    const riding = waiting && playing;
    stopWriting();
    finished(name, prompt);
    slots[name].status = `${far ? "Qwen can't write now. Its free time for this month may be used up." : "The composer is busy or stopped."} ${slots[name].status}`;
    if (!riding) present();
  };
}

$("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  pause();
  const name = who(), other = name === "trained" ? "original" : "trained", prompt = request();
  if (writing || waiting) {
    stopWriting();
    finished(name, prompt);
    slots[name].status = `Stopped. ${slots[name].status}`;
    present();
    return;
  }
  // Keep both composers on the same request, so they can be compared.
  if (slots[other].piece.prompt !== prompt) finished(other, prompt);
  if (live) compose(prompt);
  else {
    finished(name, prompt);
    present();
    play();
  }
});
$("who").addEventListener("change", () => { pause(); present(); });
if (far) for (const id of ["key", "beat"]) $(id).addEventListener("change", () => {
  pause();
  for (const name of ["trained", "original"]) finished(name, request());
  present();
});
$("play").addEventListener("click", () => playing ? pause() : play());
// A phone stops the sound when it locks or another app takes over. Pause, so Play starts it again.
document.addEventListener("visibilitychange", () => {
  if (document.hidden && playing && matchMedia("(pointer: coarse)").matches) pause();
});
$("speed").addEventListener("input", () => {
  $("bpm").textContent = $("speed").value;
  if (playing) { pause(); play(); }
});
$("position").addEventListener("input", () => seek($("position").value / 1000 * (song?.length ?? 0)));
$("again").addEventListener("click", () => { $("result").hidden = true; at = 0; play(); });
$("other").addEventListener("click", () => {
  $("who").value = who() === "trained" ? "original" : "trained";
  present();
  play();
});

// The band as Qwen chose it. Each label throws a snowball at its musician.
function band(piece) {
  for (const [name, label] of Object.entries(labels)) {
    const track = piece.tracks.find((t) => t.name === name);
    label.hidden = !track;
    if (track) label.textContent = name === "Drums" ? "Drums" : `${name}: ${track.who}`;
  }
}
function toggle(name) {
  muted.has(name) ? muted.delete(name) : muted.add(name);
  if (buses[name]) buses[name].gain.setTargetAtTime(muted.has(name) ? 0 : 1, ctx.currentTime, 0.03);
  labels[name].setAttribute("aria-pressed", muted.has(name));
}
function throwAt(name) {
  if (!World.ok) return toggle(name);
  World.toss([game.x, 2, 0], name, () => toggle(name));
}
for (const name of Object.keys(World.SEATS ?? { Chords: 0, Bass: 0, Pad: 0, "Second voice": 0, Sparkle: 0, Drums: 0 })) {
  const label = labels[name] = document.createElement("button");
  label.type = "button";
  label.className = "player";
  label.title = "Throw a snowball";
  label.setAttribute("aria-pressed", "false");
  label.addEventListener("click", () => throwAt(name));
  $("players").append(label);
}
// Clicking the musician itself works too.
stage.addEventListener("click", (event) => {
  if (event.target !== World.canvas) return;
  const box = stage.getBoundingClientRect();
  let best = null, near = 0.11;
  for (const [name, [x, z]] of Object.entries(World.SEATS)) {
    const spot = labels[name].hidden ? null : World.project(x, 1.8, z);
    if (!spot) continue;
    const far = Math.hypot((spot[0] - (event.clientX - box.left) / box.width) * box.width / box.height, spot[1] - (event.clientY - box.top) / box.height);
    if (far < near) [best, near] = [name, far];
  }
  if (best) throwAt(best);
});

(async () => {
  [library, sampleIndex] = await Promise.all(["library.json", "sounds/index.json"].map((f) => fetch(f).then((r) => r.json())));
  live = Boolean(far) || await fetch("api/status").then((r) => r.ok ? r.json() : {}).then((s) => Boolean(s.live)).catch(() => false);
  await document.fonts.ready;
  finished("trained", request());
  finished("original", request());
  present();
  $("hint").textContent = HINT;
  requestAnimationFrame(loop);
})();
