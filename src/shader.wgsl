// Single visual shader file: edit constants and effect functions here to customize visuals.
// Hot-reloads automatically when saved.

struct Uniforms {
    time: f32,
    width: f32,
    height: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    intensity: f32,
    melodic: f32,
    energy: f32,
    tempo: f32,      // ~0.45 (slow) -> ~1.75 (fast)
    beat_pulse: f32, // 0.0 -> 1.0 on detected beats
    balance: f32,    // -1.0 (bass-heavy) -> +1.0 (treble-heavy)
}

struct RibbonSample {
    x: f32,
    y: f32,
    half_w: f32,
    alpha: f32,
    r: f32,
    g: f32,
    b: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var prev_tex: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> samples_rw: array<RibbonSample>;

@group(1) @binding(0) var<storage, read> samples_ro: array<RibbonSample>;

struct QuadOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

struct RibbonOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

// --- Tunable Visual Knobs ---
const MAX_RIBBONS: u32 = 8u;
const POINTS_PER_RIBBON: u32 = 160u;
const BG_COLOR: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);
const SILENT_DECAY: f32 = 0.42;
const ACTIVE_DECAY_BASE: f32 = 0.945;

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> vec3<f32> {
    let hue = fract(h);
    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let x = c * (1.0 - abs(((hue * 6.0) % 2.0) - 1.0));
    let m = l - c * 0.5;

    var rgb = vec3<f32>(0.0);
    if (hue < 1.0 / 6.0) {
        rgb = vec3<f32>(c, x, 0.0);
    } else if (hue < 2.0 / 6.0) {
        rgb = vec3<f32>(x, c, 0.0);
    } else if (hue < 3.0 / 6.0) {
        rgb = vec3<f32>(0.0, c, x);
    } else if (hue < 4.0 / 6.0) {
        rgb = vec3<f32>(0.0, x, c);
    } else if (hue < 5.0 / 6.0) {
        rgb = vec3<f32>(x, 0.0, c);
    } else {
        rgb = vec3<f32>(c, 0.0, x);
    }
    return rgb + vec3<f32>(m);
}

// 1. Compute pass: evaluates each ribbon point once per frame (8 * 160 = 1,280 threads)
@compute @workgroup_size(64)
fn cs_ribbons(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = MAX_RIBBONS * POINTS_PER_RIBBON;
    if (gid.x >= total) {
        return;
    }

    let r_idx = gid.x / POINTS_PER_RIBBON;
    let p_idx = gid.x % POINTS_PER_RIBBON;
    let u_param = f32(p_idx) / f32(max(POINTS_PER_RIBBON - 1u, 1u));

    let energy = clamp(u.energy, 0.0, 1.35);
    let intensity = clamp(u.intensity, 0.0, 1.5);
    let melodic = clamp(u.melodic, 0.0, 1.0);
    let pulse = clamp(u.beat_pulse, 0.0, 1.0);
    let tempo_rate = clamp(u.tempo, 0.45, 1.75);
    let bass_dom = clamp(-u.balance, 0.0, 1.0);
    let treble_dom = clamp(u.balance, 0.0, 1.0);

    let max_r = f32(MAX_RIBBONS);
    let ribbon_drive = clamp(energy * 0.65 + intensity * 0.85 - melodic * 0.45, 0.0, 1.4);
    let active_ribbons_f = clamp(1.5 + ribbon_drive * (max_r - 1.5), 1.0, max_r);

    let rf = f32(r_idx);
    let presence = clamp(active_ribbons_f - rf, 0.0, 1.0);
    let r_norm = rf / max(max_r, 1.0);

    let w = u.width;
    let h = u.height;
    let min_dim = min(w, h);

    let breathe = sin(u.time * 0.45) * 0.5 + 0.5;
    let size_mod = clamp(
        0.65 + 0.45 * breathe + 0.35 * energy + 0.16 * pulse + 0.14 * bass_dom,
        0.60,
        1.70,
    );
    let span_x = w * (0.38 + 0.08 * bass_dom) * size_mod;
    let span_y = h * (0.28 + 0.08 * bass_dom) * size_mod;
    let depth_scale = max(min_dim * (0.50 + 0.14 * bass_dom) * size_mod, 160.0);
    let fov = depth_scale * 1.25;
    let camera_push = cos(u.time * 0.38) * depth_scale * 0.40
        - u.bass * depth_scale * 0.25
        - pulse * depth_scale * 0.10;

    let sharpness = clamp(intensity * 0.90 - melodic * 0.60 + treble_dom * 0.25, 0.0, 1.0);

    let yaw = u.time * (0.30 + 0.18 * intensity) * tempo_rate + rf * TAU / max(max_r, 1.0);
    let pitch = sin(u.time * 0.28 + rf * 1.7) * (0.40 + 0.28 * intensity);
    let roll = cos(u.time * 0.22 + rf * 2.3) * (0.20 + 0.18 * intensity);

    let cyaw = cos(yaw);
    let syaw = sin(yaw);
    let cpitch = cos(pitch);
    let spitch = sin(pitch);
    let croll = cos(roll);
    let sroll = sin(roll);

    let orbit_rx = w * (0.14 + 0.10 * intensity * abs(sin(u.time * 0.30 + rf)));
    let orbit_ry = h * (0.12 + 0.10 * intensity * abs(cos(u.time * 0.36 + rf * 1.5)));
    let center_x = w * 0.5 + cos(u.time * 0.38 + rf * 2.1) * orbit_rx;
    let center_y = h * 0.5 + sin(u.time * 0.33 + rf * 1.4) * orbit_ry;

    let freq_a = 1.25 + (0.35 + 0.40 * intensity) * sin(u.time * 0.22 + rf);
    let freq_b = 1.95 + (0.45 + 0.50 * intensity) * cos(u.time * 0.26 + rf * 1.8);
    let loop_span = PI * (1.35 + 0.45 * (sin(u.time * 0.20 + rf) * 0.5 + 0.5));

    let s = (u_param * 2.0 - 1.0) * loop_span + u.time * (0.38 + 0.28 * intensity) * tempo_rate;
    let wave_phase = s * freq_a - u.time * (1.10 + 0.65 * intensity) * tempo_rate + rf * 1.6;
    let raw_wave = sin(wave_phase);
    let exp_contour = clamp(1.0 - sharpness * 0.45, 0.45, 1.35);
    let contoured_wave = sign(raw_wave) * pow(abs(raw_wave), exp_contour);

    let treble_ripple = sin(u_param * TAU * (5.0 + 7.0 * treble_dom) - u.time * 3.2 * tempo_rate + rf)
        * (0.015 + 0.11 * treble_dom + 0.05 * pulse);

    let x3 = sin(s * 0.55) * span_x
        + cos(wave_phase * 0.7) * span_x * (0.28 + 0.14 * intensity)
        + treble_ripple * span_x * 0.30;
    let y3 = contoured_wave * span_y * (0.54 + 0.34 * energy)
        + cos(s * freq_b - u.time * 1.0 + rf) * span_y * (0.16 + 0.16 * u.mid)
        + treble_ripple * span_y * 0.35;
    let z3 = sin(s * 0.85 + u.time * 0.95 + rf * 1.9) * depth_scale * 0.68
        + contoured_wave * depth_scale * (0.24 + 0.12 * bass_dom);

    let x1 = x3 * cyaw + z3 * syaw;
    let z1 = -x3 * syaw + z3 * cyaw;
    let y2 = y3 * cpitch - z1 * spitch;
    let z2 = y3 * spitch + z1 * cpitch;
    let rx = x1 * croll - y2 * sroll;
    let ry = x1 * sroll + y2 * croll;
    let rz = z2 + camera_push;

    let denom = max(fov + rz + depth_scale * 0.85, depth_scale * 0.35);
    let persp = clamp(fov / denom, 0.32, 2.20);
    let px = center_x + rx * persp;
    let py = center_y + ry * persp;

    let depth_shade = clamp((1.0 - clamp(rz / (depth_scale * 1.4), -0.6, 0.9)) * 0.65 + 0.25, 0.20, 1.0);
    let end_taper = pow(sin(u_param * PI), 0.80);

    let palette_shift = mix(0.88, 0.56, treble_dom) - bass_dom * 0.08;
    let base_hue = select(palette_shift + intensity * 0.16, 0.52 + melodic * 0.14, melodic > intensity * 0.85);
    let seg_hue = fract(base_hue + r_norm * 0.18 + u_param * (0.16 + 0.12 * treble_dom) + u.time * 0.045);
    let lit = clamp(0.56 * (0.75 + 0.38 * depth_shade) + treble_dom * 0.08, 0.25, 0.78);
    let col = hsl_to_rgb(seg_hue, 0.88, lit);

    let bass_thick = 1.0 + bass_dom * 0.75 + pulse * 0.35;
    let half_w = (2.0 + 5.0 * (0.25 * energy + 0.40 * intensity + 0.35 * bass_dom))
        * bass_thick
        * (0.4 + 0.6 * end_taper);

    let gate = select(0.0, 1.0, energy > 0.004 && presence > 0.01);
    let alpha = clamp(energy, 0.0, 1.0) * presence * end_taper * (0.30 + 0.55 * depth_shade) * gate;

    samples_rw[gid.x] = RibbonSample(px, py, half_w, alpha, col.r, col.g, col.b, 0.0);
}

// 2. Ribbon vertex & fragment shaders (reads `samples_ro` in vertex stage without VERTEX_WRITABLE_STORAGE)
@vertex
fn vs_ribbon(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> RibbonOut {
    let segs_per_ribbon = POINTS_PER_RIBBON - 1u;
    let r_idx = iid / segs_per_ribbon;
    let s_idx = iid % segs_per_ribbon;
    let idx0 = r_idx * POINTS_PER_RIBBON + s_idx;
    let idx1 = idx0 + 1u;

    let s0 = samples_ro[idx0];
    let s1 = samples_ro[idx1];

    let p0 = vec2<f32>(s0.x, s0.y);
    let p1 = vec2<f32>(s1.x, s1.y);
    let delta = p1 - p0;
    let len = max(length(delta), 0.001);
    let perp = vec2<f32>(-delta.y / len, delta.x / len);

    var corner_pos = p0;
    var corner_col = vec4<f32>(s0.r, s0.g, s0.b, s0.alpha);
    switch (vid % 6u) {
        case 0u: {
            corner_pos = p0 + perp * s0.half_w;
            corner_col = vec4<f32>(s0.r, s0.g, s0.b, s0.alpha);
        }
        case 1u: {
            corner_pos = p0 - perp * s0.half_w;
            corner_col = vec4<f32>(s0.r, s0.g, s0.b, s0.alpha);
        }
        case 2u: {
            corner_pos = p1 + perp * s1.half_w;
            corner_col = vec4<f32>(s1.r, s1.g, s1.b, s1.alpha);
        }
        case 3u: {
            corner_pos = p1 + perp * s1.half_w;
            corner_col = vec4<f32>(s1.r, s1.g, s1.b, s1.alpha);
        }
        case 4u: {
            corner_pos = p0 - perp * s0.half_w;
            corner_col = vec4<f32>(s0.r, s0.g, s0.b, s0.alpha);
        }
        default: {
            corner_pos = p1 - perp * s1.half_w;
            corner_col = vec4<f32>(s1.r, s1.g, s1.b, s1.alpha);
        }
    }

    let ndc_x = (corner_pos.x / u.width) * 2.0 - 1.0;
    let ndc_y = 1.0 - (corner_pos.y / u.height) * 2.0;

    var out: RibbonOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.color = corner_col;
    return out;
}

@fragment
fn fs_ribbon(in: RibbonOut) -> @location(0) vec4<f32> {
    return in.color;
}

// 3. Feedback trail & present passes
@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QuadOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: QuadOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
    return out;
}

@fragment
fn fs_feedback(in: QuadOut) -> @location(0) vec4<f32> {
    let center = vec2<f32>(0.5, 0.5);
    let offset = in.uv - center;

    let energy = clamp(u.energy, 0.0, 1.35);
    let intensity = clamp(u.intensity, 0.0, 1.5);
    let melodic = clamp(u.melodic, 0.0, 1.0);
    let pulse = clamp(u.beat_pulse, 0.0, 1.0);
    let tempo_rate = clamp(u.tempo, 0.45, 1.75);
    let bass_dom = clamp(-u.balance, 0.0, 1.0);
    let treble_dom = clamp(u.balance, 0.0, 1.0);
    let audio_active = clamp(energy, 0.0, 1.0);

    let zoom = mix(1.0, 1.003 + intensity * 0.006 + bass_dom * 0.004 + pulse * 0.003, audio_active);
    let swirl_amt = (0.007 + 0.006 * bass_dom)
        * mix(0.35, 1.75, clamp(intensity, 0.0, 1.2))
        * mix(1.0, 0.55, melodic)
        * tempo_rate
        * audio_active;
    let angle = swirl_amt * sin(u.time * 0.55);
    let cs = cos(angle);
    let sn = sin(angle);
    let rotated = vec2<f32>(
        offset.x * cs - offset.y * sn,
        offset.x * sn + offset.y * cs
    );
    let flow_drift = vec2<f32>(
        cos(u.time * 0.35) * (0.0016 + 0.0012 * treble_dom),
        sin(u.time * 0.28) * (0.0012 + 0.0012 * treble_dom)
    ) * audio_active;
    let sample_uv = center + rotated / zoom - flow_drift;

    var trail_rgb = BG_COLOR;
    if (sample_uv.x >= 0.0 && sample_uv.x <= 1.0 && sample_uv.y >= 0.0 && sample_uv.y <= 1.0) {
        let prev = textureSample(prev_tex, tex_sampler, sample_uv).rgb;
        let active_decay = clamp(ACTIVE_DECAY_BASE - intensity * 0.012 + (tempo_rate - 1.0) * 0.01, 0.88, 0.96);
        let decay = mix(SILENT_DECAY, active_decay, audio_active);
        trail_rgb = mix(BG_COLOR, prev, decay);
        if (max(trail_rgb.r, max(trail_rgb.g, trail_rgb.b)) < 0.007) {
            trail_rgb = BG_COLOR;
        }
    }

    return vec4<f32>(clamp(trail_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_present(in: QuadOut) -> @location(0) vec4<f32> {
    let col = textureSample(prev_tex, tex_sampler, in.uv);
    return vec4<f32>(col.rgb, 1.0);
}