//! WGSL shaders for Sagittarius Engine's Clean Stylized PBR Forward+ pipeline (`wgpu 23` / `naga`).
//!
//! All shaders avoid non-uniform derivative / shadow-comparison calls and match the exact
//! `#[repr(C)]` vertex and uniform layouts defined in `sag_assets::ProxyVertex` and `wgpu_renderer`.

/// Stylized PBR Forward+ shader:
/// - Directional sun with 3x3 PCF shadow map lookup
/// - Sky/ground hemisphere ambient lighting
/// - Up to 32 active dynamic point lights in a 16-byte-aligned uniform buffer
/// - Procedural triplanar 1m world-space grid overlay for parametric proxies (`is_proxy != 0`)
/// - Distance exponential fog
/// - Director Information Bridge Fresnel rim highlight (`highlight_mode` 1..=4)
/// - ACES filmic tonemapping (linear output into hardware sRGB render target)
pub const PBR_FORWARD_PLUS_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_far: vec4<f32>,
    fog_color_density: vec4<f32>,
    grid_params: vec4<f32>,
}

struct PointLightGpu {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
}

struct PointLightBuffer {
    count_pad: vec4<u32>,
    lights: array<PointLightGpu, 32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<uniform> point_lights: PointLightBuffer;

@group(0) @binding(2)
var shadow_map: texture_depth_2d;

@group(0) @binding(3)
var shadow_sampler: sampler_comparison;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct InstanceIn {
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
    @location(8) entity_pick_id: u32,
    @location(9) highlight_mode: u32,
    @location(10) is_proxy: u32,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) highlight_mode: u32,
    @location(5) @interpolate(flat) is_proxy: u32,
    @location(6) light_space_pos: vec4<f32>,
}

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VertexOut {
    let model = mat4x4<f32>(
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    );

    let world_pos4 = model * vec4<f32>(v.position, 1.0);
    let world_pos = world_pos4.xyz;

    // Cofactor matrix of upper 3x3 handles non-uniform scaling cleanly.
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let normal_mat = mat3x3<f32>(
        cross(c1, c2),
        cross(c2, c0),
        cross(c0, c1),
    );
    let det = dot(c0, cross(c1, c2));
    let raw_n = normal_mat * v.normal;
    let len_n = length(raw_n);
    var world_normal = vec3<f32>(0.0, 1.0, 0.0);
    if (len_n > 1e-6) {
        let sign_det = select(1.0, -1.0, det < 0.0);
        world_normal = (raw_n / len_n) * sign_det;
    }

    var out: VertexOut;
    out.clip_pos = frame.view_proj * world_pos4;
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = v.uv;
    out.color = v.color;
    out.highlight_mode = inst.highlight_mode;
    out.is_proxy = inst.is_proxy;
    out.light_space_pos = frame.light_view_proj * world_pos4;
    return out;
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    return f0 + (vec3<f32>(1.0) - f0) * m5;
}

fn evaluate_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h_raw = v + l;
    let h_len = length(h_raw);
    let h = select(n, h_raw / max(h_len, 1e-6), h_len > 1e-6);

    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let ndf = distribution_ggx(n_dot_h, roughness);
    let geo = geometry_smith(n_dot_v, n_dot_l, roughness);
    let f = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * geo * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = kd * albedo / 3.14159265;
    return (diff + spec) * radiance * n_dot_l;
}

fn grid_line_2d(coord: vec2<f32>, scale: f32) -> f32 {
    let scaled = coord / max(scale, 0.05);
    let fw = max(fwidth(scaled), vec2<f32>(1e-4));
    let grid = abs(fract(scaled - 0.5) - 0.5) / fw;
    let line = min(grid.x, grid.y);
    return 1.0 - clamp(line, 0.0, 1.0);
}

fn triplanar_grid_factor(world_pos: vec3<f32>, world_normal: vec3<f32>, grid_scale: f32) -> f32 {
    let an = abs(world_normal);
    let weights_raw = an * an * an * an;
    let w_sum = max(weights_raw.x + weights_raw.y + weights_raw.z, 1e-5);
    let w = weights_raw / w_sum;

    let major_x = grid_line_2d(world_pos.yz, grid_scale);
    let major_y = grid_line_2d(world_pos.xz, grid_scale);
    let major_z = grid_line_2d(world_pos.xy, grid_scale);
    let major = major_x * w.x + major_y * w.y + major_z * w.z;

    let sub_scale = grid_scale * 0.25;
    let minor_x = grid_line_2d(world_pos.yz, sub_scale);
    let minor_y = grid_line_2d(world_pos.xz, sub_scale);
    let minor_z = grid_line_2d(world_pos.xy, sub_scale);
    let minor = minor_x * w.x + minor_y * w.y + minor_z * w.z;

    return clamp(major * 0.85 + minor * 0.22, 0.0, 1.0);
}

fn sample_shadow_pcf(light_space_pos: vec4<f32>, n_dot_l: f32) -> f32 {
    let inv_w = 1.0 / max(abs(light_space_pos.w), 1e-5);
    let ndc = light_space_pos.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let bias = max(0.0022 * (1.0 - n_dot_l), 0.0005);
    let depth = clamp(ndc.z - bias, 0.0, 1.0);

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
    let texel = 1.0 / 2048.0;

    var sum = 0.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel;
            let sample_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
            sum = sum + textureSampleCompare(shadow_map, shadow_sampler, sample_uv, depth);
        }
    }
    return select(1.0, sum / 9.0, in_bounds);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n_len = length(in.world_normal);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal / max(n_len, 1e-6), n_len > 1e-6);

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / max(dist, 1e-6), dist > 1e-6);

    // Evaluate triplanar 1m grid in uniform control flow, then gate by is_proxy.
    let grid_val = triplanar_grid_factor(in.world_pos, n, frame.grid_params.x);
    let proxy_mask = select(0.0, 1.0, in.is_proxy != 0u);
    let grid_strength = frame.grid_params.y * proxy_mask;

    var albedo = in.color.rgb;
    let grid_tint = mix(albedo * 0.72, albedo * 1.28 + vec3<f32>(0.05), 0.35);
    albedo = mix(albedo, grid_tint, grid_val * grid_strength);

    let roughness = mix(0.56, 0.68, proxy_mask);
    let metallic = mix(0.10, 0.04, proxy_mask);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Primary directional sun + 3x3 PCF shadow
    let sun_dir_len = length(frame.sun_dir_intensity.xyz);
    let sun_travel = select(
        normalize(vec3<f32>(-0.45, -0.82, -0.35)),
        frame.sun_dir_intensity.xyz / max(sun_dir_len, 1e-6),
        sun_dir_len > 1e-6,
    );
    let l_sun = -sun_travel;
    let n_dot_sun = max(dot(n, l_sun), 0.0);
    let shadow_vis = sample_shadow_pcf(in.light_space_pos, n_dot_sun);
    let sun_radiance = frame.sun_color_far.rgb * frame.sun_dir_intensity.w * shadow_vis;

    var lo = evaluate_pbr_light(n, v, l_sun, sun_radiance, albedo, roughness, metallic, f0);

    // Clustered/binned dynamic point lights (up to 32)
    let light_count = min(point_lights.count_pad.x, 32u);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let pl = point_lights.lights[i];
        let to_light = pl.pos_radius.xyz - in.world_pos;
        let d2 = dot(to_light, to_light);
        let radius = max(pl.pos_radius.w, 0.05);
        if (d2 < radius * radius) {
            let d = sqrt(max(d2, 1e-6));
            let l_dir = to_light / d;
            let ratio = d / radius;
            let ratio2 = ratio * ratio;
            let window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
            let atten = (window * window) / (d2 + 1.0);
            let radiance = pl.color_intensity.rgb * pl.color_intensity.w * atten;
            lo = lo + evaluate_pbr_light(n, v, l_dir, radiance, albedo, roughness, metallic, f0);
        }
    }

    // Hemisphere sky/ground ambient
    let sky_col = vec3<f32>(0.52, 0.66, 0.88);
    let ground_col = vec3<f32>(0.18, 0.17, 0.16);
    let hemi = mix(ground_col, sky_col, n.y * 0.5 + 0.5);
    let ambient = hemi * albedo * frame.grid_params.z;

    var color = ambient + lo;

    // Distance exponential fog
    let fog_density = max(frame.fog_color_density.w, 0.0);
    let fog_arg = dist * fog_density;
    let fog_factor = exp(-(fog_arg * fog_arg));
    color = mix(frame.fog_color_density.rgb, color, clamp(fog_factor, 0.0, 1.0));

    // Director Information Bridge Fresnel rim highlight
    if (in.highlight_mode != 0u) {
        let ndv = clamp(dot(n, v), 0.0, 1.0);
        let rim = pow(max(1.0 - ndv, 1e-4), 2.4);
        var hl_color = vec3<f32>(0.15, 0.90, 1.00); // 1: Selected (Cyan)
        if (in.highlight_mode == 2u) {
            hl_color = vec3<f32>(0.16, 0.92, 0.52); // 2: UnreviewedAdded (Emerald)
        } else if (in.highlight_mode == 3u) {
            hl_color = vec3<f32>(1.00, 0.68, 0.14); // 3: UnreviewedModified (Amber)
        } else if (in.highlight_mode == 4u) {
            hl_color = vec3<f32>(1.00, 0.86, 0.25); // 4: HumanLocked (Gold)
        }
        color = color + hl_color * (0.14 + rim * 1.15);
    }

    let mapped = aces_tonemap(color);
    return vec4<f32>(mapped, in.color.a);
}
"#;

/// Depth-only directional shadow map vertex shader.
pub const SHADOW_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_far: vec4<f32>,
    fog_color_density: vec4<f32>,
    grid_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct InstanceIn {
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
    @location(8) entity_pick_id: u32,
    @location(9) highlight_mode: u32,
    @location(10) is_proxy: u32,
}

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    );
    return frame.light_view_proj * model * vec4<f32>(v.position, 1.0);
}
"#;

/// Semantic Entity-ID pass rendering flat `u32` pick IDs into an `R32Uint` target.
///
/// Powers both interactive mouse GPU picking (`pick_entity_at`) and Agent Vision `semantic_id`.
pub const ID_PICK_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_far: vec4<f32>,
    fog_color_density: vec4<f32>,
    grid_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct InstanceIn {
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
    @location(8) entity_pick_id: u32,
    @location(9) highlight_mode: u32,
    @location(10) is_proxy: u32,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) pick_id: u32,
}

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VertexOut {
    let model = mat4x4<f32>(
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    );
    var out: VertexOut;
    out.clip_pos = frame.view_proj * model * vec4<f32>(v.position, 1.0);
    out.pick_id = inst.entity_pick_id;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) u32 {
    return in.pick_id;
}
"#;

/// Translucent volume box, navmesh grid, and collision wireframe overlay shader.
pub const WIREFRAME_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_far: vec4<f32>,
    fog_color_density: vec4<f32>,
    grid_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct WireVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
}

struct WireVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(v: WireVertexIn) -> WireVertexOut {
    var out: WireVertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(v.position, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: WireVertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

/// Offscreen linear depth visualization shader for Agent Vision `depth.png` pass.
///
/// Outputs normalized linear depth (`0.0` at near plane, `1.0` at far plane) into a linear
/// `Rgba8Unorm` target so readback is 100% WebGPU-compliant on every backend.
pub const DEPTH_VISION_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_far: vec4<f32>,
    fog_color_density: vec4<f32>,
    grid_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct InstanceIn {
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
    @location(8) entity_pick_id: u32,
    @location(9) highlight_mode: u32,
    @location(10) is_proxy: u32,
}

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    );
    return frame.view_proj * model * vec4<f32>(v.position, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    let d = clamp(frag_coord.z, 0.0, 1.0);
    let near = max(frame.camera_pos.w, 1e-4);
    let far = max(frame.sun_color_far.w, near + 1e-3);
    let is_ortho = frame.grid_params.w;

    let z_persp = (near * far) / max(far - d * (far - near), 1e-4);
    let norm_persp = clamp((z_persp - near) / max(far - near, 1e-4), 0.0, 1.0);
    let norm_depth = mix(norm_persp, d, is_ortho);
    return vec4<f32>(norm_depth, norm_depth, norm_depth, 1.0);
}
"#;

/// Instanced 2D orthographic sprite quad batcher shader (`SpriteInstance2D`).
pub const SPRITE_2D_WGSL: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_far: vec4<f32>,
    fog_color_density: vec4<f32>,
    grid_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct SpriteInstanceIn {
    @location(0) pos_scale: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) z_layer: f32,
}

struct SpriteVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: SpriteInstanceIn) -> SpriteVertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5,  0.5),
    );
    let local = corners[vid % 6u];
    let world = vec3<f32>(
        inst.pos_scale.x + local.x * inst.pos_scale.z,
        inst.pos_scale.y + local.y * inst.pos_scale.w,
        inst.z_layer,
    );

    var out: SpriteVertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.color = inst.color;
    return out;
}

@fragment
fn fs_main(in: SpriteVertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;
