//! Sagittarius Engine Gameplay Plugin SDK (`sag-sdk`).
//!
//! Designed to compile cleanly on **both** native targets (`x86_64-pc-windows-msvc`, Linux, macOS)
//! and `wasm32-unknown-unknown` with zero OS-specific dependencies (`TDD-004` & `TDD-006`).
//!
//! Provides:
//! - Lifetime-free procedural macros (`#[sag_component]`, `#[sag_config]`, `#[sag_system]`, `#[sag_plugin]`)
//! - Closed `ReplicationMode`, `#[quantize]` bit-packing `QuantizeCodec`, `#[range]`, and `#[renamed_from]` schemas
//! - 24-byte `InputFrame` and per-pawn `PawnInputState`
//! - Pure-Rust `libm`-backed deterministic simulation math (`sag_sdk::math`)
//! - Stateless `SagPlugin` & Zero-Encode L1-Hot `SagColumnView` 64 KiB Chunk Window ABI (`export_sag_plugin!`)
//! - Legacy v1 `EntityBatchRow` / `SagBatchPlugin` compatibility shims

extern crate self as sag_sdk;

pub use bytemuck::{self, Pod, Zeroable};
pub use glam;
pub use sag_sdk_macros::{sag_component, sag_config, sag_plugin, sag_system};
pub use serde;
pub use serde_json;

/// Action bitmask: player dash input triggered.
pub const ACTION_DASH: u32 = 1 << 0;
/// Action bitmask: player jump input triggered.
pub const ACTION_JUMP: u32 = 1 << 1;
/// Action bitmask: player fire/primary attack input triggered.
pub const ACTION_FIRE: u32 = 1 << 2;
/// Action bitmask: contextual interact / vehicle possess request.
pub const ACTION_INTERACT: u32 = 1 << 3;
/// Action bitmask: crouch / slide.
pub const ACTION_CROUCH: u32 = 1 << 4;
/// Action bitmask: sprint.
pub const ACTION_SPRINT: u32 = 1 << 5;

/// Pure-Rust `libm` deterministic math helpers identical across native & `wasm32-unknown-unknown`.
pub mod math {
    #[inline]
    pub fn sin_f32(rad: f32) -> f32 {
        libm::sinf(rad)
    }

    #[inline]
    pub fn cos_f32(rad: f32) -> f32 {
        libm::cosf(rad)
    }

    #[inline]
    pub fn sin_cos_f32(rad: f32) -> (f32, f32) {
        libm::sincosf(rad)
    }

    #[inline]
    pub fn acos_f32(x: f32) -> f32 {
        libm::acosf(x.clamp(-1.0, 1.0))
    }

    #[inline]
    pub fn atan2_f32(y: f32, x: f32) -> f32 {
        libm::atan2f(y, x)
    }

    #[inline]
    pub fn sqrt_f32(x: f32) -> f32 {
        libm::sqrtf(x)
    }

    #[inline]
    pub fn vec3_normalize_or_fallback(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
        let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if !len_sq.is_finite() || len_sq <= 1e-6 {
            return fallback;
        }
        let inv = 1.0 / libm::sqrtf(len_sq);
        [v[0] * inv, v[1] * inv, v[2] * inv]
    }

    #[inline]
    pub fn canonicalize_f32(v: f32) -> f32 {
        if v == 0.0 {
            0.0
        } else if v.is_nan() {
            f32::from_bits(0x7FC0_0000)
        } else {
            v
        }
    }
}

/// Deterministic FNV-1a / BLAKE-lite 32-bit `const fn` identifier hash for zero-alloc column/config matching.
#[inline]
pub const fn fnv1a_u32(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut hash: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u32;
        hash = hash.wrapping_mul(0x0100_0193);
        i += 1;
    }
    hash
}

// =============================================================================
// Closed Replication Grammar, Field Schemas & Quantize Bit-Packing (`TDD-004` / `TDD-006`)
// =============================================================================

/// Closed compile-time validated replication policy (`XDRIFT-14`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReplicationMode {
    #[default]
    None,
    ServerOnly,
    OwnerOnly,
    OwnerPredicted,
    ServerAuthoritative,
}

/// Field-level bit quantization specification emitted by `#[quantize(...)]`.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum QuantizeSpec {
    Range { bits: u8, min: f64, max: f64 },
    SmallestThree { bits_per_comp: u8 },
}

/// Runtime schema descriptor for a single field on a component or config struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct FieldMeta {
    /// Canonical Rust field identifier (or tuple index string for tuple structs).
    pub name: &'static str,
    /// Canonical Rust type name string.
    pub ty: &'static str,
}

/// Extended binary & validation descriptor emitted by `sag-sdk-macros` (`offset_of!` + `#[range]` + `#[renamed_from]` + `#[quantize]`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FieldSchemaMeta {
    pub name: &'static str,
    pub ty: &'static str,
    pub byte_offset: u16,
    pub byte_size: u16,
    pub range: Option<(f64, f64)>,
    pub renamed_from: Option<&'static str>,
    pub quantize: Option<QuantizeSpec>,
}

/// Owned serializable field schema carried in `PluginManifestDto` across the WASM boundary.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PluginFieldDecl {
    pub name: String,
    pub ty: String,
    pub byte_offset: u16,
    pub byte_size: u16,
    pub range: Option<(f64, f64)>,
    pub renamed_from: Option<String>,
    pub quantize: Option<QuantizeSpec>,
}

impl From<FieldSchemaMeta> for PluginFieldDecl {
    fn from(m: FieldSchemaMeta) -> Self {
        Self {
            name: m.name.to_string(),
            ty: m.ty.to_string(),
            byte_offset: m.byte_offset,
            byte_size: m.byte_size,
            range: m.range,
            renamed_from: m.renamed_from.map(str::to_string),
            quantize: m.quantize,
        }
    }
}

/// Runtime reflection metadata generated by `#[sag_component(...)]`.
pub trait SagComponentMeta {
    /// Type name of the ECS component.
    const COMPONENT_NAME: &'static str;
    /// Monotonic schema version used by `sag-world` live migration.
    const SCHEMA_VERSION: u32;
    /// Network replication policy string.
    const REPLICATE_POLICY: &'static str;
    /// Validated v2.0 [`ReplicationMode`].
    const REPLICATION_MODE: ReplicationMode = ReplicationMode::None;

    /// Returns deterministic, declaration-order field descriptors for schema diffing.
    fn field_descriptors() -> Vec<FieldMeta>;

    /// Returns binary layout offsets, `#[range]` bounds, `#[renamed_from]`, and `#[quantize]` specs.
    fn field_schemas() -> Vec<FieldSchemaMeta> {
        Vec::new()
    }
}

/// Runtime reflection metadata generated by `#[sag_config(...)]`.
pub trait SagConfigMeta {
    /// Type name of the configuration struct.
    const CONFIG_NAME: &'static str = "";
    /// Relative asset path to the RON config file (e.g. `"configs/dash.ron"`).
    const CONFIG_PATH: &'static str;

    /// Returns declaration-order field descriptors for editor / AI inspection.
    fn field_descriptors() -> Vec<FieldMeta> {
        Vec::new()
    }

    /// Returns binary layout offsets and `#[range(min..max)]` bounds for `BakedConfigTable` & UI validation.
    fn field_schemas() -> Vec<FieldSchemaMeta> {
        Vec::new()
    }
}

/// Descriptor emitted by `#[sag_system(...)]` as `<fn_name>_descriptor() -> SystemMeta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SystemMeta {
    /// Function name of the system.
    pub name: &'static str,
    /// Scheduler execution group (e.g. `"FixedSimPlugins"`).
    pub group: &'static str,
    /// Components or resources read by the system.
    pub reads: &'static [&'static str],
    /// Components or resources mutated by the system.
    pub writes: &'static [&'static str],
}

/// Extended DAG descriptor emitted as `<fn_name>_dag_descriptor() -> SystemDagMeta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SystemDagMeta {
    pub name: &'static str,
    pub group: &'static str,
    pub reads: &'static [&'static str],
    pub writes: &'static [&'static str],
    pub without: &'static [&'static str],
    pub before: &'static [&'static str],
    pub after: &'static [&'static str],
}

/// Metadata generated by `#[sag_plugin]` on plugin entry structs.
pub trait SagPluginMeta {
    /// Human-readable plugin name.
    const PLUGIN_NAME: &'static str;
    /// Semantic version string of the plugin.
    const PLUGIN_VERSION: &'static str;
}

/// Unaligned bit-level packet writer for `#[quantize(...)]` component wire codecs.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        self.bit_len
    }

    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn write_bits(&mut self, value: u32, bits: u8) {
        let b = bits.min(32);
        for i in 0..b {
            let bit = (value >> i) & 1;
            let byte_idx = self.bit_len >> 3;
            let bit_idx = self.bit_len & 7;
            if byte_idx >= self.bytes.len() {
                self.bytes.push(0);
            }
            self.bytes[byte_idx] |= (bit as u8) << bit_idx;
            self.bit_len += 1;
        }
    }

    pub fn pack_f32_range(&mut self, val: f32, min: f32, max: f32, bits: u8) {
        let clamped = if val.is_finite() {
            val.clamp(min, max)
        } else {
            min
        };
        let max_int = (1u32 << bits) - 1;
        let span = (max - min).max(1e-9);
        let norm = ((clamped - min) / span).clamp(0.0, 1.0);
        let q = libm::roundf(norm * (max_int as f32)) as u32;
        self.write_bits(q.min(max_int), bits);
    }

    pub fn pack_quat_smallest_three(&mut self, q: glam::Quat, bits_per_comp: u8) {
        let raw = q.to_array();
        let len_sq = raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3];
        let mut arr = if len_sq.is_finite() && len_sq > 1e-12 {
            let inv = 1.0 / math::sqrt_f32(len_sq);
            [raw[0] * inv, raw[1] * inv, raw[2] * inv, raw[3] * inv]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        let mut largest_idx = 0usize;
        let mut largest_abs = libm::fabsf(arr[0]);
        for (i, &c) in arr.iter().enumerate().skip(1) {
            let a = libm::fabsf(c);
            if a > largest_abs {
                largest_abs = a;
                largest_idx = i;
            }
        }
        if arr[largest_idx] < 0.0 {
            for c in &mut arr {
                *c = -*c;
            }
        }
        self.write_bits(largest_idx as u32, 2);
        let inv_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        for (i, &c) in arr.iter().enumerate() {
            if i != largest_idx {
                self.pack_f32_range(c, -inv_sqrt2, inv_sqrt2, bits_per_comp);
            }
        }
    }
}

/// Unaligned bit-level packet reader for `#[quantize(...)]` component wire codecs.
pub struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    pub fn read_bits(&mut self, bits: u8) -> Option<u32> {
        let b = bits.min(32) as usize;
        if self.bit_pos + b > self.bytes.len() * 8 {
            return None;
        }
        let mut out = 0u32;
        for i in 0..b {
            let byte_idx = self.bit_pos >> 3;
            let bit_idx = self.bit_pos & 7;
            let bit = (self.bytes[byte_idx] >> bit_idx) & 1;
            out |= (bit as u32) << i;
            self.bit_pos += 1;
        }
        Some(out)
    }

    pub fn unpack_f32_range(&mut self, min: f32, max: f32, bits: u8) -> Option<f32> {
        let q = self.read_bits(bits)?;
        let max_int = ((1u32 << bits) - 1).max(1) as f32;
        Some(min + (q as f32 / max_int) * (max - min))
    }

    pub fn unpack_quat_smallest_three(&mut self, bits_per_comp: u8) -> Option<glam::Quat> {
        let largest_idx = (self.read_bits(2)? as usize).min(3);
        let inv_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        let a = self.unpack_f32_range(-inv_sqrt2, inv_sqrt2, bits_per_comp)?;
        let b = self.unpack_f32_range(-inv_sqrt2, inv_sqrt2, bits_per_comp)?;
        let c = self.unpack_f32_range(-inv_sqrt2, inv_sqrt2, bits_per_comp)?;
        let sum_sq = a * a + b * b + c * c;
        let d = math::sqrt_f32((1.0 - sum_sq).max(0.0));

        let mut out = [0.0f32; 4];
        let mut small = [a, b, c].into_iter();
        for (i, slot) in out.iter_mut().enumerate() {
            if i == largest_idx {
                *slot = d;
            } else {
                *slot = small.next().unwrap_or(0.0);
            }
        }
        Some(glam::Quat::from_array(out))
    }
}

/// Trait implemented automatically by `#[sag_component]` when fields carry `#[quantize(...)]`.
pub trait QuantizeCodec: Sized {
    const QUANTIZED_BITS: usize;
    fn pack_quantized(&self, writer: &mut BitWriter);
    fn unpack_quantized(reader: &mut BitReader<'_>) -> Option<Self>;
}

// =============================================================================
// 24-Byte `InputFrame` & Per-Pawn `PawnInputState` (`TDD-004` / `TDD-006` / `XDRIFT-14`)
// =============================================================================

/// Canonical 24-byte quantized network & Multi-PIE player input frame (`#[repr(C)]`, zero padding).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, serde::Serialize, serde::Deserialize,
)]
pub struct InputFrame {
    pub tick: u32,
    pub interp_server_tick: u32,
    pub possession_seq: u32,
    pub action_bits: u32,
    pub move_x_i8: i8,
    pub move_y_i8: i8,
    pub move_z_i8: i8,
    pub ability_slot: u8,
    pub aim_yaw_u16: u16,
    pub aim_pitch_i16: i16,
}

impl InputFrame {
    pub const SIZE_BYTES: usize = 24;

    /// Quantizes normalized movement `[-1, 1]^3` and aim `[yaw_deg, pitch_deg]` into 24 bytes.
    pub fn from_move_and_aim(
        tick: u32,
        possession_seq: u32,
        action_bits: u32,
        move_xyz: [f32; 3],
        yaw_deg: f32,
        pitch_deg: f32,
    ) -> Self {
        let q_i8 = |v: f32| -> i8 {
            if !v.is_finite() {
                0
            } else {
                libm::roundf(v.clamp(-1.0, 1.0) * 127.0) as i8
            }
        };
        let norm_yaw = yaw_deg.rem_euclid(360.0) / 360.0;
        let aim_yaw_u16 = (libm::roundf(norm_yaw * 65535.0) as u32).min(65535) as u16;
        let clamped_pitch = pitch_deg.clamp(-90.0, 90.0) / 90.0;
        let aim_pitch_i16 = libm::roundf(clamped_pitch * 32767.0) as i16;

        Self {
            tick,
            interp_server_tick: 0,
            possession_seq,
            action_bits,
            move_x_i8: q_i8(move_xyz[0]),
            move_y_i8: q_i8(move_xyz[1]),
            move_z_i8: q_i8(move_xyz[2]),
            ability_slot: 0,
            aim_yaw_u16,
            aim_pitch_i16,
        }
    }

    /// Unpacks this quantized `InputFrame` into a deterministic [`PawnInputState`].
    pub fn to_pawn_input_state(&self, prev_action_bits: u32) -> PawnInputState {
        let inv_i8 = 1.0 / 127.0;
        let yaw_rad = (self.aim_yaw_u16 as f32 / 65535.0) * core::f32::consts::TAU;
        let pitch_rad = (self.aim_pitch_i16 as f32 / 32767.0) * core::f32::consts::FRAC_PI_2;
        PawnInputState {
            move_axis: [
                (self.move_x_i8 as f32 * inv_i8).clamp(-1.0, 1.0),
                (self.move_y_i8 as f32 * inv_i8).clamp(-1.0, 1.0),
                (self.move_z_i8 as f32 * inv_i8).clamp(-1.0, 1.0),
            ],
            action_bits: self.action_bits,
            prev_action_bits,
            aim_yaw_rad: yaw_rad,
            aim_pitch_rad: pitch_rad,
            possession_seq: self.possession_seq,
        }
    }
}

/// Per-pawn decoded input component populated at `FixedSimPre` from the owning `PlayerController` (`TDD-004`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, serde::Serialize, serde::Deserialize,
)]
pub struct PawnInputState {
    pub move_axis: [f32; 3],
    pub action_bits: u32,
    pub prev_action_bits: u32,
    pub aim_yaw_rad: f32,
    pub aim_pitch_rad: f32,
    pub possession_seq: u32,
}

impl PawnInputState {
    #[inline]
    pub const fn is_pressed(&self, mask: u32) -> bool {
        (self.action_bits & mask) == mask
    }

    #[inline]
    pub const fn just_pressed(&self, mask: u32) -> bool {
        (self.action_bits & mask) == mask && (self.prev_action_bits & mask) == 0
    }

    /// Computes normalized 3D wish direction rotated by `aim_yaw_rad` using `libm` deterministic math.
    pub fn wish_dir_3d(&self) -> glam::Vec3 {
        let mx = self.move_axis[0];
        let mz = self.move_axis[2];
        let len_sq = mx * mx + mz * mz;
        if !len_sq.is_finite() || len_sq <= 1e-6 {
            let (sy, cy) = math::sin_cos_f32(self.aim_yaw_rad);
            return glam::Vec3::new(sy, 0.0, cy);
        }
        let inv = 1.0 / math::sqrt_f32(len_sq);
        let nx = mx * inv;
        let nz = mz * inv;
        let (sy, cy) = math::sin_cos_f32(self.aim_yaw_rad);
        glam::Vec3::new(nx * cy + nz * sy, 0.0, -nx * sy + nz * cy)
    }
}

// =============================================================================
// Zero-Encode L1-Hot `SagColumnView` 64 KiB Chunk Window ABI (`TDD-004` §2 & §3)
// =============================================================================

/// Version identifier of the `SagColumnView` zero-encode window ABI.
pub const SAG_ABI_VERSION: u32 = 2;

/// Fixed 64 KiB L1-hot exchange window per sandboxed plugin instance (`TDD-004` §3.3).
pub const SAG_WINDOW_BYTES: usize = 65_536;

/// Header byte size (`320` bytes = `5 * 64`, guaranteeing Column 0 starts at 64-byte alignment!).
pub const SAG_WINDOW_HEADER_BYTES: usize = 320;

/// Maximum number of component columns queried simultaneously by a single system.
pub const SAG_MAX_SYSTEM_COLUMNS: usize = 16;

/// Column descriptor flag: column may be mutated by the guest system.
pub const FLAG_COL_WRITABLE: u16 = 1 << 0;

/// Column descriptor flag: column was mutably borrowed during `sag_system_exec` (host writes back!).
pub const FLAG_COL_WRITTEN: u16 = 1 << 1;

/// 16-byte descriptor mapping one `Pod` ECS column slice inside the 64 KiB exchange window.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SagColumnView {
    pub component_id: u16,
    pub flags: u16,
    pub elem_size: u32,
    pub guest_offset: u32,
    pub name_hash: u32,
}

/// 320-byte (`5 * 64B`) exchange window header placed at offset 0 of [`SagGuestWindow`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SagWindowHeader {
    pub abi_version: u32,
    pub row_count: u32,
    pub col_count: u32,
    pub fixed_dt: f32,
    pub tick: u64,
    pub world_seed: u64,
    pub config_offset: u32,
    pub config_len: u32,
    pub cmd_offset: u32,
    pub cmd_cap: u32,
    pub cmd_count: u32,
    pub _pad0: [u32; 3],
    pub columns: [SagColumnView; SAG_MAX_SYSTEM_COLUMNS],
}

impl Default for SagWindowHeader {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// 24-byte `#[repr(C)]` command record emitted by plugins into the window's command stream.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, serde::Serialize, serde::Deserialize,
)]
pub struct RawPluginCommand {
    pub kind: u32,
    pub arg_u32: u32,
    pub entity_raw: u64,
    pub vec_xyz: [f32; 3],
    pub _pad: u32,
}

impl RawPluginCommand {
    pub const KIND_DESPAWN: u32 = 1;
    pub const KIND_SPAWN_AT: u32 = 2;
    pub const KIND_EMIT_EVENT: u32 = 3;
}

/// Pointer + dirty-flag wrapper passed to `<fn_name>_exec_columns` across WASM, Dylib, and StaticNative.
#[repr(C)]
pub struct RawColBorrow {
    pub ptr: *mut u8,
    pub elem_size: usize,
    pub byte_cap: usize,
    pub writable: bool,
    pub written: bool,
}

impl RawColBorrow {
    /// Borrows an immutable typed slice `&[T]` of `row_count` elements.
    ///
    /// # Safety
    /// Caller guarantees `self.ptr` points to `row_count` valid, aligned elements of `T` with no mutable alias.
    #[inline]
    pub unsafe fn as_slice<'a, T: Pod>(&self, row_count: usize) -> &'a [T] {
        assert_eq!(
            core::mem::size_of::<T>(),
            self.elem_size,
            "column element size mismatch for `{}`",
            core::any::type_name::<T>()
        );
        if row_count == 0 {
            return &[];
        }
        assert!(row_count * self.elem_size <= self.byte_cap);
        assert_eq!((self.ptr as usize) % core::mem::align_of::<T>(), 0);
        unsafe { core::slice::from_raw_parts(self.ptr as *const T, row_count) }
    }

    /// Borrows a mutable typed slice `&mut [T]` of `row_count` elements and stamps `self.written = true`.
    ///
    /// # Safety
    /// Caller guarantees `self.ptr` points to `row_count` valid, aligned, uniquely borrowed elements of `T`.
    #[inline]
    pub unsafe fn as_slice_mut<'a, T: Pod>(&mut self, row_count: usize) -> &'a mut [T] {
        assert!(
            self.writable,
            "attempted mutable borrow of read-only column `{}`",
            core::any::type_name::<T>()
        );
        assert_eq!(
            core::mem::size_of::<T>(),
            self.elem_size,
            "column element size mismatch for `{}`",
            core::any::type_name::<T>()
        );
        self.written = true;
        if row_count == 0 {
            return &mut [];
        }
        assert!(row_count * self.elem_size <= self.byte_cap);
        assert_eq!((self.ptr as usize) % core::mem::align_of::<T>(), 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut T, row_count) }
    }
}

/// Verifies that no mutable [`RawColBorrow`] overlaps any other column in `cols`.
pub fn assert_disjoint_mut_borrows(cols: &[RawColBorrow]) {
    for i in 0..cols.len() {
        for j in (i + 1)..cols.len() {
            if (cols[i].writable || cols[j].writable) && cols[i].byte_cap > 0 && cols[j].byte_cap > 0 {
                let a0 = cols[i].ptr as usize;
                let a1 = a0.saturating_add(cols[i].byte_cap);
                let b0 = cols[j].ptr as usize;
                let b1 = b0.saturating_add(cols[j].byte_cap);
                assert!(
                    a1 <= b0 || b1 <= a0,
                    "aliasing mutable column slices detected at indices {i} and {j}"
                );
            }
        }
    }
}

/// Minimal 12-byte config directory entry inside the WASM/Native config slab: `(name_hash_u32, offset_u32, byte_len_u32)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ConfigSlabEntry {
    pub name_hash: u32,
    pub offset: u32,
    pub byte_len: u32,
}

/// Stateless execution context passed to every v2.0 `#[sag_system]` (`TDD-004` §2).
pub struct SagSystemCtx<'a> {
    row_count: usize,
    fixed_dt: f32,
    tick: u64,
    world_seed: u64,
    config_entries: &'a [ConfigSlabEntry],
    config_bytes: &'a [u8],
    commands: Vec<RawPluginCommand>,
}

impl<'a> SagSystemCtx<'a> {
    pub fn new(
        row_count: usize,
        fixed_dt: f32,
        tick: u64,
        world_seed: u64,
        config_entries: &'a [ConfigSlabEntry],
        config_bytes: &'a [u8],
    ) -> Self {
        Self {
            row_count,
            fixed_dt,
            tick,
            world_seed,
            config_entries,
            config_bytes,
            commands: Vec::new(),
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.row_count
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    #[inline]
    pub const fn fixed_dt(&self) -> f32 {
        self.fixed_dt
    }

    #[inline]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    #[inline]
    pub const fn world_seed(&self) -> u64 {
        self.world_seed
    }

    /// O(1) lookup of a `Pod` `#[sag_config]` struct from the baked config slab (falling back to `C::default()`).
    pub fn config<C: Pod + Default + SagConfigMeta>(&self) -> C {
        let file_part = C::CONFIG_PATH
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(C::CONFIG_PATH);
        let stripped = file_part.strip_suffix(".ron").unwrap_or(file_part);
        let stem = if stripped.is_empty() {
            C::CONFIG_NAME
        } else {
            stripped
        };
        let h_stem = fnv1a_u32(stem);
        let h_type = fnv1a_u32(C::CONFIG_NAME);

        for entry in self.config_entries {
            if entry.name_hash == h_stem || entry.name_hash == h_type {
                let start = entry.offset as usize;
                let end = start.saturating_add(entry.byte_len as usize);
                if let Some(slice) = self.config_bytes.get(start..end) {
                    if slice.len() == core::mem::size_of::<C>() {
                        return bytemuck::pod_read_unaligned::<C>(slice);
                    }
                }
            }
        }
        C::default()
    }

    /// Queues a structural despawn command to be applied deterministically at the stage barrier.
    pub fn despawn(&mut self, entity_raw: u64) {
        self.commands.push(RawPluginCommand {
            kind: RawPluginCommand::KIND_DESPAWN,
            arg_u32: 0,
            entity_raw,
            vec_xyz: [0.0; 3],
            _pad: 0,
        });
    }

    /// Queues a deterministic spawn command at `pos`.
    pub fn spawn_at(&mut self, archetype_tag: u32, pos: [f32; 3]) {
        self.commands.push(RawPluginCommand {
            kind: RawPluginCommand::KIND_SPAWN_AT,
            arg_u32: archetype_tag,
            entity_raw: 0,
            vec_xyz: pos,
            _pad: 0,
        });
    }

    /// Queues a gameplay event (`code`, `payload`).
    pub fn emit_event(&mut self, code: u32, payload: f32) {
        self.commands.push(RawPluginCommand {
            kind: RawPluginCommand::KIND_EMIT_EVENT,
            arg_u32: code,
            entity_raw: 0,
            vec_xyz: [payload, 0.0, 0.0],
            _pad: 0,
        });
    }

    pub fn take_commands(&mut self) -> Vec<RawPluginCommand> {
        core::mem::take(&mut self.commands)
    }
}

/// Serializable component declaration inside [`PluginManifestDto`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PluginComponentDecl {
    pub name: String,
    pub version: u32,
    pub byte_size: u32,
    pub byte_align: u32,
    pub replicate: ReplicationMode,
    pub fields: Vec<PluginFieldDecl>,
}

impl PluginComponentDecl {
    pub fn of<T: Pod + SagComponentMeta>() -> Self {
        Self {
            name: T::COMPONENT_NAME.to_string(),
            version: T::SCHEMA_VERSION,
            byte_size: core::mem::size_of::<T>() as u32,
            byte_align: core::mem::align_of::<T>() as u32,
            replicate: T::REPLICATION_MODE,
            fields: T::field_schemas().into_iter().map(Into::into).collect(),
        }
    }
}

/// Serializable config declaration inside [`PluginManifestDto`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PluginConfigDecl {
    pub name: String,
    pub path: String,
    pub byte_size: u32,
    pub fields: Vec<PluginFieldDecl>,
}

impl PluginConfigDecl {
    pub fn of<C: Pod + SagConfigMeta>() -> Self {
        Self {
            name: C::CONFIG_NAME.to_string(),
            path: C::CONFIG_PATH.to_string(),
            byte_size: core::mem::size_of::<C>() as u32,
            fields: C::field_schemas().into_iter().map(Into::into).collect(),
        }
    }
}

/// Serializable system declaration inside [`PluginManifestDto`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PluginSystemDecl {
    pub name: String,
    pub group: String,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub without: Vec<String>,
    pub before: Vec<String>,
    pub after: Vec<String>,
}

impl PluginSystemDecl {
    pub fn from_dag(meta: SystemDagMeta) -> Self {
        Self {
            name: meta.name.to_string(),
            group: meta.group.to_string(),
            reads: meta.reads.iter().map(|s| (*s).to_string()).collect(),
            writes: meta.writes.iter().map(|s| (*s).to_string()).collect(),
            without: meta.without.iter().map(|s| (*s).to_string()).collect(),
            before: meta.before.iter().map(|s| (*s).to_string()).collect(),
            after: meta.after.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

/// Complete schema + DAG manifest exported by every stateless v2.0 [`SagPlugin`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PluginManifestDto {
    pub abi_version: u32,
    pub plugin_name: String,
    pub plugin_version: String,
    pub components: Vec<PluginComponentDecl>,
    pub configs: Vec<PluginConfigDecl>,
    pub systems: Vec<PluginSystemDecl>,
}

/// **100% Stateless** v2.0 Gameplay Plugin trait (`TDD-004` §2, `D3` rollback-safe!).
///
/// Notice there is **no `&mut self` receiver**: plugins hold zero mutable static or instance
/// fields. All persistent gameplay state lives inside `#[sag_component]` ECS columns so CoW
/// snapshots, prediction rollback, and Multi-Window PIE never leak state!
pub trait SagPlugin: SagPluginMeta + Send + Sync + 'static {
    /// Declares all custom components, configs, and scheduled systems owned by this plugin.
    fn manifest() -> PluginManifestDto;

    /// Dispatches `system_idx` (`0..manifest().systems.len()`) over `cols` (`reads` followed by `writes`).
    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]);
}

/// C-ABI vtable exported by `NativeDylib` plugins (`sag_dylib_entry_v2`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SagDylibVtable {
    pub abi_version: u32,
    pub manifest_json_fn: extern "C" fn(*mut usize) -> *const u8,
    pub exec_system_fn: unsafe extern "C" fn(
        usize,
        usize,
        f32,
        u64,
        u64,
        *const ConfigSlabEntry,
        usize,
        *const u8,
        usize,
        *mut RawColBorrow,
        usize,
        *mut RawPluginCommand,
        usize,
    ) -> usize,
}

// =============================================================================
// Legacy v1 `EntityBatchRow` & `SagBatchPlugin` Compatibility Layer
// =============================================================================

/// Legacy v1 `#[repr(C)]` flat batch row (retained for v1 plugin/WAT test compatibility;
/// new plugins use [`SagPlugin`] + [`SagColumnView`]).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct EntityBatchRow {
    pub entity_id: u64,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub dash_remaining_cd: f32,
    pub dash_active_timer: f32,
    pub move_dir: [f32; 3],
    pub action_bits: u32,
    pub impulse_speed: f32,
    pub cooldown_sec: f32,
    pub dt: f32,
    pub dirty: u32,
}

impl EntityBatchRow {
    pub const SIZE_BYTES: usize = core::mem::size_of::<Self>();

    #[inline]
    pub const fn has_action(&self, mask: u32) -> bool {
        (self.action_bits & mask) == mask
    }

    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = 1;
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty != 0
    }
}

/// Legacy v1 batch plugin trait.
pub trait SagBatchPlugin: Send {
    fn name(&self) -> &'static str;
    fn tick_batch(&mut self, rows: &mut [EntityBatchRow]);
}

/// Internal runtime glue for `export_sag_plugin!` and `export_wasm_plugin!`.
#[doc(hidden)]
pub mod __private {
    use core::cell::UnsafeCell;

    use crate::{
        ConfigSlabEntry, EntityBatchRow, RawColBorrow, RawPluginCommand, SagBatchPlugin, SagPlugin,
        SagSystemCtx, SagWindowHeader, FLAG_COL_WRITABLE, FLAG_COL_WRITTEN, SAG_ABI_VERSION,
        SAG_WINDOW_BYTES, SAG_WINDOW_HEADER_BYTES,
    };

    #[repr(C, align(64))]
    pub struct AlignedGuestWindow(pub [u8; SAG_WINDOW_BYTES]);

    pub struct GuestWindowCell(pub UnsafeCell<AlignedGuestWindow>);
    // SAFETY: WASM linear memory execution is single-threaded per `wasmtime::Store`.
    unsafe impl Sync for GuestWindowCell {}

    impl GuestWindowCell {
        pub const fn new() -> Self {
            Self(UnsafeCell::new(AlignedGuestWindow([0u8; SAG_WINDOW_BYTES])))
        }

        #[inline]
        pub fn ptr(&self) -> *mut u8 {
            unsafe { (*self.0.get()).0.as_mut_ptr() }
        }
    }

    impl Default for GuestWindowCell {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct ManifestBytesCell(UnsafeCell<Option<Vec<u8>>>);
    unsafe impl Sync for ManifestBytesCell {}

    impl ManifestBytesCell {
        pub const fn new() -> Self {
            Self(UnsafeCell::new(None))
        }

        pub fn get_or_init<P: SagPlugin>(&self) -> &[u8] {
            unsafe {
                let slot = &mut *self.0.get();
                let bytes = slot.get_or_insert_with(|| {
                    serde_json::to_vec(&P::manifest()).unwrap_or_default()
                });
                bytes.as_slice()
            }
        }
    }

    impl Default for ManifestBytesCell {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Executes `P::exec_system(system_idx)` directly in-place over the 64 KiB `GuestWindowCell`.
    pub fn exec_guest_window<P: SagPlugin>(window_cell: &GuestWindowCell, system_idx: u32) -> u32 {
        let base_ptr = window_cell.ptr();
        // SAFETY: Single-threaded guest execution inside fixed 64 KiB aligned static buffer.
        let buf = unsafe { core::slice::from_raw_parts_mut(base_ptr, SAG_WINDOW_BYTES) };
        let mut header: SagWindowHeader =
            *bytemuck::from_bytes(&buf[..core::mem::size_of::<SagWindowHeader>()]);
        if header.abi_version != SAG_ABI_VERSION {
            return u32::MAX;
        }

        let row_count = header.row_count as usize;
        let col_count = (header.col_count as usize).min(header.columns.len());

        // Decode optional config directory + payload located at `[config_offset .. config_offset + config_len]`.
        let cfg_start = header.config_offset as usize;
        let cfg_end = cfg_start.saturating_add(header.config_len as usize);
        let (cfg_entries, cfg_payload): (&[ConfigSlabEntry], &[u8]) =
            if header.config_len >= 4 && cfg_end <= SAG_WINDOW_BYTES {
                let cfg_region = &buf[cfg_start..cfg_end];
                let entry_count =
                    u32::from_le_bytes([cfg_region[0], cfg_region[1], cfg_region[2], cfg_region[3]])
                        as usize;
                let dir_bytes = entry_count.saturating_mul(core::mem::size_of::<ConfigSlabEntry>());
                if 4 + dir_bytes <= cfg_region.len() {
                    let dir_slice = &cfg_region[4..4 + dir_bytes];
                    // Align check or copy small directory
                    let entries_vec_opt = bytemuck::try_cast_slice::<u8, ConfigSlabEntry>(dir_slice).ok();
                    if let Some(entries) = entries_vec_opt {
                        (entries, &cfg_region[4 + dir_bytes..])
                    } else {
                        (&[], &[])
                    }
                } else {
                    (&[], &[])
                }
            } else {
                (&[], &[])
            };

        let mut borrows = Vec::with_capacity(col_count);
        for view in header.columns.iter().copied().take(col_count) {
            let offset = view.guest_offset as usize;
            let elem_sz = view.elem_size as usize;
            let byte_cap = row_count.saturating_mul(elem_sz);
            if offset < SAG_WINDOW_HEADER_BYTES || offset.saturating_add(byte_cap) > SAG_WINDOW_BYTES
            {
                return u32::MAX;
            }
            borrows.push(RawColBorrow {
                ptr: unsafe { base_ptr.add(offset) },
                elem_size: elem_sz,
                byte_cap,
                writable: (view.flags & FLAG_COL_WRITABLE) != 0,
                written: false,
            });
        }

        let mut ctx = SagSystemCtx::new(
            row_count,
            header.fixed_dt,
            header.tick,
            header.world_seed,
            cfg_entries,
            cfg_payload,
        );
        P::exec_system(system_idx as usize, &mut ctx, &mut borrows);
        let cmds = ctx.take_commands();

        let mut written_cols = 0u32;
        for (c_idx, b) in borrows.iter().enumerate() {
            if b.written {
                header.columns[c_idx].flags |= FLAG_COL_WRITTEN;
                written_cols += 1;
            }
        }

        // Write emitted commands into `[cmd_offset .. cmd_offset + cmd_cap]`
        let cmd_sz = core::mem::size_of::<RawPluginCommand>();
        let cmd_start = header.cmd_offset as usize;
        let max_cmds = if cmd_sz > 0 && cmd_start <= SAG_WINDOW_BYTES {
            (header.cmd_cap as usize).min(SAG_WINDOW_BYTES - cmd_start) / cmd_sz
        } else {
            0
        };
        let written_cmds = cmds.len().min(max_cmds);
        for (i, cmd) in cmds.iter().take(written_cmds).enumerate() {
            let dst = cmd_start + i * cmd_sz;
            buf[dst..dst + cmd_sz].copy_from_slice(bytemuck::bytes_of(cmd));
        }
        header.cmd_count = written_cmds as u32;

        // Commit updated header back into offset 0 of window
        buf[..core::mem::size_of::<SagWindowHeader>()]
            .copy_from_slice(bytemuck::bytes_of(&header));
        written_cols
    }

    /// Dylib entry helper for `NativeDylib` mode: catches panics INSIDE the `.dll`'s own
    /// allocator/runtime (`usize::MAX` sentinel) so unwinding never crosses `extern "C"` (`nounwind`)!
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "C" fn dylib_exec_system<P: SagPlugin>(
        system_idx: usize,
        row_count: usize,
        fixed_dt: f32,
        tick: u64,
        world_seed: u64,
        cfg_entries_ptr: *const ConfigSlabEntry,
        cfg_entries_len: usize,
        cfg_bytes_ptr: *const u8,
        cfg_bytes_len: usize,
        cols_ptr: *mut RawColBorrow,
        cols_len: usize,
        cmd_out_ptr: *mut RawPluginCommand,
        cmd_out_cap: usize,
    ) -> usize {
        let run = || -> usize {
            let cfg_entries = if cfg_entries_ptr.is_null() || cfg_entries_len == 0 {
                &[]
            } else {
                unsafe { core::slice::from_raw_parts(cfg_entries_ptr, cfg_entries_len) }
            };
            let cfg_bytes = if cfg_bytes_ptr.is_null() || cfg_bytes_len == 0 {
                &[]
            } else {
                unsafe { core::slice::from_raw_parts(cfg_bytes_ptr, cfg_bytes_len) }
            };
            let cols = if cols_ptr.is_null() || cols_len == 0 {
                &mut []
            } else {
                unsafe { core::slice::from_raw_parts_mut(cols_ptr, cols_len) }
            };
            let mut ctx = SagSystemCtx::new(
                row_count,
                fixed_dt,
                tick,
                world_seed,
                cfg_entries,
                cfg_bytes,
            );
            P::exec_system(system_idx, &mut ctx, cols);
            let cmds = ctx.take_commands();
            let n = cmds.len().min(cmd_out_cap);
            if n > 0 && !cmd_out_ptr.is_null() {
                unsafe {
                    core::ptr::copy_nonoverlapping(cmds.as_ptr(), cmd_out_ptr, n);
                }
            }
            n
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                Ok(n) => n,
                Err(_) => usize::MAX,
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            run()
        }
    }

    // Legacy v1 helpers
    struct ScratchBufCell(UnsafeCell<Vec<u64>>);
    unsafe impl Sync for ScratchBufCell {}
    static SCRATCH_BUF: ScratchBufCell = ScratchBufCell(UnsafeCell::new(Vec::new()));

    pub fn wasm_scratch_alloc(bytes: u32) -> *mut u8 {
        let words = ((bytes as usize).saturating_add(7) / 8).max(1);
        unsafe {
            let buf = &mut *SCRATCH_BUF.0.get();
            if buf.len() < words {
                buf.resize(words, 0);
            }
            buf.as_mut_ptr() as *mut u8
        }
    }

    pub struct WasmPluginCell<P>(UnsafeCell<Option<P>>);
    unsafe impl<P> Sync for WasmPluginCell<P> {}

    impl<P> WasmPluginCell<P> {
        pub const fn new() -> Self {
            Self(UnsafeCell::new(None))
        }
    }

    impl<P> Default for WasmPluginCell<P> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<P: SagBatchPlugin + Default> WasmPluginCell<P> {
        #[allow(clippy::not_unsafe_ptr_arg_deref)]
        pub fn tick_raw(&self, ptr: *mut EntityBatchRow, count: u32) -> u32 {
            if ptr.is_null() || count == 0 {
                return 0;
            }
            unsafe {
                let rows = core::slice::from_raw_parts_mut(ptr, count as usize);
                let slot = &mut *self.0.get();
                let plugin = slot.get_or_insert_with(P::default);
                plugin.tick_batch(rows);
                rows.iter().filter(|row| row.dirty != 0).count() as u32
            }
        }
    }
}

/// Exports a stateless v2.0 [`SagPlugin`] across **all three** execution modes (`TDD-004` §6):
/// 1. `WasmSandbox` (`wasm32-unknown-unknown` 64 KiB `SagColumnView` window),
/// 2. `NativeDylib` (`cdylib` `sag_dylib_entry_v2`), and
/// 3. `StaticNative` (zero-copy Rust type registration).
#[macro_export]
macro_rules! export_sag_plugin {
    ($plugin_ty:ty) => {
        static __SAG_GUEST_WINDOW: $crate::__private::GuestWindowCell =
            $crate::__private::GuestWindowCell::new();
        static __SAG_MANIFEST_CELL: $crate::__private::ManifestBytesCell =
            $crate::__private::ManifestBytesCell::new();

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn sag_abi_version() -> u32 {
            $crate::SAG_ABI_VERSION
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn sag_window_ptr() -> *mut u8 {
            __SAG_GUEST_WINDOW.ptr()
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn sag_manifest_ptr() -> *const u8 {
            __SAG_MANIFEST_CELL.get_or_init::<$plugin_ty>().as_ptr()
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn sag_manifest_len() -> u32 {
            __SAG_MANIFEST_CELL.get_or_init::<$plugin_ty>().len() as u32
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn sag_system_exec(system_idx: u32) -> u32 {
            $crate::__private::exec_guest_window::<$plugin_ty>(&__SAG_GUEST_WINDOW, system_idx)
        }

        #[cfg(not(target_arch = "wasm32"))]
        #[no_mangle]
        pub extern "C" fn sag_dylib_entry_v2() -> $crate::SagDylibVtable {
            extern "C" fn manifest_json(out_len: *mut usize) -> *const u8 {
                let slice = __SAG_MANIFEST_CELL.get_or_init::<$plugin_ty>();
                if !out_len.is_null() {
                    unsafe {
                        *out_len = slice.len();
                    }
                }
                slice.as_ptr()
            }
            $crate::SagDylibVtable {
                abi_version: $crate::SAG_ABI_VERSION,
                manifest_json_fn: manifest_json,
                exec_system_fn: $crate::__private::dylib_exec_system::<$plugin_ty>,
            }
        }
    };
}

/// Legacy v1 `SagBatchPlugin` export macro (retained for v1 tests & gradual migration).
#[macro_export]
macro_rules! export_wasm_plugin {
    ($plugin_ty:ty) => {
        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn sag_alloc(bytes: u32) -> *mut u8 {
            $crate::__private::wasm_scratch_alloc(bytes)
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        #[allow(clippy::not_unsafe_ptr_arg_deref)]
        pub extern "C" fn sag_plugin_tick(
            ptr: *mut $crate::EntityBatchRow,
            count: u32,
        ) -> u32 {
            static INSTANCE: $crate::__private::WasmPluginCell<$plugin_ty> =
                $crate::__private::WasmPluginCell::new();
            INSTANCE.tick_raw(ptr, count)
        }

        #[cfg(not(target_arch = "wasm32"))]
        #[allow(dead_code)]
        pub fn create_plugin() -> ::std::boxed::Box<dyn $crate::SagBatchPlugin> {
            ::std::boxed::Box::new(<$plugin_ty as ::core::default::Default>::default())
        }
    };
}

/// Ergonomic prelude for gameplay plugins (`use sag_sdk::prelude::*;`).
pub mod prelude {
    pub use crate::{
        export_sag_plugin, export_wasm_plugin, BitReader, BitWriter, ConfigSlabEntry,
        EntityBatchRow, FieldMeta, FieldSchemaMeta, InputFrame, PawnInputState,
        PluginComponentDecl, PluginConfigDecl, PluginManifestDto, PluginSystemDecl, QuantizeCodec,
        QuantizeSpec, RawColBorrow, RawPluginCommand, ReplicationMode, SagBatchPlugin,
        SagColumnView, SagComponentMeta, SagConfigMeta, SagPlugin, SagPluginMeta, SagSystemCtx,
        SystemDagMeta, SystemMeta, ACTION_CROUCH, ACTION_DASH, ACTION_FIRE, ACTION_INTERACT,
        ACTION_JUMP, ACTION_SPRINT,
    };
    pub use bytemuck::{Pod, Zeroable};
    pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
    pub use sag_sdk_macros::*;
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use crate::prelude::*;
    use crate::{SAG_WINDOW_HEADER_BYTES, SagWindowHeader};

    #[sag_config(path = "configs/dash.ron")]
    #[repr(C)]
    #[derive(Copy, Default, Pod, Zeroable)]
    pub struct DashConfig {
        #[range(5.0..40.0)]
        pub impulse_speed: f32,
        #[range(0.1..5.0)]
        pub cooldown_sec: f32,
    }

    #[sag_component(version = 1, replicate = "OwnerPredicted")]
    #[repr(C)]
    #[derive(Copy, Default, Pod, Zeroable)]
    pub struct DashState {
        #[quantize(bits = 12, range = 0.0..10.0)]
        pub remaining_cd: f32,
        #[quantize(bits = 10, range = 0.0..2.0)]
        pub active_timer: f32,
    }

    #[sag_component(version = 2, replicate = ServerAuthoritative)]
    #[repr(C)]
    #[derive(Copy, Default, Pod, Zeroable)]
    pub struct RenamedDemoComp {
        #[renamed_from("old_energy")]
        #[range(0.0..200.0)]
        pub mana: f32,
        pub charges: u32,
    }

    #[sag_component(version = 3, replicate = "ServerAuth")]
    #[derive(Clone, Debug, PartialEq)]
    pub struct AlreadyPartialDerived {
        pub score: u32,
        pub tags: [u32; 2],
    }

    #[sag_component]
    #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    pub struct AlreadyFullyDerived {
        pub flag: bool,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
    pub struct TestVel {
        pub linear: [f32; 3],
    }

    #[sag_system(
        group = "FixedSimPlugins",
        reads = [DashConfig, InputState],
        writes = [DashState, Velocity]
    )]
    pub fn tick_dash(rows: &mut [EntityBatchRow]) {
        for row in rows.iter_mut() {
            let prev_cd = row.dash_remaining_cd;
            let prev_timer = row.dash_active_timer;

            row.dash_remaining_cd = (row.dash_remaining_cd - row.dt).max(0.0);
            row.dash_active_timer = (row.dash_active_timer - row.dt).max(0.0);

            if row.has_action(ACTION_DASH) && row.dash_remaining_cd <= 0.0 {
                let dir = Vec3::from_array(row.move_dir);
                let norm = if dir.length_squared() > 1e-6 {
                    dir.normalize()
                } else {
                    Vec3::Z
                };
                let vel = norm * row.impulse_speed;
                row.vel = vel.to_array();
                row.dash_remaining_cd = row.cooldown_sec;
                row.dash_active_timer = 0.18;
                row.mark_dirty();
            } else if (row.dash_remaining_cd - prev_cd).abs() > 0.0
                || (row.dash_active_timer - prev_timer).abs() > 0.0
            {
                row.mark_dirty();
            }
        }
    }

    #[sag_system(
        group = FixedSimPlugins,
        reads = [PawnInputState],
        writes = [DashState, TestVel],
        without = [AlreadyFullyDerived]
    )]
    pub fn tick_dash_v2(
        ctx: &mut SagSystemCtx<'_>,
        inputs: &[PawnInputState],
        dashes: &mut [DashState],
        vels: &mut [TestVel],
    ) {
        let cfg: DashConfig = ctx.config();
        let dt = ctx.fixed_dt();
        for i in 0..ctx.len() {
            dashes[i].remaining_cd = (dashes[i].remaining_cd - dt).max(0.0);
            if inputs[i].just_pressed(ACTION_DASH) && dashes[i].remaining_cd <= 0.0 {
                let dir = inputs[i].wish_dir_3d();
                vels[i].linear = (dir * cfg.impulse_speed).to_array();
                dashes[i].remaining_cd = cfg.cooldown_sec;
                dashes[i].active_timer = 0.18;
            }
        }
    }

    #[sag_plugin(name = "test_dash_plugin", version = "0.2.0")]
    #[derive(Default)]
    pub struct TestDashPlugin {
        pub ticks_executed: u64,
    }

    impl SagBatchPlugin for TestDashPlugin {
        fn name(&self) -> &'static str {
            Self::PLUGIN_NAME
        }

        fn tick_batch(&mut self, rows: &mut [EntityBatchRow]) {
            self.ticks_executed += 1;
            tick_dash(rows);
        }
    }

    #[sag_plugin(name = "stateless_dash_v2", version = "2.0.0")]
    pub struct StatelessDashV2;

    impl SagPlugin for StatelessDashV2 {
        fn manifest() -> PluginManifestDto {
            PluginManifestDto {
                abi_version: crate::SAG_ABI_VERSION,
                plugin_name: Self::PLUGIN_NAME.to_string(),
                plugin_version: Self::PLUGIN_VERSION.to_string(),
                components: vec![PluginComponentDecl::of::<DashState>()],
                configs: vec![PluginConfigDecl::of::<DashConfig>()],
                systems: vec![PluginSystemDecl::from_dag(tick_dash_v2_dag_descriptor())],
            }
        }

        fn exec_system(
            system_idx: usize,
            ctx: &mut SagSystemCtx<'_>,
            cols: &mut [RawColBorrow],
        ) {
            if system_idx == 0 {
                tick_dash_v2_exec_columns(ctx, cols);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod exported_plugin_scope {
        use super::TestDashPlugin;
        crate::export_wasm_plugin!(TestDashPlugin);
    }

    #[test]
    fn sag_component_metadata_and_serde() {
        assert_eq!(DashState::COMPONENT_NAME, "DashState");
        assert_eq!(DashState::SCHEMA_VERSION, 1);
        assert_eq!(DashState::REPLICATE_POLICY, "OwnerPredicted");
        assert_eq!(DashState::REPLICATION_MODE, ReplicationMode::OwnerPredicted);

        let fields = DashState::field_descriptors();
        assert_eq!(
            fields,
            vec![
                FieldMeta {
                    name: "remaining_cd",
                    ty: "f32",
                },
                FieldMeta {
                    name: "active_timer",
                    ty: "f32",
                },
            ]
        );

        let state = DashState {
            remaining_cd: 1.25,
            active_timer: 0.18,
        };
        let cloned = state;
        let json = serde_json::to_string(&cloned).expect("serialize DashState");
        let decoded: DashState = serde_json::from_str(&json).expect("deserialize DashState");
        assert!((decoded.remaining_cd - 1.25).abs() < 1e-6);
        assert!((decoded.active_timer - 0.18).abs() < 1e-6);
    }

    #[test]
    fn sag_component_existing_derives_no_conflict() {
        assert_eq!(AlreadyPartialDerived::COMPONENT_NAME, "AlreadyPartialDerived");
        assert_eq!(AlreadyPartialDerived::SCHEMA_VERSION, 3);
        assert_eq!(AlreadyPartialDerived::REPLICATE_POLICY, "ServerAuth");
        assert_eq!(
            AlreadyPartialDerived::REPLICATION_MODE,
            ReplicationMode::ServerAuthoritative
        );
        let fields = AlreadyPartialDerived::field_descriptors();
        assert_eq!(fields[1], FieldMeta { name: "tags", ty: "[u32; 2]" });

        let val = AlreadyPartialDerived {
            score: 42,
            tags: [1, 2],
        };
        let json = serde_json::to_string(&val).expect("serialize partial");
        let back: AlreadyPartialDerived = serde_json::from_str(&json).expect("deserialize partial");
        assert_eq!(back, val);

        assert_eq!(AlreadyFullyDerived::SCHEMA_VERSION, 1);
        assert_eq!(AlreadyFullyDerived::REPLICATE_POLICY, "None");
        let full = AlreadyFullyDerived { flag: true };
        assert!(full.flag);
    }

    #[test]
    fn sag_config_metadata_and_range_stripping() {
        assert_eq!(DashConfig::CONFIG_NAME, "DashConfig");
        assert_eq!(DashConfig::CONFIG_PATH, "configs/dash.ron");
        assert_eq!(
            DashConfig::field_descriptors(),
            vec![
                FieldMeta {
                    name: "impulse_speed",
                    ty: "f32",
                },
                FieldMeta {
                    name: "cooldown_sec",
                    ty: "f32",
                },
            ]
        );

        // Verify v2.0 field_schemas preserves #[range] bounds AND exact offset_of!
        let schemas = DashConfig::field_schemas();
        assert_eq!(schemas[0].range, Some((5.0, 40.0)));
        assert_eq!(schemas[0].byte_offset, 0);
        assert_eq!(schemas[0].byte_size, 4);
        assert_eq!(schemas[1].range, Some((0.1, 5.0)));
        assert_eq!(schemas[1].byte_offset, 4);

        // Verify #[renamed_from] preserved on RenamedDemoComp
        let ren = RenamedDemoComp::field_schemas();
        assert_eq!(ren[0].renamed_from, Some("old_energy"));
        assert_eq!(ren[0].range, Some((0.0, 200.0)));

        let cfg = DashConfig {
            impulse_speed: 22.0,
            cooldown_sec: 1.5,
        };
        let json = serde_json::to_string(&cfg).expect("serialize DashConfig");
        let roundtrip: DashConfig = serde_json::from_str(&json).expect("deserialize DashConfig");
        assert!((roundtrip.impulse_speed - 22.0).abs() < 1e-6);
        assert!((roundtrip.cooldown_sec - 1.5).abs() < 1e-6);
    }

    #[test]
    fn sag_system_descriptor_emitted() {
        let meta = tick_dash_descriptor();
        assert_eq!(meta.name, "tick_dash");
        assert_eq!(meta.group, "FixedSimPlugins");
        assert_eq!(meta.reads, &["DashConfig", "InputState"]);
        assert_eq!(meta.writes, &["DashState", "Velocity"]);
    }

    #[test]
    fn sag_plugin_metadata_emitted() {
        assert_eq!(TestDashPlugin::PLUGIN_NAME, "test_dash_plugin");
        assert_eq!(TestDashPlugin::PLUGIN_VERSION, "0.2.0");
    }

    #[test]
    fn entity_batch_row_repr_c_abi_layout() {
        assert_eq!(size_of::<EntityBatchRow>(), 72);
        assert_eq!(EntityBatchRow::SIZE_BYTES, 72);
        assert_eq!(align_of::<EntityBatchRow>(), 8);

        assert_eq!(offset_of!(EntityBatchRow, entity_id), 0);
        assert_eq!(offset_of!(EntityBatchRow, pos), 8);
        assert_eq!(offset_of!(EntityBatchRow, vel), 20);
        assert_eq!(offset_of!(EntityBatchRow, dash_remaining_cd), 32);
        assert_eq!(offset_of!(EntityBatchRow, dash_active_timer), 36);
        assert_eq!(offset_of!(EntityBatchRow, move_dir), 40);
        assert_eq!(offset_of!(EntityBatchRow, action_bits), 52);
        assert_eq!(offset_of!(EntityBatchRow, impulse_speed), 56);
        assert_eq!(offset_of!(EntityBatchRow, cooldown_sec), 60);
        assert_eq!(offset_of!(EntityBatchRow, dt), 64);
        assert_eq!(offset_of!(EntityBatchRow, dirty), 68);
    }

    #[test]
    fn direct_batch_plugin_tracks_ticks() {
        let mut plugin = TestDashPlugin::default();
        assert_eq!(plugin.name(), "test_dash_plugin");
        assert_eq!(plugin.ticks_executed, 0);

        let mut rows = [EntityBatchRow {
            entity_id: 99,
            move_dir: [0.0, 0.0, 1.0],
            action_bits: ACTION_DASH,
            impulse_speed: 18.0,
            cooldown_sec: 0.75,
            dt: 1.0 / 60.0,
            ..Default::default()
        }];
        plugin.tick_batch(&mut rows);
        assert_eq!(plugin.ticks_executed, 1);
        assert!(rows[0].is_dirty());
        assert!((rows[0].vel[2] - 18.0).abs() < 1e-5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_batch_plugin_tick_and_cooldown() {
        let mut plugin = exported_plugin_scope::create_plugin();
        assert_eq!(plugin.name(), "test_dash_plugin");

        let mut rows = [
            EntityBatchRow {
                entity_id: 1,
                move_dir: [3.0, 0.0, 4.0],
                action_bits: ACTION_DASH,
                impulse_speed: 25.0,
                cooldown_sec: 1.0,
                dt: 1.0 / 60.0,
                ..Default::default()
            },
            EntityBatchRow {
                entity_id: 2,
                dash_remaining_cd: 0.5,
                action_bits: ACTION_DASH,
                impulse_speed: 25.0,
                cooldown_sec: 1.0,
                dt: 0.1,
                ..Default::default()
            },
            EntityBatchRow {
                entity_id: 3,
                action_bits: ACTION_JUMP | ACTION_FIRE,
                impulse_speed: 25.0,
                cooldown_sec: 1.0,
                dt: 1.0 / 60.0,
                ..Default::default()
            },
        ];

        plugin.tick_batch(&mut rows);

        assert!(rows[0].is_dirty());
        assert!((rows[0].vel[0] - 15.0).abs() < 1e-4);
        assert!((rows[0].vel[1]).abs() < 1e-4);
        assert!((rows[0].vel[2] - 20.0).abs() < 1e-4);
        assert!((rows[0].dash_remaining_cd - 1.0).abs() < 1e-6);
        assert!((rows[0].dash_active_timer - 0.18).abs() < 1e-6);

        assert!(rows[1].is_dirty());
        assert_eq!(rows[1].vel, [0.0, 0.0, 0.0]);
        assert!((rows[1].dash_remaining_cd - 0.4).abs() < 1e-6);

        assert!(!rows[2].is_dirty());
        assert!(rows[2].has_action(ACTION_JUMP));
        assert!(rows[2].has_action(ACTION_FIRE));
        assert!(!rows[2].has_action(ACTION_DASH));
    }

    #[test]
    fn wasm_abi_cell_and_scratch_allocator() {
        let ptr_zero = crate::__private::wasm_scratch_alloc(0);
        assert!(!ptr_zero.is_null());
        assert_eq!((ptr_zero as usize) % align_of::<EntityBatchRow>(), 0);

        let bytes = (4 * size_of::<EntityBatchRow>()) as u32;
        let ptr = crate::__private::wasm_scratch_alloc(bytes);
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % align_of::<EntityBatchRow>(), 0);

        let cell: crate::__private::WasmPluginCell<TestDashPlugin> =
            crate::__private::WasmPluginCell::new();
        assert_eq!(cell.tick_raw(core::ptr::null_mut(), 4), 0);

        let mut rows = [
            EntityBatchRow {
                entity_id: 10,
                move_dir: [1.0, 0.0, 0.0],
                action_bits: ACTION_DASH,
                impulse_speed: 20.0,
                cooldown_sec: 1.0,
                dt: 0.016,
                ..Default::default()
            },
            EntityBatchRow {
                entity_id: 11,
                dt: 0.016,
                ..Default::default()
            },
        ];

        assert_eq!(cell.tick_raw(rows.as_mut_ptr(), 0), 0);

        let dirty_count = cell.tick_raw(rows.as_mut_ptr(), rows.len() as u32);
        assert_eq!(dirty_count, 1);
        assert!((rows[0].vel[0] - 20.0).abs() < 1e-5);
        assert!(!rows[1].is_dirty());
    }

    #[test]
    fn v2_input_frame_24b_quantize_codec_and_sag_column_view_window() {
        assert_eq!(size_of::<InputFrame>(), InputFrame::SIZE_BYTES);
        assert_eq!(size_of::<SagWindowHeader>(), SAG_WINDOW_HEADER_BYTES);
        assert_eq!(SAG_WINDOW_HEADER_BYTES % 64, 0);

        // QuantizeCodec generated automatically on DashState (12 + 10 = 22 bits = 3 bytes!)
        assert_eq!(DashState::QUANTIZED_BITS, 22);
        let orig = DashState {
            remaining_cd: 2.5,
            active_timer: 0.18,
        };
        let mut bw = BitWriter::new();
        orig.pack_quantized(&mut bw);
        assert_eq!(bw.bit_len(), 22);
        assert_eq!(bw.as_bytes().len(), 3);
        let mut br = BitReader::new(bw.as_bytes());
        let unpacked = DashState::unpack_quantized(&mut br).expect("unpack DashState");
        assert!((unpacked.remaining_cd - 2.5).abs() < 0.01);
        assert!((unpacked.active_timer - 0.18).abs() < 0.005);

        //Smallest-three Quat roundtrip
        let mut q_bw = BitWriter::new();
        let q_orig = Quat::from_rotation_y(1.1);
        q_bw.pack_quat_smallest_three(q_orig, 12);
        let mut q_br = BitReader::new(q_bw.as_bytes());
        let q_back = q_br.unpack_quat_smallest_three(12).unwrap();
        assert!(q_orig.angle_between(q_back) < 0.01);

        // Stateless SagPlugin execution over RawColBorrow slices + ConfigSlabEntry
        let cfg = DashConfig {
            impulse_speed: 30.0,
            cooldown_sec: 1.5,
        };
        let cfg_bytes = bytemuck::bytes_of(&cfg);
        let entries = [ConfigSlabEntry {
            name_hash: crate::fnv1a_u32("dash"),
            offset: 0,
            byte_len: cfg_bytes.len() as u32,
        }];

        let frame = InputFrame::from_move_and_aim(1, 1, ACTION_DASH, [0.0, 0.0, 1.0], 0.0, 0.0);
        let inputs = [frame.to_pawn_input_state(0)];
        let mut dashes = [DashState::default()];
        let mut vels = [TestVel::default()];

        let mut cols = [
            RawColBorrow {
                ptr: inputs.as_ptr() as *mut u8,
                elem_size: size_of::<PawnInputState>(),
                byte_cap: size_of_val(&inputs),
                writable: false,
                written: false,
            },
            RawColBorrow {
                ptr: dashes.as_mut_ptr() as *mut u8,
                elem_size: size_of::<DashState>(),
                byte_cap: size_of_val(&dashes),
                writable: true,
                written: false,
            },
            RawColBorrow {
                ptr: vels.as_mut_ptr() as *mut u8,
                elem_size: size_of::<TestVel>(),
                byte_cap: size_of_val(&vels),
                writable: true,
                written: false,
            },
        ];

        let mut ctx = SagSystemCtx::new(1, 1.0 / 60.0, 1, 42, &entries, cfg_bytes);
        StatelessDashV2::exec_system(0, &mut ctx, &mut cols);

        assert!(!cols[0].written);
        assert!(cols[1].written);
        assert!(cols[2].written);
        assert!((vels[0].linear[2] - 30.0).abs() < 1e-3);
        assert!((dashes[0].remaining_cd - 1.5).abs() < 1e-5);
    }

    #[test]
    fn unaligned_f64_config_slab_vec3_quantize_and_zero_quat_guard() {
        #[crate::sag_config(path = "configs\\precision_sim")]
        #[repr(C)]
        #[derive(Copy, Default, PartialEq, crate::Pod, crate::Zeroable)]
        pub struct PrecisionCfg {
            pub time_scale: f64,
            pub substeps: u64,
        }

        #[crate::sag_component(version = 1, replicate = OwnerPredicted)]
        #[repr(C)]
        #[derive(Copy, Default, PartialEq)]
        pub struct NetPose {
            #[quantize(bits = 16, range = -256.0..256.0)]
            pub pos: glam::Vec3,
            #[quantize(smallest_three = 12)]
            pub rot: glam::Quat,
        }

        // Deliberately misalign `cfg_bytes` by 4 bytes (`offset = 4`, `28 % 8 == 4` in 2-entry window)
        let cfg_val = PrecisionCfg {
            time_scale: 0.5,
            substeps: 4,
        };
        let mut unaligned_buf = vec![0u8; 4 + size_of::<PrecisionCfg>()];
        unaligned_buf[4..].copy_from_slice(bytemuck::bytes_of(&cfg_val));
        let entries = [
            ConfigSlabEntry {
                name_hash: crate::fnv1a_u32("other"),
                offset: 0,
                byte_len: 4,
            },
            ConfigSlabEntry {
                name_hash: crate::fnv1a_u32("precision_sim"),
                offset: 4,
                byte_len: size_of::<PrecisionCfg>() as u32,
            },
        ];
        let ctx = SagSystemCtx::new(0, 1.0 / 60.0, 0, 1, &entries, &unaligned_buf);
        assert_eq!(ctx.config::<PrecisionCfg>(), cfg_val);

        // Vec3 + Quat QuantizeCodec roundtrip + degenerate zero-quaternion guard
        assert_eq!(NetPose::QUANTIZED_BITS, 3 * 16 + (2 + 3 * 12));
        let pose = NetPose {
            pos: glam::Vec3::new(-42.5, 12.25, 199.0),
            rot: glam::Quat::from_xyzw(0.0, 0.0, 0.0, 0.0), // degenerate zero quat!
        };
        let mut bw = BitWriter::new();
        pose.pack_quantized(&mut bw);
        let mut br = BitReader::new(bw.as_bytes());
        let decoded = NetPose::unpack_quantized(&mut br).expect("unpack NetPose");
        assert!((decoded.pos - pose.pos).length() < 0.02);
        assert!(decoded.rot.is_finite());
        assert!((decoded.rot.length() - 1.0).abs() < 1e-2);
    }
}
