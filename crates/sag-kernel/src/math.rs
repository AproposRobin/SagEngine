//! Pure-Rust deterministic floating-point, quaternion, and intrinsic `EulerRot::YXZ`
//! math primitives backed by `libm` (`TDD-001` §2, `TDD-004` Risk #5, `XDRIFT-16`).
//!
//! Guarantees bit-identical transcendental evaluations across Windows (`msvcrt`),
//! Linux (`glibc`/`musl`), macOS (`libSystem`), and `wasm32-unknown-unknown`.

/// Canonical quiet NaN bit pattern (`0x7FC0_0000`) enforced before hashing or wire packing.
pub const CANONICAL_NAN_BITS_F32: u32 = 0x7FC0_0000;

/// Canonicalizes `-0.0 -> +0.0` and collapses any NaN payload to [`CANONICAL_NAN_BITS_F32`].
#[inline]
pub fn canonicalize_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else if v.is_nan() {
        CANONICAL_NAN_BITS_F32
    } else {
        v.to_bits()
    }
}

/// Returns `v` with `-0.0` normalized to `+0.0` and any NaN normalized to canonical quiet NaN.
#[inline]
pub fn canonicalize_f32(v: f32) -> f32 {
    f32::from_bits(canonicalize_f32_bits(v))
}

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
pub fn tan_f32(rad: f32) -> f32 {
    libm::tanf(rad)
}

#[inline]
pub fn asin_f32(x: f32) -> f32 {
    libm::asinf(x.clamp(-1.0, 1.0))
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
pub fn exp_f32(x: f32) -> f32 {
    libm::expf(x)
}

#[inline]
pub fn powf_f32(x: f32, y: f32) -> f32 {
    libm::powf(x, y)
}

#[inline]
pub fn floor_f32(x: f32) -> f32 {
    libm::floorf(x)
}

#[inline]
pub fn ceil_f32(x: f32) -> f32 {
    libm::ceilf(x)
}

#[inline]
pub fn round_f32(x: f32) -> f32 {
    libm::roundf(x)
}

/// Normalizes a 3D vector `[x, y, z]` deterministically via `libm::sqrtf`, returning `None` if near-zero.
#[inline]
pub fn vec3_normalize_det(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    let inv = 1.0 / sqrt_f32(len_sq);
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

/// Normalizes a quaternion `[x, y, z, w]` deterministically via `libm::sqrtf`.
#[inline]
pub fn quat_normalize_det(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / sqrt_f32(len_sq);
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

/// Multiplies two unit quaternions `a * b` (`[x, y, z, w]`).
#[inline]
pub fn quat_mul_det(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

/// Builds a unit quaternion `[x, y, z, w]` from a normalized `axis` and `angle_rad` using `libm`.
#[inline]
pub fn quat_from_axis_angle_det(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let Some(n) = vec3_normalize_det(axis) else {
        return [0.0, 0.0, 0.0, 1.0];
    };
    let (s, c) = sin_cos_f32(angle_rad * 0.5);
    quat_normalize_det([n[0] * s, n[1] * s, n[2] * s, c])
}

/// Converts engine-canonical intrinsic `EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`, `XDRIFT-16`)
/// into a unit quaternion `[x, y, z, w]` using `libm`.
#[inline]
pub fn quat_from_euler_yxz_deg(yaw_pitch_roll_deg: [f32; 3]) -> [f32; 4] {
    let deg_to_rad = core::f32::consts::PI / 180.0;
    let hy = yaw_pitch_roll_deg[0] * deg_to_rad * 0.5;
    let hx = yaw_pitch_roll_deg[1] * deg_to_rad * 0.5;
    let hz = yaw_pitch_roll_deg[2] * deg_to_rad * 0.5;

    let (sy, cy) = sin_cos_f32(hy);
    let (sx, cx) = sin_cos_f32(hx);
    let (sz, cz) = sin_cos_f32(hz);

    // Intrinsic Y * X * Z
    quat_normalize_det([
        cy * sx * cz + sy * cx * sz,
        sy * cx * cz - cy * sx * sz,
        cy * cx * sz - sy * sx * cz,
        cy * cx * cz + sy * sx * sz,
    ])
}

/// Extracts intrinsic `EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`) from unit quaternion `[x, y, z, w]`.
#[inline]
pub fn quat_to_euler_yxz_deg(q: [f32; 4]) -> [f32; 3] {
    let [x, y, z, w] = quat_normalize_det(q);
    let rad_to_deg = 180.0 / core::f32::consts::PI;

    let sin_p = (-2.0 * (y * z - w * x)).clamp(-1.0, 1.0);
    let pitch = asin_f32(sin_p);

    let (yaw, roll) = if libm::fabsf(sin_p) < 0.99999 {
        let yaw = atan2_f32(2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y));
        let roll = atan2_f32(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z));
        (yaw, roll)
    } else {
        let yaw = atan2_f32(-2.0 * (x * z - w * y), 1.0 - 2.0 * (y * y + z * z));
        (yaw, 0.0)
    };

    [yaw * rad_to_deg, pitch * rad_to_deg, roll * rad_to_deg]
}

/// Computes the shortest-arc angle in radians between two unit quaternions using `libm`.
#[inline]
pub fn quat_angle_between_det(a: [f32; 4], b: [f32; 4]) -> f32 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let abs_dot = libm::fabsf(dot).min(1.0);
    2.0 * acos_f32(abs_dot)
}

/// Deterministic shortest-hemisphere spherical linear interpolation (`slerp`) between unit quaternions.
#[inline]
pub fn quat_slerp_det(a: [f32; 4], mut b: [f32; 4], s: f32) -> [f32; 4] {
    let t = s.clamp(0.0, 1.0);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return quat_normalize_det([
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
            a[3] + t * (b[3] - a[3]),
        ]);
    }
    let theta = acos_f32(dot.clamp(-1.0, 1.0));
    let sin_theta = sin_f32(theta);
    if sin_theta <= 1e-6 {
        return quat_normalize_det(a);
    }
    let w0 = sin_f32((1.0 - t) * theta) / sin_theta;
    let w1 = sin_f32(t * theta) / sin_theta;
    quat_normalize_det([
        a[0] * w0 + b[0] * w1,
        a[1] * w0 + b[1] * w1,
        a[2] * w0 + b[2] * w1,
        a[3] * w0 + b[3] * w1,
    ])
}

/// Deterministic shortest-arc rotation quaternion mapping unit vector `from` onto unit vector `to`.
#[inline]
pub fn quat_from_rotation_arc_det(from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
    let (Some(f), Some(t)) = (vec3_normalize_det(from), vec3_normalize_det(to)) else {
        return [0.0, 0.0, 0.0, 1.0];
    };
    let dot = f[0] * t[0] + f[1] * t[1] + f[2] * t[2];
    if dot >= 0.999999 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if dot <= -0.999999 {
        // Choose deterministic orthogonal axis
        let ortho = if libm::fabsf(f[0]) < 0.9 {
            [0.0, -f[2], f[1]]
        } else {
            [-f[2], 0.0, f[0]]
        };
        let n = vec3_normalize_det(ortho).unwrap_or([0.0, 1.0, 0.0]);
        return [n[0], n[1], n[2], 0.0];
    }
    let cx = f[1] * t[2] - f[2] * t[1];
    let cy = f[2] * t[0] - f[0] * t[2];
    let cz = f[0] * t[1] - f[1] * t[0];
    let s = sqrt_f32((1.0 + dot) * 2.0);
    let inv_s = 1.0 / s;
    quat_normalize_det([cx * inv_s, cy * inv_s, cz * inv_s, s * 0.5])
}
