/// Computes a deterministic 256-bit BLAKE3 digest of `data`.
#[inline]
pub fn hash_bytes(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// Computes a deterministic 64-bit little-endian BLAKE3 hash of `data`.
#[inline]
pub fn hash_bytes_u64(data: &[u8]) -> u64 {
    let digest = hash_bytes(data);
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3],
        digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Computes a deterministic 64-bit hash of a UTF-8 string using BLAKE3.
#[inline]
pub fn hash_str_u64(s: &str) -> u64 {
    hash_bytes_u64(s.as_bytes())
}

/// Computes a deterministic 32-bit hash of a UTF-8 string using BLAKE3.
#[inline]
pub fn hash_str_u32(s: &str) -> u32 {
    let digest = hash_bytes(s.as_bytes());
    u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]])
}
