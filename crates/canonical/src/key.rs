//! The content-addressed canonical key.

/// A 32-byte `blake3` digest identifying an entity by `path:entityPath` (§9.2). This is the
/// permanent external identity; the [`NodeId`](vorpal_segment::NodeId) it maps to is a locator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalKey([u8; 32]);

impl CanonicalKey {
  /// The identity of one extracted entity: `blake3` over the **length-prefixed** `path` and
  /// `entity_path`. Length framing (not a `:` delimiter) makes the encoding injective, so a `:`
  /// — or any byte — inside either component cannot shift the boundary and collide two entities.
  #[inline]
  pub fn of(path: &str, entity_path: &str) -> Self {
    // Fast single-chunk stack framing (<= 512 B covers >99.9% of source/entity paths):
    // avoids initializing the 1.9 KiB `blake3::Hasher` state and four separate `update` calls,
    // routing directly into `blake3::hash`'s single-chunk fast path.
    const STACK_CAP: usize = 512;
    let pb = path.as_bytes();
    let eb = entity_path.as_bytes();
    if let Some(total) = pb.len().checked_add(eb.len()).and_then(|n| n.checked_add(16))
      && total <= STACK_CAP
    {
      let mut buf = [0u8; STACK_CAP];
      buf[0..8].copy_from_slice(&(pb.len() as u64).to_le_bytes());
      let p_end = 8 + pb.len();
      buf[8..p_end].copy_from_slice(pb);
      buf[p_end..p_end + 8].copy_from_slice(&(eb.len() as u64).to_le_bytes());
      buf[p_end + 8..total].copy_from_slice(eb);
      return Self(*blake3::hash(&buf[..total]).as_bytes());
    }
    let mut hasher = Self::prefix_hasher(path);
    hasher.update(&(eb.len() as u64).to_le_bytes());
    hasher.update(eb);
    Self(*hasher.finalize().as_bytes())
  }

  /// Pre-hash the length-prefixed `path` component once for a file so callers registering many
  /// entities in the same file can derive bit-identical keys via [`Self::from_prefix_hasher`].
  #[inline]
  pub fn prefix_hasher(path: &str) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(path.len() as u64).to_le_bytes());
    hasher.update(path.as_bytes());
    hasher
  }

  /// Derive a [`CanonicalKey`] from a pre-hashed file prefix ([`Self::prefix_hasher`]) and an
  /// `entity_path` — bit-identical to [`Self::of`].
  #[inline]
  pub fn from_prefix_hasher(prefix: &blake3::Hasher, entity_path: &str) -> Self {
    let mut hasher = prefix.clone();
    hasher.update(&(entity_path.len() as u64).to_le_bytes());
    hasher.update(entity_path.as_bytes());
    Self(*hasher.finalize().as_bytes())
  }

  pub fn from_bytes(bytes: [u8; 32]) -> Self {
    Self(bytes)
  }

  pub fn as_bytes(&self) -> &[u8; 32] {
    &self.0
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn reference_key(path: &str, entity_path: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(path.len() as u64).to_le_bytes());
    hasher.update(path.as_bytes());
    hasher.update(&(entity_path.len() as u64).to_le_bytes());
    hasher.update(entity_path.as_bytes());
    *hasher.finalize().as_bytes()
  }

  #[test]
  fn fast_and_prefix_paths_are_bit_identical_across_boundaries() {
    let long_200 = "a".repeat(200);
    let long_496 = "b".repeat(496);
    let long_497 = "c".repeat(497);
    let long_1200 = "d".repeat(1200);
    let cases = [
      ("", ""),
      ("a.rs", ""),
      ("a.rs", "foo"),
      ("drivers/net/ethernet/intel/e1000e/netdev.c", "e1000_xmit_frame"),
      (long_200.as_str(), long_200.as_str()),
      (long_496.as_str(), ""),
      (long_497.as_str(), ""),
      (long_1200.as_str(), "sym"),
      ("short.c", long_1200.as_str()),
    ];
    for (path, entity) in cases {
      let expected = reference_key(path, entity);
      assert_eq!(CanonicalKey::of(path, entity).as_bytes(), &expected);
      let prefix = CanonicalKey::prefix_hasher(path);
      assert_eq!(
        CanonicalKey::from_prefix_hasher(&prefix, entity).as_bytes(),
        &expected
      );
    }
  }
}
