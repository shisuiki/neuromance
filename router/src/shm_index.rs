//! Zero-lock read-only inspector for NEUROMANCE's binary `ring_g<gid>.idx` shared index.
//!
//! Matches `neuromance_kv/flash_ring.py`:
//! - Header (128 bytes, little-endian): `<8sIIQQQQQ32s40s`
//!   magic = b"HCKVRNG1", version = 1, gid, num_slots, slot_stride,
//!   raw_block_bytes, clock_hand, index_epoch, layout_hash[32], reserved[40]
//! - Slot record (64 bytes, little-endian): `<32sBBHIIQQ4s`
//!   digest[32], state (0=empty, 1=writing, 2=ready), ref_bit, pad, pin_count,
//!   owner_pid, generation, last_touch_ms, reserved[4]

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"HCKVRNG1";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 128;
const SLOT_SIZE: usize = 64;
const STATE_READY: u8 = 2;
const STATE_WRITING: u8 = 1;

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ShmRingSnapshot {
    pub active: bool,
    pub path: String,
    pub num_slots: u64,
    pub ready_slots: u64,
    pub writing_slots: u64,
    pub slot_stride_bytes: u64,
    pub epoch: u64,
    pub fill_ratio: f64,
    pub layout_hash_prefix: String,
}

#[derive(Debug, Clone)]
pub struct ShmRingWatcher {
    idx_path: PathBuf,
}

impl ShmRingWatcher {
    pub fn new(ring_dir: &str) -> Self {
        let p = Path::new(ring_dir).join("ring_g0.idx");
        Self { idx_path: p }
    }

    pub fn probe(&self) -> ShmRingSnapshot {
        let mut snap = ShmRingSnapshot {
            path: self.idx_path.display().to_string(),
            ..Default::default()
        };
        let Ok(mut f) = File::open(&self.idx_path) else {
            return snap;
        };
        let mut buf = Vec::new();
        if f.read_to_end(&mut buf).is_err() || buf.len() < HEADER_SIZE {
            return snap;
        }
        if &buf[0..8] != MAGIC {
            return snap;
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != VERSION {
            return snap;
        }
        let num_slots = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let slot_stride = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let epoch = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        let lh = &buf[56..88];
        let lh_prefix: String = lh.iter().take(6).map(|b| format!("{:02x}", b)).collect();

        let expected = HEADER_SIZE + (num_slots as usize).saturating_mul(SLOT_SIZE);
        if buf.len() < expected || num_slots == 0 {
            return snap;
        }

        let mut ready = 0u64;
        let mut writing = 0u64;
        for s in 0..(num_slots as usize) {
            let off = HEADER_SIZE + s * SLOT_SIZE;
            match buf[off + 32] {
                STATE_READY => ready += 1,
                STATE_WRITING => writing += 1,
                _ => {}
            }
        }

        snap.active = true;
        snap.num_slots = num_slots;
        snap.ready_slots = ready;
        snap.writing_slots = writing;
        snap.slot_stride_bytes = slot_stride;
        snap.epoch = epoch;
        snap.fill_ratio = (ready as f64) / (num_slots as f64);
        snap.layout_hash_prefix = lh_prefix;
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_honeycomb_ring_index_header_and_slots() {
        let dir = std::env::temp_dir().join(format!("hc_router_idx_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let idx = dir.join("ring_g0.idx");

        let num_slots: u64 = 4;
        let mut buf = vec![0u8; HEADER_SIZE + (num_slots as usize) * SLOT_SIZE];
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&0u32.to_le_bytes()); // gid
        buf[16..24].copy_from_slice(&num_slots.to_le_bytes());
        buf[24..32].copy_from_slice(&(65536u64).to_le_bytes());
        buf[32..40].copy_from_slice(&(65536u64).to_le_bytes());
        buf[40..48].copy_from_slice(&2u64.to_le_bytes()); // clock_hand
        buf[48..56].copy_from_slice(&7u64.to_le_bytes()); // epoch
        buf[56..88].fill(0xab);

        // Slot 0 = READY, Slot 1 = READY, Slot 2 = WRITING, Slot 3 = EMPTY
        buf[HEADER_SIZE + 32] = STATE_READY;
        buf[HEADER_SIZE + SLOT_SIZE + 32] = STATE_READY;
        buf[HEADER_SIZE + 2 * SLOT_SIZE + 32] = STATE_WRITING;

        let mut f = File::create(&idx).unwrap();
        f.write_all(&buf).unwrap();

        let watcher = ShmRingWatcher::new(dir.to_str().unwrap());
        let snap = watcher.probe();
        assert!(snap.active);
        assert_eq!(snap.num_slots, 4);
        assert_eq!(snap.ready_slots, 2);
        assert_eq!(snap.writing_slots, 1);
        assert_eq!(snap.epoch, 7);
        assert_eq!(snap.layout_hash_prefix, "abababababab");
        assert!((snap.fill_ratio - 0.5).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
