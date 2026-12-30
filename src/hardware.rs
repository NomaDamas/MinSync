use crate::config::{DEFAULT_EMBEDDER_ID, DEFAULT_SPARSE_ID, NONE_EMBEDDER_ID, NONE_SPARSE_ID};
use serde::{Deserialize, Serialize};
use std::process::Command;

pub const GIB: u64 = 1024 * 1024 * 1024;

pub const DENSE_MIN_APPLE_RAM_GIB: u64 = 24;
pub const DENSE_MIN_CUDA_HOST_RAM_GIB: u64 = 16;
pub const DENSE_MIN_CUDA_VRAM_MIB: u64 = 8_000;
pub const SPLADE_MIN_RAM_GIB: u64 = 16;
pub const SPLADE_MIN_CPU_CORES: usize = 4;

pub const HARDWARE_OVERRIDE_ENV: &str = "MINSYNC_HARDWARE_OVERRIDE";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaGpu {
    pub name: String,
    pub vram_mib: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hardware {
    pub os: String,
    pub arch: String,
    pub cores: usize,
    pub total_ram_bytes: Option<u64>,
    #[serde(default)]
    pub cuda_gpus: Vec<CudaGpu>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareProfile {
    Full,
    SparseAndBm25,
    Bm25Only,
}

impl HardwareProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::SparseAndBm25 => "sparse+bm25",
            Self::Bm25Only => "bm25-only",
        }
    }

    pub fn retriever_ids(self) -> (&'static str, &'static str) {
        match self {
            Self::Full => (DEFAULT_EMBEDDER_ID, DEFAULT_SPARSE_ID),
            Self::SparseAndBm25 => (NONE_EMBEDDER_ID, DEFAULT_SPARSE_ID),
            Self::Bm25Only => (NONE_EMBEDDER_ID, NONE_SPARSE_ID),
        }
    }
}

impl Hardware {
    pub fn probe() -> Self {
        if let Ok(raw) = std::env::var(HARDWARE_OVERRIDE_ENV) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(parsed) = serde_json::from_str::<Hardware>(trimmed) {
                    return parsed;
                }
            }
        }
        let os = std::env::consts::OS.to_string();
        let arch = std::env::consts::ARCH.to_string();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let total_ram_bytes = total_ram_bytes();
        let cuda_gpus = if matches!(os.as_str(), "windows" | "linux") {
            probe_cuda_gpus(&os)
        } else {
            Vec::new()
        };
        Self {
            os,
            arch,
            cores,
            total_ram_bytes,
            cuda_gpus,
        }
    }

    pub fn is_apple_silicon(&self) -> bool {
        self.os == "macos" && self.arch == "aarch64"
    }

    pub fn max_cuda_vram_mib(&self) -> u64 {
        self.cuda_gpus.iter().map(|g| g.vram_mib).max().unwrap_or(0)
    }

    pub fn has_accelerator(&self) -> bool {
        self.is_apple_silicon() || !self.cuda_gpus.is_empty()
    }

    pub fn is_low_spec(&self) -> bool {
        self.cores <= 4 || self.total_ram_bytes.is_some_and(|bytes| bytes <= 8 * GIB)
    }

    pub fn bm25_fts_memory_limit_mb(&self) -> u64 {
        match self.total_ram_bytes {
            Some(bytes) if bytes <= 8 * GIB => 64,
            Some(bytes) if bytes <= 16 * GIB => 128,
            None if self.cores <= 4 => 64,
            _ => 256,
        }
    }

    pub fn sparse_index_memory_postings(&self) -> usize {
        match self.total_ram_bytes {
            Some(bytes) if bytes <= 8 * GIB => 4_000_000,
            Some(bytes) if bytes <= 16 * GIB => 8_000_000,
            None if self.cores <= 4 => 4_000_000,
            _ => 32_000_000,
        }
    }

    pub fn bm25_fts_num_workers(&self) -> usize {
        if self.is_low_spec() {
            1
        } else {
            2
        }
    }

    pub fn compaction_num_threads(&self) -> Option<usize> {
        if self.is_low_spec() {
            Some(1)
        } else {
            None
        }
    }

    pub fn sync_batch_max_bytes(&self) -> u64 {
        match self.total_ram_bytes {
            Some(bytes) if bytes <= 8 * GIB => 8 * 1024 * 1024,
            Some(bytes) if bytes <= 16 * GIB => 16 * 1024 * 1024,
            None if self.cores <= 4 => 8 * 1024 * 1024,
            _ => 32 * 1024 * 1024,
        }
    }

    pub fn tokio_worker_threads(&self) -> usize {
        if self.cores <= 2 {
            1
        } else if self.cores <= 4 {
            2
        } else {
            self.cores.saturating_sub(1).clamp(2, 4)
        }
    }

    pub fn min_lance_cpu_threads(&self) -> usize {
        self.bm25_fts_num_workers().saturating_add(1).max(2)
    }

    pub fn lance_cpu_threads_override(&self, existing: Option<&str>) -> Option<usize> {
        let floor = self.min_lance_cpu_threads();
        match existing.and_then(|raw| raw.trim().parse::<usize>().ok()) {
            Some(configured) if configured >= floor => None,
            Some(_) => Some(floor),
            None if self.cores.saturating_sub(2) < floor => Some(floor),
            None => None,
        }
    }

    pub fn recommend(&self) -> HardwareProfile {
        let Some(ram_bytes) = self.total_ram_bytes else {
            return if self.has_accelerator() {
                HardwareProfile::SparseAndBm25
            } else {
                HardwareProfile::Bm25Only
            };
        };

        if self.is_apple_silicon() && ram_bytes >= DENSE_MIN_APPLE_RAM_GIB * GIB {
            return HardwareProfile::Full;
        }
        if self.max_cuda_vram_mib() >= DENSE_MIN_CUDA_VRAM_MIB
            && ram_bytes >= DENSE_MIN_CUDA_HOST_RAM_GIB * GIB
        {
            return HardwareProfile::Full;
        }

        if ram_bytes >= SPLADE_MIN_RAM_GIB * GIB && self.has_accelerator() {
            return HardwareProfile::SparseAndBm25;
        }

        HardwareProfile::Bm25Only
    }

    pub fn summary(&self) -> String {
        let ram = match self.total_ram_bytes {
            Some(bytes) => format!("{:.1} GiB RAM", bytes as f64 / GIB as f64),
            None => "unknown RAM".to_string(),
        };
        let accel = if self.is_apple_silicon() {
            "Apple Silicon (Metal/ANE)".to_string()
        } else if let Some(gpu) = self.cuda_gpus.iter().max_by_key(|g| g.vram_mib) {
            format!(
                "CUDA {} ({:.1} GiB VRAM)",
                gpu.name,
                gpu.vram_mib as f64 / 1024.0
            )
        } else {
            "CPU-only".to_string()
        };
        format!(
            "{}/{}, {}, {} cores, {}",
            self.os, self.arch, ram, self.cores, accel
        )
    }

    pub fn rationale(&self) -> String {
        match self.recommend() {
            HardwareProfile::Full => {
                "dense + SPLADE + BM25 (machine has enough RAM and GPU/Apple Silicon headroom)"
                    .to_string()
            }
            HardwareProfile::SparseAndBm25 => {
                if self.is_apple_silicon() {
                    format!(
                        "SPLADE + BM25 (dense 0.6B skipped below {DENSE_MIN_APPLE_RAM_GIB} GiB unified memory to avoid desktop swap)"
                    )
                } else {
                    format!(
                        "SPLADE + BM25 (dense 0.6B skipped below {}-GB CUDA VRAM)",
                        DENSE_MIN_CUDA_VRAM_MIB / 1000
                    )
                }
            }
            HardwareProfile::Bm25Only => {
                if !self.has_accelerator() {
                    "BM25 only (no discrete GPU detected; skipping neural inference)".to_string()
                } else {
                    format!(
                        "BM25 only (RAM < {SPLADE_MIN_RAM_GIB} GiB; skipping neural models to avoid desktop memory pressure/swap)"
                    )
                }
            }
        }
    }
}

pub fn resolve_auto_retrievers(
    embedder: &str,
    sparse: &str,
    hardware: &Hardware,
) -> (String, String) {
    let (auto_embedder, auto_sparse) = hardware.recommend().retriever_ids();
    let resolved_embedder = if embedder.eq_ignore_ascii_case("auto") {
        auto_embedder.to_string()
    } else {
        embedder.to_string()
    };
    let resolved_sparse = if sparse.eq_ignore_ascii_case("auto") {
        auto_sparse.to_string()
    } else {
        sparse.to_string()
    };
    (resolved_embedder, resolved_sparse)
}

pub fn parse_nvidia_smi(output: &str) -> Vec<CudaGpu> {
    let mut gpus = Vec::new();
    for line in output.lines() {
        let Some((name, vram)) = line.rsplit_once(',') else {
            continue;
        };
        let name = name.trim();
        let Ok(vram_mib) = vram.trim().parse::<u64>() else {
            continue;
        };
        if !name.is_empty() && vram_mib > 0 {
            gpus.push(CudaGpu {
                name: name.to_string(),
                vram_mib,
            });
        }
    }
    gpus
}

fn probe_cuda_gpus(os: &str) -> Vec<CudaGpu> {
    let candidates: &[&str] = if os == "windows" {
        &[
            "nvidia-smi",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ]
    } else {
        &["nvidia-smi"]
    };
    for bin in candidates {
        if let Ok(output) = Command::new(bin)
            .args([
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if output.status.success() {
                let parsed = parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout));
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
    }
    Vec::new()
}

#[cfg(target_os = "macos")]
fn total_ram_bytes() -> Option<u64> {
    unsafe {
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>() as libc::size_t;
        let name = b"hw.memsize\0";
        let ok = libc::sysctlbyname(
            name.as_ptr().cast(),
            (&mut value as *mut u64).cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        );
        (ok == 0).then_some(value)
    }
}

#[cfg(target_os = "linux")]
fn total_ram_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb.saturating_mul(1024))
}

#[cfg(windows)]
fn total_ram_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut status) != 0).then_some(status.ullTotalPhys)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn total_ram_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac(ram_gib: u64, cores: usize) -> Hardware {
        Hardware {
            os: "macos".into(),
            arch: "aarch64".into(),
            cores,
            total_ram_bytes: Some(ram_gib * GIB),
            cuda_gpus: vec![],
        }
    }

    fn win(ram_gib: u64, cores: usize, vram_mib: Option<u64>) -> Hardware {
        Hardware {
            os: "windows".into(),
            arch: "x86_64".into(),
            cores,
            total_ram_bytes: Some(ram_gib * GIB),
            cuda_gpus: vram_mib
                .map(|v| {
                    vec![CudaGpu {
                        name: "NVIDIA RTX".into(),
                        vram_mib: v,
                    }]
                })
                .unwrap_or_default(),
        }
    }

    #[test]
    fn apple_silicon_profiles_follow_vm_measured_cutoffs() {
        assert_eq!(mac(8, 8).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(mac(12, 8).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(mac(16, 8).recommend(), HardwareProfile::SparseAndBm25);
        assert_eq!(mac(18, 12).recommend(), HardwareProfile::SparseAndBm25);
        assert_eq!(mac(24, 8).recommend(), HardwareProfile::Full);
        assert_eq!(mac(32, 10).recommend(), HardwareProfile::Full);
        assert_eq!(mac(64, 16).recommend(), HardwareProfile::Full);
    }

    #[test]
    fn windows_profiles_require_discrete_gpu_for_dense_and_splade() {
        assert_eq!(win(8, 8, None).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(win(16, 2, None).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(win(16, 4, None).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(win(32, 12, None).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(win(64, 16, None).recommend(), HardwareProfile::Bm25Only);
        assert_eq!(
            win(16, 8, Some(6144)).recommend(),
            HardwareProfile::SparseAndBm25
        );
        assert_eq!(win(16, 8, Some(8188)).recommend(), HardwareProfile::Full);
        assert_eq!(win(8, 8, Some(8188)).recommend(), HardwareProfile::Bm25Only);
    }

    #[test]
    fn explicit_flags_always_override_auto_hardware_plan() {
        let low = win(8, 2, None);
        assert_eq!(
            resolve_auto_retrievers("auto", "auto", &low),
            (NONE_EMBEDDER_ID.to_string(), NONE_SPARSE_ID.to_string())
        );
        assert_eq!(
            resolve_auto_retrievers("openai:text-embedding-3-small", "auto", &low),
            (
                "openai:text-embedding-3-small".to_string(),
                NONE_SPARSE_ID.to_string()
            )
        );
        assert_eq!(
            resolve_auto_retrievers("auto", DEFAULT_SPARSE_ID, &low),
            (NONE_EMBEDDER_ID.to_string(), DEFAULT_SPARSE_ID.to_string())
        );
    }

    #[test]
    fn parse_nvidia_smi_extracts_gpu_names_and_vram() {
        let sample = "NVIDIA GeForce RTX 4060, 8188\nNVIDIA TITAN Xp, 12288\n";
        let gpus = parse_nvidia_smi(sample);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4060");
        assert_eq!(gpus[0].vram_mib, 8188);
        assert_eq!(gpus[1].vram_mib, 12288);
    }

    #[test]
    fn probe_runs_on_this_machine_without_failing() {
        let hw = Hardware::probe();
        assert!(hw.cores >= 1);
        assert!(hw.total_ram_bytes.is_some());
        assert!(!hw.summary().is_empty());
        assert!(!hw.rationale().is_empty());
    }

    #[test]
    fn lance_cpu_threads_override_prevents_single_thread_pool_deadlock() {
        let two_core = win(8, 2, None);
        assert_eq!(two_core.min_lance_cpu_threads(), 2);
        assert_eq!(two_core.lance_cpu_threads_override(None), Some(2));
        assert_eq!(two_core.lance_cpu_threads_override(Some("1")), Some(2));
        assert_eq!(two_core.lance_cpu_threads_override(Some("2")), None);

        let four_core = win(16, 4, None);
        assert_eq!(four_core.min_lance_cpu_threads(), 2);
        assert_eq!(four_core.lance_cpu_threads_override(None), None);
        assert_eq!(four_core.lance_cpu_threads_override(Some("1")), Some(2));

        let sixteen_core = win(32, 16, None);
        assert_eq!(sixteen_core.min_lance_cpu_threads(), 3);
        assert_eq!(sixteen_core.lance_cpu_threads_override(None), None);
        assert_eq!(sixteen_core.lance_cpu_threads_override(Some("2")), Some(3));
        assert_eq!(sixteen_core.lance_cpu_threads_override(Some("4")), None);
    }

    #[test]
    fn sparse_index_memory_postings_scales_with_host_ram() {
        assert_eq!(win(8, 4, None).sparse_index_memory_postings(), 4_000_000);
        assert_eq!(win(16, 8, None).sparse_index_memory_postings(), 8_000_000);
        assert_eq!(win(32, 16, None).sparse_index_memory_postings(), 32_000_000);
    }
}
