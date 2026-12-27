//! Hardware CPU & PCIe NUMA topology discovery and thread affinity pinning.
//!
//! Probes Linux sysfs for hybrid Performance/Efficiency cores (`cpu_core` /
//! `cpu_atom` or `cpuinfo_max_freq`), physical core IDs, L3/CCD cache domains,
//! NUMA nodes, and PCIe device NUMA affinity, with portable fallback on other
//! platforms.

use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Performance tier of a logical CPU core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CoreClass {
	/// High-frequency / full-width performance core (Intel P-core, ARM big, or
	/// all cores on homogeneous CPUs).
	Performance,
	/// Power-efficient core (Intel E-core / Atom, ARM little).
	Efficiency,
}

/// Hardware topology facts for one online logical CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuInfo {
	pub(crate) cpu_id: u32,
	pub(crate) core_id: u32,
	pub(crate) package_id: u32,
	pub(crate) l3_domain: u32,
	pub(crate) numa_node: u32,
	pub(crate) max_khz: u32,
	pub(crate) class: CoreClass,
}

/// Queried host CPU topology used to size, pin, and build hierarchical
/// work-stealing tables for OA's runtime scheduler.
#[derive(Clone, Debug)]
pub(crate) struct HostTopology {
	pub(crate) cpus: Vec<CpuInfo>,
	pub(crate) performance_cpus: Vec<u32>,
	pub(crate) efficiency_cpus: Vec<u32>,
	pub(crate) numa_node_count: usize,
	pub(crate) l3_domain_count: usize,
	pub(crate) is_hybrid: bool,
}

impl HostTopology {
	/// Probe the live host CPU topology once and cache it for the process.
	pub(crate) fn cached() -> &'static Self {
		static TOPOLOGY: OnceLock<HostTopology> = OnceLock::new();
		TOPOLOGY.get_or_init(Self::probe)
	}

	/// Probe the live host CPU topology.
	pub(crate) fn probe() -> Self {
		#[cfg(target_os = "linux")]
		{
			if let Some(topo) = probe_linux_sysfs() {
				return topo;
			}
		}
		Self::fallback_homogeneous(
			std::thread::available_parallelism()
				.map(std::num::NonZeroUsize::get)
				.unwrap_or(4),
		)
	}

	/// Synthesize a homogeneous single-NUMA topology (used on non-Linux or when
	/// sysfs is unavailable in a container/sandbox).
	pub(crate) fn fallback_homogeneous(logical_count: usize) -> Self {
		let count = logical_count.max(1);
		let cpus: Vec<CpuInfo> = (0..count as u32)
			.map(|id| CpuInfo {
				cpu_id: id,
				core_id: id,
				package_id: 0,
				l3_domain: 0,
				numa_node: 0,
				max_khz: 0,
				class: CoreClass::Performance,
			})
			.collect();
		let performance_cpus: Vec<u32> = (0..count as u32).collect();
		Self {
			cpus,
			performance_cpus,
			efficiency_cpus: Vec::new(),
			numa_node_count: 1,
			l3_domain_count: 1,
			is_hybrid: false,
		}
	}

	/// Look up topology metadata for a logical CPU id.
	pub(crate) fn cpu(&self, cpu_id: u32) -> Option<CpuInfo> {
		self.cpus.iter().copied().find(|c| c.cpu_id == cpu_id)
	}

	/// Physical P-core primary logical CPUs (one per physical P-core, avoiding
	/// SMT contention when selecting latency-critical foreground workers).
	pub(crate) fn primary_performance_cpus(&self) -> Vec<u32> {
		let mut seen = BTreeSet::new();
		let mut out = Vec::new();
		for c in &self.cpus {
			if c.class == CoreClass::Performance && seen.insert((c.package_id, c.core_id)) {
				out.push(c.cpu_id);
			}
		}
		if out.is_empty() && !self.cpus.is_empty() {
			out.push(self.cpus[0].cpu_id);
		}
		out
	}

	/// Recommended Foreground (P-core) worker CPU assignments:
	/// - On hybrid CPUs with physical P-cores: use P-core logical CPUs (starting
	///   with one per physical P-core, plus SMT siblings if physical P-core
	///   count is small, capped so at least 1 P-core thread stays responsive for
	///   main/UI + submit on laptops).
	/// - On homogeneous CPUs: up to `max(2, physical_cores - 1)`.
	pub(crate) fn default_foreground_cpus(&self) -> Vec<u32> {
		let primary_p = self.primary_performance_cpus();
		if self.is_hybrid {
			// On hybrid laptops (e.g. 2 P-cores / 4 HT + 8 E-cores), give
			// Foreground all P-core logical CPUs except CPU 0 (reserved for
			// Main/UI/Input) when >= 3 P-threads exist, or all primary P-cores.
			if self.performance_cpus.len() >= 3 {
				let mut out = Vec::with_capacity(self.performance_cpus.len() - 1);
				// Prefer non-primary-UI physical P-cores first, then SMT siblings.
				for &cpu in &primary_p {
					if cpu != self.performance_cpus[0] {
						out.push(cpu);
					}
				}
				for &cpu in &self.performance_cpus {
					if cpu != self.performance_cpus[0] && !out.contains(&cpu) {
						out.push(cpu);
					}
				}
				return out;
			}
			return primary_p;
		}
		if primary_p.len() >= 3 {
			primary_p[1..].to_vec()
		} else {
			primary_p
		}
	}

	/// Recommended Background (E-core / throughput) worker CPU assignments:
	/// - On hybrid CPUs: all Efficiency (E-core) CPUs (capped to a sane default
	///   count by the caller).
	/// - On homogeneous CPUs: secondary SMT siblings if present, else the upper
	///   half of primary CPUs (running at below-normal OS priority).
	pub(crate) fn default_background_cpus(&self) -> Vec<u32> {
		if !self.efficiency_cpus.is_empty() {
			return self.efficiency_cpus.clone();
		}
		let primary: BTreeSet<u32> = self.primary_performance_cpus().into_iter().collect();
		let smt_siblings: Vec<u32> = self
			.cpus
			.iter()
			.filter(|c| !primary.contains(&c.cpu_id))
			.map(|c| c.cpu_id)
			.collect();
		if !smt_siblings.is_empty() {
			return smt_siblings;
		}
		let half = (self.cpus.len() / 2).max(1);
		self.cpus[self.cpus.len().saturating_sub(half)..]
			.iter()
			.map(|c| c.cpu_id)
			.collect()
	}

	/// Recommended background Slang JIT compiler worker count (2..=4 on hybrid
	/// E-cores or multi-core hosts, 1 on tiny <=2-core hosts).
	pub(crate) fn recommended_jit_workers(&self) -> usize {
		if !self.efficiency_cpus.is_empty() {
			(self.efficiency_cpus.len() / 2).clamp(2, 4)
		} else if self.cpus.len() >= 8 {
			3
		} else if self.cpus.len() >= 4 {
			2
		} else {
			1
		}
	}

	/// Build topology-hierarchical steal order for each worker in a pool:
	/// 1. Same L3/CCD cache domain (highest cache warmth, lowest interconnect cost)
	/// 2. Same NUMA node, different L3/CCD
	/// 3. Remote NUMA node (last resort)
	pub(crate) fn build_steal_orders(&self, worker_cpus: &[u32]) -> Vec<Vec<usize>> {
		let infos: Vec<CpuInfo> = worker_cpus
			.iter()
			.map(|&id| {
				self.cpu(id).unwrap_or(CpuInfo {
					cpu_id: id,
					core_id: id,
					package_id: 0,
					l3_domain: 0,
					numa_node: 0,
					max_khz: 0,
					class: CoreClass::Performance,
				})
			})
			.collect();
		let n = infos.len();
		let mut orders = Vec::with_capacity(n);
		for i in 0..n {
			let me = infos[i];
			let mut same_l3 = Vec::new();
			let mut same_numa = Vec::new();
			let mut remote = Vec::new();
			// Rotate starting offset by `i` so adjacent workers don't contend on
			// the exact same first victim.
			for offset in 1..n {
				let j = (i + offset) % n;
				let other = infos[j];
				if other.numa_node == me.numa_node && other.l3_domain == me.l3_domain {
					same_l3.push(j);
				} else if other.numa_node == me.numa_node {
					same_numa.push(j);
				} else {
					remote.push(j);
				}
			}
			let mut order = Vec::with_capacity(n.saturating_sub(1));
			order.extend(same_l3);
			order.extend(same_numa);
			order.extend(remote);
			orders.push(order);
		}
		orders
	}

	/// Concise human-readable summary for the OA runtime startup log.
	pub(crate) fn summary(&self) -> String {
		if self.is_hybrid {
			format!(
				"{} logical ({} P-threads, {} E-cores) · {} L3 · {} NUMA",
				self.cpus.len(),
				self.performance_cpus.len(),
				self.efficiency_cpus.len(),
				self.l3_domain_count,
				self.numa_node_count
			)
		} else {
			format!(
				"{} logical ({} physical) · {} L3 · {} NUMA",
				self.cpus.len(),
				self.primary_performance_cpus().len(),
				self.l3_domain_count,
				self.numa_node_count
			)
		}
	}
}

/// Query the Linux PCIe host NUMA node for a Vulkan device's PCIe address
/// (`domain:bus:device.function`). Returns `None` on non-Linux or when the
/// kernel reports `-1` (single-node / unmapped).
#[allow(dead_code)]
pub(crate) fn query_pcie_numa_node(
	domain: u32,
	bus: u32,
	device: u32,
	function: u32,
) -> Option<u32> {
	#[cfg(target_os = "linux")]
	{
		let path =
			format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.{function}/numa_node");
		let raw = std::fs::read_to_string(path).ok()?;
		let parsed: i32 = raw.trim().parse().ok()?;
		u32::try_from(parsed).ok()
	}
	#[cfg(not(target_os = "linux"))]
	{
		let _ = (domain, bus, device, function);
		None
	}
}

/// Pin the calling OS thread to `cpus` (a non-empty list of logical CPU IDs).
/// Best-effort: returns `true` when the OS applied the affinity mask.
pub(crate) fn pin_current_thread(cpus: &[u32]) -> bool {
	if cpus.is_empty() {
		return false;
	}
	#[cfg(target_os = "linux")]
	{
		// SAFETY: `cpu_set_t` is POD zero-initialized via `CPU_ZERO`, populated
		// only for in-bounds CPU indices (< `CPU_SETSIZE`), and passed to
		// `sched_setaffinity(0, ...)` for the calling thread.
		unsafe {
			let mut set: libc::cpu_set_t = std::mem::zeroed();
			libc::CPU_ZERO(&mut set);
			let mut any = false;
			for &cpu in cpus {
				let idx = cpu as usize;
				if idx < libc::CPU_SETSIZE as usize {
					libc::CPU_SET(idx, &mut set);
					any = true;
				}
			}
			if !any {
				return false;
			}
			libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
		}
	}
	#[cfg(not(target_os = "linux"))]
	{
		let _ = cpus;
		false
	}
}

/// Lower the calling thread's scheduling priority (Linux `nice +5`) so
/// background throughput workers (JIT compilation, texture decode, dataset
/// prefetch) never preempt latency-critical foreground or UI threads.
pub(crate) fn lower_current_thread_priority() {
	#[cfg(target_os = "linux")]
	{
		// SAFETY: `PRIO_PROCESS` with `who = 0` adjusts the calling thread's
		// nice value on Linux; raising nice (+5) requires no privileges and
		// errors are safely ignored on restricted sandboxes.
		unsafe {
			let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 5);
		}
	}
}

/// Parse a Linux cpulist string such as `"0-3,8,10-11"` into sorted CPU IDs.
pub(crate) fn parse_cpu_list(text: &str) -> BTreeSet<u32> {
	let mut out = BTreeSet::new();
	for part in text.trim().split(',') {
		let part = part.trim();
		if part.is_empty() {
			continue;
		}
		if let Some((start, end)) = part.split_once('-') {
			if let (Ok(a), Ok(b)) = (start.trim().parse::<u32>(), end.trim().parse::<u32>()) {
				for cpu in a..=b {
					out.insert(cpu);
				}
			}
		} else if let Ok(cpu) = part.parse::<u32>() {
			out.insert(cpu);
		}
	}
	out
}

#[cfg(target_os = "linux")]
fn probe_linux_sysfs() -> Option<HostTopology> {
	let online_text = std::fs::read_to_string("/sys/devices/system/cpu/online").ok()?;
	let online = parse_cpu_list(&online_text);
	if online.is_empty() {
		return None;
	}
	let pmu_core = std::fs::read_to_string("/sys/devices/cpu_core/cpus")
		.ok()
		.map(|s| parse_cpu_list(&s));
	let pmu_atom = std::fs::read_to_string("/sys/devices/cpu_atom/cpus")
		.ok()
		.map(|s| parse_cpu_list(&s));

	let mut raw_cpus = Vec::with_capacity(online.len());
	let mut max_freq_overall = 0u32;
	let mut min_freq_overall = u32::MAX;
	for cpu_id in online {
		let base = format!("/sys/devices/system/cpu/cpu{cpu_id}");
		let core_id = read_u32(&format!("{base}/topology/core_id")).unwrap_or(cpu_id);
		let package_id = read_u32(&format!("{base}/topology/physical_package_id")).unwrap_or(0);
		let l3_domain = read_u32(&format!("{base}/cache/index3/id")).unwrap_or(package_id);
		let max_khz = read_u32(&format!("{base}/cpufreq/cpuinfo_max_freq")).unwrap_or(0);
		if max_khz > 0 {
			max_freq_overall = max_freq_overall.max(max_khz);
			min_freq_overall = min_freq_overall.min(max_khz);
		}
		let numa_node = find_cpu_numa_node(&base).unwrap_or(0);
		raw_cpus.push(CpuInfo {
			cpu_id,
			core_id,
			package_id,
			l3_domain,
			numa_node,
			max_khz,
			class: CoreClass::Performance,
		});
	}

	let has_pmu_hybrid = pmu_core.as_ref().is_some_and(|s| !s.is_empty())
		&& pmu_atom.as_ref().is_some_and(|s| !s.is_empty());
	let has_freq_hybrid = !has_pmu_hybrid
		&& max_freq_overall > 0
		&& min_freq_overall < max_freq_overall
		&& (min_freq_overall as u64) * 100 <= (max_freq_overall as u64) * 88;
	let freq_threshold = if has_freq_hybrid {
		min_freq_overall + (max_freq_overall - min_freq_overall) / 2
	} else {
		0
	};

	let mut performance_cpus = Vec::new();
	let mut efficiency_cpus = Vec::new();
	let mut numa_set = BTreeSet::new();
	let mut l3_set = BTreeSet::new();

	for cpu in &mut raw_cpus {
		let is_eff = if has_pmu_hybrid {
			pmu_atom.as_ref().is_some_and(|s| s.contains(&cpu.cpu_id))
		} else if has_freq_hybrid {
			cpu.max_khz > 0 && cpu.max_khz < freq_threshold
		} else {
			false
		};
		cpu.class = if is_eff {
			efficiency_cpus.push(cpu.cpu_id);
			CoreClass::Efficiency
		} else {
			performance_cpus.push(cpu.cpu_id);
			CoreClass::Performance
		};
		numa_set.insert(cpu.numa_node);
		l3_set.insert((cpu.numa_node, cpu.l3_domain));
	}

	let is_hybrid = !performance_cpus.is_empty() && !efficiency_cpus.is_empty();
	Some(HostTopology {
		cpus: raw_cpus,
		performance_cpus,
		efficiency_cpus,
		numa_node_count: numa_set.len().max(1),
		l3_domain_count: l3_set.len().max(1),
		is_hybrid,
	})
}

#[cfg(target_os = "linux")]
fn read_u32(path: &str) -> Option<u32> {
	std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(target_os = "linux")]
fn find_cpu_numa_node(cpu_dir: &str) -> Option<u32> {
	for entry in std::fs::read_dir(cpu_dir).ok()?.flatten() {
		let name = entry.file_name();
		if let Some(rest) = name.to_str().and_then(|s| s.strip_prefix("node"))
			&& let Ok(node) = rest.parse::<u32>()
		{
			return Some(node);
		}
	}
	None
}
