use std::{
	net::SocketAddr,
	sync::{
		Arc, Mutex,
		atomic::{AtomicBool, AtomicU64, Ordering},
	},
	time::{Duration, Instant},
};

use crate::{
	Error, Result,
	net::{TcpFramed, TcpListener, TcpStream},
};

use super::{ProcessGroup, ReduceOp, reduce_f32_slices, reduce_f64_slices, reduce_u64_slices};

const WIRE_MAGIC: [u8; 4] = *b"OADP";
const WIRE_VERSION: u16 = 1;
const CHUNK_BYTES: usize = 8 * 1024 * 1024;
const HEADER_BYTES: usize = 26;

const OP_BARRIER: u8 = 1;
const OP_BROADCAST: u8 = 2;
const OP_ALL_REDUCE_F32: u8 = 3;
const OP_ALL_REDUCE_F64: u8 = 4;
const OP_ALL_REDUCE_U64: u8 = 5;
const OP_ALL_GATHER: u8 = 6;
const OP_ABORT: u8 = 0xff;

const fn reduce_code(op: ReduceOp) -> u8 {
	match op {
		ReduceOp::Sum => 1,
		ReduceOp::Mean => 2,
		ReduceOp::Max => 3,
		ReduceOp::Min => 4,
	}
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FrameHeader {
	seq: u64,
	op: u8,
	reduce_op: u8,
	root: u32,
	byte_len: u64,
}

impl FrameHeader {
	fn encode(self) -> [u8; HEADER_BYTES] {
		let mut out = [0_u8; HEADER_BYTES];
		out[0..4].copy_from_slice(&WIRE_MAGIC);
		out[4..12].copy_from_slice(&self.seq.to_le_bytes());
		out[12] = self.op;
		out[13] = self.reduce_op;
		out[14..18].copy_from_slice(&self.root.to_le_bytes());
		out[18..26].copy_from_slice(&self.byte_len.to_le_bytes());
		out
	}

	fn decode(bytes: &[u8]) -> Result<Self> {
		if bytes.len() != HEADER_BYTES || bytes[0..4] != WIRE_MAGIC {
			return Err(Error::data_loss(
				"malformed distributed TCP collective header",
			));
		}
		Ok(Self {
			seq: u64::from_le_bytes(bytes[4..12].try_into().expect("8 bytes")),
			op: bytes[12],
			reduce_op: bytes[13],
			root: u32::from_le_bytes(bytes[14..18].try_into().expect("4 bytes")),
			byte_len: u64::from_le_bytes(bytes[18..26].try_into().expect("8 bytes")),
		})
	}
}

enum TcpRoleState {
	Single,
	Rank0 { peers: Vec<TcpStream> },
	Worker { stream: TcpStream },
}

/// Rank-0 TCP listener and rendezvous handshake coordinator.
pub struct TcpRendezvous {
	listener: TcpListener,
	world_size: usize,
	timeout: Duration,
}

impl TcpRendezvous {
	/// Bind a rank-0 TCP rendezvous listener for `world_size` participants.
	///
	/// Passing `port = 0` lets the operating system assign an ephemeral port,
	/// discoverable through [`Self::port`] or [`Self::local_addr`].
	///
	/// # Errors
	///
	/// Returns `InvalidArgument` if `world_size == 0` or the bind host is invalid,
	/// or `Io` if socket binding fails.
	pub fn bind(host: &str, port: u16, world_size: usize, timeout: Duration) -> Result<Self> {
		if world_size == 0 {
			return Err(Error::invalid_argument(
				"TCP rendezvous requires world_size > 0",
			));
		}
		let backlog = i32::try_from(world_size.max(16)).unwrap_or(128);
		let listener = TcpListener::bind(host, port, backlog)?;
		Ok(Self {
			listener,
			world_size,
			timeout,
		})
	}

	/// Return the bound TCP port.
	#[must_use]
	pub const fn port(&self) -> u16 {
		self.listener.port()
	}

	/// Return the bound socket address.
	#[must_use]
	pub const fn local_addr(&self) -> SocketAddr {
		self.listener.local_addr()
	}

	/// Accept all worker ranks `1..world_size`, validate the cluster handshake,
	/// and return rank 0's [`TcpProcessGroup`].
	///
	/// # Errors
	///
	/// Returns `InvalidArgument` / `DataLoss` for malformed or duplicate peer
	/// handshakes, or `Io` on accept/read/write failure.
	pub fn accept_rank0(mut self) -> Result<Arc<TcpProcessGroup>> {
		if self.world_size == 1 {
			self.listener.close();
			return Ok(Arc::new(TcpProcessGroup {
				rank: 0,
				world_size: 1,
				seq: AtomicU64::new(0),
				aborted: AtomicBool::new(false),
				abort_reason: Mutex::new(None),
				shutdown_handles: Mutex::new(Vec::new()),
				role: Mutex::new(TcpRoleState::Single),
			}));
		}

		let mut slots: Vec<Option<TcpStream>> = (0..self.world_size).map(|_| None).collect();
		let mut shutdown_handles = Vec::with_capacity(self.world_size - 1);
		for _ in 1..self.world_size {
			let mut stream = self.listener.accept()?;
			stream.set_io_timeout(self.timeout)?;
			let hello = TcpFramed::read_message(&mut stream, 64)?;
			if hello.len() != 14 || hello[0..4] != WIRE_MAGIC {
				return Err(Error::data_loss("malformed TCP distributed hello"));
			}
			let version = u16::from_le_bytes(hello[4..6].try_into().expect("2 bytes"));
			let peer_rank = u32::from_le_bytes(hello[6..10].try_into().expect("4 bytes")) as usize;
			let peer_world = u32::from_le_bytes(hello[10..14].try_into().expect("4 bytes")) as usize;
			if version != WIRE_VERSION || peer_world != self.world_size {
				return Err(Error::invalid_argument(format!(
					"TCP peer handshake mismatch: version {version}, world_size {peer_world} (expected {WIRE_VERSION}, {})",
					self.world_size
				)));
			}
			if peer_rank == 0 || peer_rank >= self.world_size {
				return Err(Error::invalid_argument(format!(
					"TCP peer claimed invalid rank {peer_rank} for world_size {}",
					self.world_size
				)));
			}
			if slots[peer_rank].is_some() {
				return Err(Error::already_exists(format!(
					"duplicate TCP rendezvous connection for rank {peer_rank}"
				)));
			}
			shutdown_handles.push(stream.try_clone()?);
			slots[peer_rank] = Some(stream);
		}
		self.listener.close();

		let mut ack = [0_u8; 10];
		ack[0..4].copy_from_slice(&WIRE_MAGIC);
		ack[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
		ack[6..10].copy_from_slice(&(self.world_size as u32).to_le_bytes());

		let mut peers = Vec::with_capacity(self.world_size - 1);
		for stream in slots.into_iter().skip(1) {
			let mut stream = stream.ok_or_else(|| Error::internal("missing accepted rank"))?;
			TcpFramed::write_message(&mut stream, &ack)?;
			peers.push(stream);
		}

		Ok(Arc::new(TcpProcessGroup {
			rank: 0,
			world_size: self.world_size,
			seq: AtomicU64::new(0),
			aborted: AtomicBool::new(false),
			abort_reason: Mutex::new(None),
			shutdown_handles: Mutex::new(shutdown_handles),
			role: Mutex::new(TcpRoleState::Rank0 { peers }),
		}))
	}
}

/// Multi-process / multi-host TCP collective backend built over
/// [`crate::net::TcpFramed`].
pub struct TcpProcessGroup {
	rank: usize,
	world_size: usize,
	seq: AtomicU64,
	aborted: AtomicBool,
	abort_reason: Mutex<Option<String>>,
	shutdown_handles: Mutex<Vec<TcpStream>>,
	role: Mutex<TcpRoleState>,
}

impl TcpProcessGroup {
	/// Connect worker `rank` (`1 <= rank < world_size`) to rank 0's rendezvous
	/// endpoint at `host:port`, retrying connection refusal until `timeout`.
	///
	/// # Errors
	///
	/// Returns `InvalidArgument` for invalid rank/world_size, `DataLoss` for
	/// malformed handshake replies, or `Io` on connection/timeout failure.
	pub fn connect(
		rank: usize,
		world_size: usize,
		host: &str,
		port: u16,
		timeout: Duration,
	) -> Result<Arc<Self>> {
		if world_size == 0 || rank == 0 || rank >= world_size {
			return Err(Error::invalid_argument(format!(
				"TCP worker connect requires 1 <= rank < world_size; got rank {rank}, world_size {world_size}"
			)));
		}
		let deadline = (!timeout.is_zero()).then(|| Instant::now() + timeout);
		let mut stream = loop {
			match TcpStream::connect(host, port) {
				Ok(stream) => break stream,
				Err(error) => {
					if deadline.is_some_and(|limit| Instant::now() >= limit) {
						return Err(error);
					}
					std::thread::sleep(Duration::from_millis(10));
				}
			}
		};
		stream.set_io_timeout(timeout)?;

		let mut hello = [0_u8; 14];
		hello[0..4].copy_from_slice(&WIRE_MAGIC);
		hello[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
		hello[6..10].copy_from_slice(&(rank as u32).to_le_bytes());
		hello[10..14].copy_from_slice(&(world_size as u32).to_le_bytes());
		TcpFramed::write_message(&mut stream, &hello)?;

		let ack = TcpFramed::read_message(&mut stream, 64)?;
		if ack.len() != 10 || ack[0..4] != WIRE_MAGIC {
			return Err(Error::data_loss("malformed TCP distributed hello ack"));
		}
		let version = u16::from_le_bytes(ack[4..6].try_into().expect("2 bytes"));
		let ack_world = u32::from_le_bytes(ack[6..10].try_into().expect("4 bytes")) as usize;
		if version != WIRE_VERSION || ack_world != world_size {
			return Err(Error::invalid_argument(
				"TCP rendezvous handshake ack mismatch",
			));
		}

		let shutdown_handle = stream.try_clone()?;
		Ok(Arc::new(Self {
			rank,
			world_size,
			seq: AtomicU64::new(0),
			aborted: AtomicBool::new(false),
			abort_reason: Mutex::new(None),
			shutdown_handles: Mutex::new(vec![shutdown_handle]),
			role: Mutex::new(TcpRoleState::Worker { stream }),
		}))
	}

	fn check_aborted(&self) -> Result<()> {
		if self.aborted.load(Ordering::Acquire) {
			let reason = self
				.abort_reason
				.lock()
				.unwrap_or_else(|poisoned| poisoned.into_inner())
				.clone()
				.unwrap_or_else(|| "TCP process group aborted".to_owned());
			return Err(Error::aborted(reason));
		}
		Ok(())
	}

	fn record_abort_and_shutdown(&self, reason: &str) {
		{
			let mut guard = self
				.abort_reason
				.lock()
				.unwrap_or_else(|poisoned| poisoned.into_inner());
			if guard.is_none() {
				*guard = Some(reason.to_owned());
			}
		}
		self.aborted.store(true, Ordering::Release);
		let handles = self
			.shutdown_handles
			.lock()
			.unwrap_or_else(|poisoned| poisoned.into_inner());
		for handle in handles.iter() {
			let _ = handle.shutdown();
		}
	}

	fn roundtrip(
		&self,
		op: u8,
		reduce_op: u8,
		root: u32,
		local_payload: &[u8],
		variable_lengths: bool,
		compute: impl FnOnce(Vec<Vec<u8>>) -> Result<Vec<u8>>,
	) -> Result<Vec<u8>> {
		self.check_aborted()?;
		if self.world_size == 1 {
			return compute(vec![local_payload.to_vec()]);
		}

		let seq = self.seq.fetch_add(1, Ordering::AcqRel);
		let mut role = self
			.role
			.lock()
			.unwrap_or_else(|poisoned| poisoned.into_inner());
		self.check_aborted()?;

		let expected_header = FrameHeader {
			seq,
			op,
			reduce_op,
			root,
			byte_len: local_payload.len() as u64,
		};

		match &mut *role {
			TcpRoleState::Single => compute(vec![local_payload.to_vec()]),
			TcpRoleState::Rank0 { peers } => {
				let mut gathered = Vec::with_capacity(self.world_size);
				gathered.push(local_payload.to_vec());

				for (idx, peer) in peers.iter_mut().enumerate() {
					let peer_rank = idx + 1;
					match recv_collective_frame(peer) {
						Ok((header, payload)) => {
							let matches = header.seq == expected_header.seq
								&& header.op == expected_header.op
								&& header.reduce_op == expected_header.reduce_op
								&& header.root == expected_header.root
								&& (variable_lengths || header.byte_len == expected_header.byte_len);
							if !matches {
								let msg =
									format!("TCP collective mismatch from rank {peer_rank} at sequence {seq}");
								broadcast_abort_to_peers(peers, seq, &msg);
								self.record_abort_and_shutdown(&msg);
								return Err(Error::invalid_argument(msg));
							}
							gathered.push(payload);
						}
						Err(error) => {
							let msg = format!("TCP rank {peer_rank} failed at sequence {seq}: {error}");
							broadcast_abort_to_peers(peers, seq, &msg);
							self.record_abort_and_shutdown(&msg);
							return Err(error);
						}
					}
				}

				let reply = match compute(gathered) {
					Ok(reply) => reply,
					Err(error) => {
						broadcast_abort_to_peers(peers, seq, &error.to_string());
						self.record_abort_and_shutdown(&error.to_string());
						return Err(error);
					}
				};
				let reply_header = FrameHeader {
					seq,
					op,
					reduce_op,
					root,
					byte_len: reply.len() as u64,
				};
				for (idx, peer) in peers.iter_mut().enumerate() {
					if let Err(error) = send_collective_frame(peer, reply_header, &reply) {
						let msg = format!("TCP send to rank {} failed: {error}", idx + 1);
						broadcast_abort_to_peers(peers, seq, &msg);
						self.record_abort_and_shutdown(&msg);
						return Err(error);
					}
				}
				Ok(reply)
			}
			TcpRoleState::Worker { stream } => {
				if let Err(error) = send_collective_frame(stream, expected_header, local_payload) {
					self.record_abort_and_shutdown(&error.to_string());
					return Err(error);
				}
				match recv_collective_frame(stream) {
					Ok((header, reply)) => {
						let matches = header.seq == seq
							&& header.op == op
							&& header.reduce_op == reduce_op
							&& header.root == root
							&& (variable_lengths || header.byte_len == local_payload.len() as u64);
						if !matches {
							let msg = format!(
								"TCP rank {} received mismatched reply header at sequence {seq}",
								self.rank
							);
							self.record_abort_and_shutdown(&msg);
							return Err(Error::data_loss(msg));
						}
						Ok(reply)
					}
					Err(error) => {
						self.record_abort_and_shutdown(&error.to_string());
						Err(error)
					}
				}
			}
		}
	}
}

impl ProcessGroup for TcpProcessGroup {
	fn rank(&self) -> usize {
		self.rank
	}

	fn world_size(&self) -> usize {
		self.world_size
	}

	fn barrier(&self) -> Result<()> {
		let _ = self.roundtrip(OP_BARRIER, 0, 0, &[], false, |_| Ok(Vec::new()))?;
		Ok(())
	}

	fn broadcast_bytes(&self, root: usize, data: &mut [u8]) -> Result<()> {
		if root >= self.world_size {
			return Err(Error::invalid_argument(format!(
				"broadcast root {root} exceeds world_size {}",
				self.world_size
			)));
		}
		let root_u32 =
			u32::try_from(root).map_err(|_| Error::out_of_range("broadcast root overflows u32"))?;
		let reply = self.roundtrip(OP_BROADCAST, 0, root_u32, data, false, |mut payloads| {
			Ok(std::mem::take(&mut payloads[root]))
		})?;
		if reply.len() != data.len() {
			return Err(Error::data_loss("broadcast reply length mismatch"));
		}
		data.copy_from_slice(&reply);
		Ok(())
	}

	fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
		let mut send_bytes = Vec::with_capacity(data.len() * 4);
		for &value in data.iter() {
			send_bytes.extend_from_slice(&value.to_le_bytes());
		}
		let reply = self.roundtrip(
			OP_ALL_REDUCE_F32,
			reduce_code(op),
			0,
			&send_bytes,
			false,
			|payloads| {
				let mut slices = Vec::with_capacity(payloads.len());
				for payload in payloads {
					slices.push(decode_f32_vec(&payload)?);
				}
				let reduced = reduce_f32_slices(&slices, op);
				let mut encoded = Vec::with_capacity(reduced.len() * 4);
				for value in reduced {
					encoded.extend_from_slice(&value.to_le_bytes());
				}
				Ok(encoded)
			},
		)?;
		let reduced = decode_f32_vec(&reply)?;
		if reduced.len() != data.len() {
			return Err(Error::data_loss("f32 all-reduce reply length mismatch"));
		}
		data.copy_from_slice(&reduced);
		Ok(())
	}

	fn all_reduce_f64(&self, data: &mut [f64], op: ReduceOp) -> Result<()> {
		let mut send_bytes = Vec::with_capacity(data.len() * 8);
		for &value in data.iter() {
			send_bytes.extend_from_slice(&value.to_le_bytes());
		}
		let reply = self.roundtrip(
			OP_ALL_REDUCE_F64,
			reduce_code(op),
			0,
			&send_bytes,
			false,
			|payloads| {
				let mut slices = Vec::with_capacity(payloads.len());
				for payload in payloads {
					slices.push(decode_f64_vec(&payload)?);
				}
				let reduced = reduce_f64_slices(&slices, op);
				let mut encoded = Vec::with_capacity(reduced.len() * 8);
				for value in reduced {
					encoded.extend_from_slice(&value.to_le_bytes());
				}
				Ok(encoded)
			},
		)?;
		let reduced = decode_f64_vec(&reply)?;
		if reduced.len() != data.len() {
			return Err(Error::data_loss("f64 all-reduce reply length mismatch"));
		}
		data.copy_from_slice(&reduced);
		Ok(())
	}

	fn all_reduce_u64(&self, data: &mut [u64], op: ReduceOp) -> Result<()> {
		let mut send_bytes = Vec::with_capacity(data.len() * 8);
		for &value in data.iter() {
			send_bytes.extend_from_slice(&value.to_le_bytes());
		}
		let reply = self.roundtrip(
			OP_ALL_REDUCE_U64,
			reduce_code(op),
			0,
			&send_bytes,
			false,
			|payloads| {
				let mut slices = Vec::with_capacity(payloads.len());
				for payload in payloads {
					slices.push(decode_u64_vec(&payload)?);
				}
				let reduced = reduce_u64_slices(&slices, op);
				let mut encoded = Vec::with_capacity(reduced.len() * 8);
				for value in reduced {
					encoded.extend_from_slice(&value.to_le_bytes());
				}
				Ok(encoded)
			},
		)?;
		let reduced = decode_u64_vec(&reply)?;
		if reduced.len() != data.len() {
			return Err(Error::data_loss("u64 all-reduce reply length mismatch"));
		}
		data.copy_from_slice(&reduced);
		Ok(())
	}

	fn all_gather_bytes(&self, send: &[u8]) -> Result<Vec<Vec<u8>>> {
		let reply = self.roundtrip(OP_ALL_GATHER, 0, 0, send, true, |payloads| {
			let mut encoded = Vec::new();
			encoded.extend_from_slice(&(payloads.len() as u32).to_le_bytes());
			for item in &payloads {
				encoded.extend_from_slice(&(item.len() as u64).to_le_bytes());
				encoded.extend_from_slice(item);
			}
			Ok(encoded)
		})?;
		decode_all_gather(&reply, self.world_size)
	}

	fn abort(&self, reason: &str) {
		self.record_abort_and_shutdown(reason);
	}
}

fn broadcast_abort_to_peers(peers: &mut [TcpStream], seq: u64, reason: &str) {
	let reason_bytes = reason.as_bytes();
	let header = FrameHeader {
		seq,
		op: OP_ABORT,
		reduce_op: 0,
		root: 0,
		byte_len: reason_bytes.len() as u64,
	};
	for peer in peers.iter_mut() {
		if peer.is_open() {
			let _ = send_collective_frame(peer, header, reason_bytes);
		}
	}
}

fn send_collective_frame(
	stream: &mut TcpStream,
	header: FrameHeader,
	payload: &[u8],
) -> Result<()> {
	TcpFramed::write_message(stream, &header.encode())?;
	for chunk in payload.chunks(CHUNK_BYTES) {
		TcpFramed::write_message(stream, chunk)?;
	}
	Ok(())
}

fn recv_collective_frame(stream: &mut TcpStream) -> Result<(FrameHeader, Vec<u8>)> {
	let header_bytes = TcpFramed::read_message(stream, HEADER_BYTES)?;
	let header = FrameHeader::decode(&header_bytes)?;
	let byte_len = usize::try_from(header.byte_len)
		.map_err(|_| Error::out_of_range("TCP collective payload length overflows usize"))?;
	let mut payload = Vec::new();
	payload
		.try_reserve_exact(byte_len)
		.map_err(|_| Error::resource_exhausted("TCP collective payload allocation failed"))?;
	let mut chunk_buf = Vec::new();
	while payload.len() < byte_len {
		let remaining = byte_len - payload.len();
		let max_chunk = remaining.min(CHUNK_BYTES);
		TcpFramed::read_message_into(stream, &mut chunk_buf, max_chunk)?;
		if chunk_buf.is_empty() {
			return Err(Error::data_loss("unexpected empty TCP collective chunk"));
		}
		payload.extend_from_slice(&chunk_buf);
	}
	if header.op == OP_ABORT {
		let reason = String::from_utf8_lossy(&payload).into_owned();
		return Err(Error::aborted(reason));
	}
	Ok((header, payload))
}

fn decode_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
	if !bytes.len().is_multiple_of(4) {
		return Err(Error::data_loss(
			"f32 collective payload length not multiple of 4",
		));
	}
	let (chunks, _) = bytes.as_chunks::<4>();
	Ok(
		chunks
			.iter()
			.map(|chunk| f32::from_le_bytes(*chunk))
			.collect(),
	)
}

fn decode_f64_vec(bytes: &[u8]) -> Result<Vec<f64>> {
	if !bytes.len().is_multiple_of(8) {
		return Err(Error::data_loss(
			"f64 collective payload length not multiple of 8",
		));
	}
	let (chunks, _) = bytes.as_chunks::<8>();
	Ok(
		chunks
			.iter()
			.map(|chunk| f64::from_le_bytes(*chunk))
			.collect(),
	)
}

fn decode_u64_vec(bytes: &[u8]) -> Result<Vec<u64>> {
	if !bytes.len().is_multiple_of(8) {
		return Err(Error::data_loss(
			"u64 collective payload length not multiple of 8",
		));
	}
	let (chunks, _) = bytes.as_chunks::<8>();
	Ok(
		chunks
			.iter()
			.map(|chunk| u64::from_le_bytes(*chunk))
			.collect(),
	)
}

fn decode_all_gather(bytes: &[u8], expected_world: usize) -> Result<Vec<Vec<u8>>> {
	if bytes.len() < 4 {
		return Err(Error::data_loss("truncated all-gather payload"));
	}
	let count = u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes")) as usize;
	if count != expected_world {
		return Err(Error::data_loss("all-gather world count mismatch"));
	}
	let mut offset = 4_usize;
	let mut out = Vec::with_capacity(count);
	for _ in 0..count {
		if offset + 8 > bytes.len() {
			return Err(Error::data_loss("truncated all-gather item header"));
		}
		let len = u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes")) as usize;
		offset += 8;
		if offset.checked_add(len).is_none_or(|end| end > bytes.len()) {
			return Err(Error::data_loss("truncated all-gather item body"));
		}
		out.push(bytes[offset..offset + len].to_vec());
		offset += len;
	}
	if offset != bytes.len() {
		return Err(Error::data_loss("trailing bytes in all-gather payload"));
	}
	Ok(out)
}
