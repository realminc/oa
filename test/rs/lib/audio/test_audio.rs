use oa::{
	Audio, ErrorKind,
	audio::{
		AudioCaptureConfig, AudioChannelLayout, AudioEncodeProfile, AudioEncoder, AudioPlayerConfig,
	},
};

#[test]
fn root_exports_are_identities_of_audio_contracts() {
	use std::any::TypeId;

	assert_eq!(TypeId::of::<oa::Audio>(), TypeId::of::<oa::audio::Audio>());
	assert_eq!(
		TypeId::of::<oa::AudioEncoder>(),
		TypeId::of::<oa::audio::AudioEncoder>()
	);
	assert_eq!(
		TypeId::of::<oa::AudioPlayer>(),
		TypeId::of::<oa::audio::AudioPlayer>()
	);
	assert_eq!(
		TypeId::of::<oa::AudioCapture>(),
		TypeId::of::<oa::audio::AudioCapture>()
	);
}

#[test]
fn realtime_session_configs_preserve_donor_defaults() {
	let capture = AudioCaptureConfig::default();
	assert_eq!(capture.sample_rate, 48_000);
	assert_eq!(capture.channel_count, 2);
	assert_eq!(capture.ring_milliseconds, 500);

	let player = AudioPlayerConfig::new("voice.wav");
	assert_eq!(player.uri, std::path::PathBuf::from("voice.wav"));
	assert!(!player.loop_playback);
	assert_eq!(player.ring_milliseconds, 500);
}

#[test]
fn pcm_s16_encoder_packets_flush_and_close_explicitly() -> oa::Result<()> {
	let profile = AudioEncodeProfile {
		sample_rate: 48_000,
		channel_count: 2,
		frames_per_packet: 2,
		..AudioEncodeProfile::default()
	};
	let mut encoder = AudioEncoder::new(profile)?;
	assert!(encoder.is_open());
	assert_eq!(encoder.profile(), Some(&profile));
	assert!(encoder.codec_config().is_empty());
	assert_eq!(encoder.priming_frames(), 0);

	let packets = encoder.encode(&[-1.0, -0.5, 0.0, 0.5, 1.0, f32::NAN])?;
	assert_eq!(packets.len(), 1);
	assert_eq!(packets[0].presentation_frame, 0);
	assert_eq!(packets[0].duration_frames, 2);
	assert_eq!(
		packets[0].bitstream,
		[
			i16::MIN.to_le_bytes(),
			(-16_384_i16).to_le_bytes(),
			0_i16.to_le_bytes(),
			16_384_i16.to_le_bytes(),
		]
		.concat()
	);

	let tail = encoder.flush()?;
	assert_eq!(tail.len(), 1);
	assert_eq!(tail[0].presentation_frame, 2);
	assert_eq!(tail[0].duration_frames, 1);
	assert_eq!(
		tail[0].bitstream,
		[i16::MAX.to_le_bytes(), 0_i16.to_le_bytes()].concat()
	);
	assert!(encoder.flush()?.is_empty());

	encoder.close();
	assert!(!encoder.is_open());
	assert_eq!(encoder.profile(), None);
	assert_eq!(
		encoder.encode(&[0.0, 0.0]).unwrap_err().kind(),
		ErrorKind::FailedPrecondition
	);
	Ok(())
}

#[test]
fn pcm_s16_encoder_rejects_invalid_profiles_and_partial_frames() -> oa::Result<()> {
	for profile in [
		AudioEncodeProfile {
			sample_rate: 0,
			..AudioEncodeProfile::default()
		},
		AudioEncodeProfile {
			channel_count: 0,
			..AudioEncodeProfile::default()
		},
		AudioEncodeProfile {
			channel_count: 9,
			..AudioEncodeProfile::default()
		},
		AudioEncodeProfile {
			frames_per_packet: 0,
			..AudioEncodeProfile::default()
		},
	] {
		assert_eq!(
			AudioEncoder::new(profile).unwrap_err().kind(),
			ErrorKind::InvalidArgument
		);
	}

	let mut encoder = AudioEncoder::new(AudioEncodeProfile {
		channel_count: 2,
		..AudioEncodeProfile::default()
	})?;
	assert_eq!(
		encoder.encode(&[]).unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);
	assert_eq!(
		encoder.encode(&[0.0]).unwrap_err().kind(),
		ErrorKind::InvalidArgument
	);
	Ok(())
}

#[test]
fn channel_count_inference_preserves_ambiguous_three_channel_layout() {
	assert_eq!(
		AudioChannelLayout::for_channel_count(1),
		AudioChannelLayout::Mono
	);
	assert_eq!(
		AudioChannelLayout::for_channel_count(2),
		AudioChannelLayout::Stereo
	);
	assert_eq!(
		AudioChannelLayout::for_channel_count(3),
		AudioChannelLayout::Unknown
	);
	assert_eq!(AudioChannelLayout::Stereo21.channel_count(), Some(3));
}

#[test]
fn wav_f32_writer_emits_checked_ieee_float_header_and_payload() -> oa::Result<()> {
	let samples = [0.0_f32, -0.25, 0.5, 1.0];
	let wav = oa::audio::encode_interleaved_wav_f32(&samples, 48_000, 2)?;
	assert_eq!(&wav[0..4], b"RIFF");
	assert_eq!(&wav[8..16], b"WAVEfmt ");
	assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 3);
	assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2);
	assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 48_000);
	assert_eq!(&wav[38..42], b"data");
	assert_eq!(u32::from_le_bytes(wav[42..46].try_into().unwrap()), 16);
	for (index, expected) in samples.iter().enumerate() {
		let offset = 46 + index * 4;
		assert_eq!(
			f32::from_le_bytes(wav[offset..offset + 4].try_into().unwrap()).to_bits(),
			expected.to_bits()
		);
	}
	Ok(())
}

#[test]
fn wav_writer_rejects_malformed_shapes_and_rates() {
	for (samples, rate, channels) in [
		(&[][..], 48_000, 1),
		(&[0.0, 0.1, 0.2][..], 48_000, 2),
		(&[0.0][..], 0, 1),
		(&[0.0][..], 48_000, 0),
	] {
		let error = oa::audio::encode_interleaved_wav_f32(samples, rate, channels)
			.expect_err("invalid audio input should fail");
		assert_eq!(error.kind(), ErrorKind::InvalidArgument);
	}
}

test_vk!(
	wav_decode_round_trip_preserves_planar_samples_and_metadata,
	runtime,
	{
		let interleaved = [0.0_f32, 1.0, 0.25, 0.75, -0.5, 0.5, -1.0, 0.0];
		let wav = oa::audio::encode_interleaved_wav_f32(&interleaved, 22_050, 2)?;
		let decoded = oa::audio::decode_memory(&wav)?;
		assert_eq!(decoded.channels(), 2);
		assert_eq!(decoded.samples(), 4);
		assert_eq!(decoded.sample_rate(), 22_050);
		assert_eq!(decoded.layout(), AudioChannelLayout::Stereo);
		assert_eq!(decoded.duration_seconds(), 4.0 / 22_050.0);
		assert_eq!(
			decoded.as_matrix().read_f32()?,
			[0.0, 0.25, -0.5, -1.0, 1.0, 0.75, 0.5, 0.0]
		);
		assert_eq!(oa::audio::encode_wav_f32(&decoded)?, wav);
		Ok(())
	}
);

test_vk!(audio_value_rejects_invalid_matrix_metadata, runtime, {
	let mono = oa::Matrix::new_from_f32([1, 4], &[0.0; 4])?;
	assert!(Audio::new(mono.clone(), 0, AudioChannelLayout::Mono).is_err());
	assert!(Audio::new(mono, 48_000, AudioChannelLayout::Stereo).is_err());

	let integer = oa::Matrix::new_from_slice([1, 4], &[0_i32; 4])?;
	assert!(Audio::new(integer, 48_000, AudioChannelLayout::Mono).is_err());
	let rank_one = oa::Matrix::new_from_f32([4], &[0.0; 4])?;
	assert!(Audio::new(rank_one, 48_000, AudioChannelLayout::Mono).is_err());
	assert!(oa::audio::decode_memory(&[]).is_err());
	assert!(oa::audio::decode_memory(b"not audio").is_err());
	Ok(())
});

test_vk!(
	captured_audio_gain_clip_matches_standalone_dispatches,
	runtime,
	{
		let samples: Vec<f32> = (0..514).map(|i| (i % 31 - 15) as f32 / 16.0).collect();
		let input =
			Audio::new_from_planar_f32(&runtime, &samples, 2, 48_000, AudioChannelLayout::Stereo)?;
		let (gain_db, minimum, maximum) = (3.75, -0.375, 0.625);
		let gain = input.gain(gain_db)?;
		gain.as_matrix().read_f32()?;
		let expected = gain.clip(minimum, maximum)?.as_matrix().read_f32()?;

		let (plan, output) = runtime.capture(|| input.gain(gain_db)?.clip(minimum, maximum))?;
		let report: serde_json::Value =
			serde_json::from_str(&plan.debug_report_json("audio gain and clip"))
				.expect("valid execution graph report");
		assert_eq!(report["stats"]["dispatches"], 1);
		assert_eq!(
			report["nodes"][0]["semantic_operations"],
			serde_json::json!([0, 1])
		);
		assert_eq!(output.sample_rate(), input.sample_rate());
		assert_eq!(output.layout(), input.layout());

		runtime.submit(&plan)?.wait()?;
		let actual = output.as_matrix().read_f32()?;
		assert_eq!(actual.len(), expected.len());
		for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
			assert!(
				(actual - expected).abs() <= 1e-6,
				"sample {index}: {actual} != {expected}"
			);
		}
		Ok(())
	}
);

test_vk!(audio_signal_operations_match_host_oracles, runtime, {
	use oa::audio::{BiquadCoefficients, NormalizeAudioConfig, NormalizeAudioMode, ResampleConfig};

	fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
		assert_eq!(actual.len(), expected.len());
		for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
			assert!(
				(actual - expected).abs() <= tolerance,
				"sample {index}: expected {expected}, found {actual}"
			);
		}
	}

	let input = Audio::new_from_planar_f32(
		&runtime,
		&[0.0, 0.25, -0.5, 1.0, 1.0, 0.5, -0.25, -1.0],
		2,
		8_000,
		AudioChannelLayout::Stereo,
	)?;
	close(
		&oa::audio::gain(&input, 6.020_6)?.as_matrix().read_f32()?,
		&[0.0, 0.5, -1.0, 2.0, 2.0, 1.0, -0.5, -2.0],
		2e-5,
	);
	close(
		&oa::audio::clip(&input, -0.3, 0.4)?.as_matrix().read_f32()?,
		&[0.0, 0.25, -0.3, 0.4, 0.4, 0.4, -0.25, -0.3],
		1e-6,
	);
	close(
		&oa::audio::pre_emphasis(&input, 0.5)?
			.as_matrix()
			.read_f32()?,
		&[0.0, 0.25, -0.625, 1.25, 1.0, 0.0, -0.5, -0.875],
		1e-6,
	);
	let mono = oa::audio::to_mono(&input)?;
	assert_eq!(mono.layout(), AudioChannelLayout::Mono);
	assert_eq!(mono.sample_rate(), input.sample_rate());
	close(
		&mono.as_matrix().read_f32()?,
		&[0.5, 0.375, -0.375, 0.0],
		1e-6,
	);
	close(
		&oa::audio::fade(&input, 2, 2)?.as_matrix().read_f32()?,
		&[0.0, 0.125, -0.25, 0.0, 0.0, 0.25, -0.125, 0.0],
		1e-6,
	);
	close(
		&oa::audio::mix(&input, &input, 0.25, 0.75)?
			.as_matrix()
			.read_f32()?,
		&input.as_matrix().read_f32()?,
		1e-6,
	);
	close(
		&oa::audio::biquad(&input, BiquadCoefficients::default())?
			.as_matrix()
			.read_f32()?,
		&input.as_matrix().read_f32()?,
		1e-6,
	);
	close(
		&oa::audio::sos_filter(
			&input,
			&[BiquadCoefficients::default(), BiquadCoefficients::default()],
		)?
		.as_matrix()
		.read_f32()?,
		&input.as_matrix().read_f32()?,
		1e-6,
	);
	let normalized = oa::audio::normalize(
		&input,
		NormalizeAudioConfig {
			target_db: 0.0,
			mode: NormalizeAudioMode::Peak,
		},
	)?;
	assert_eq!(
		normalized
			.as_matrix()
			.read_f32()?
			.into_iter()
			.map(f32::abs)
			.fold(0.0, f32::max),
		1.0
	);
	let db = oa::audio::amplitude_to_db(&input, -40.0)?.read_f32()?;
	close(&db[..4], &[-40.0, -12.041_2, -6.020_6, 0.0], 2e-4);
	assert_eq!(oa::audio::waveform_envelope(&input, 2)?.shape(), [2, 2]);
	close(
		&oa::audio::waveform_envelope(&input, 2)?.read_f32()?,
		&[0.0, 1.0, -1.0, 1.0],
		1e-6,
	);
	let resampled = oa::audio::resample(
		&input,
		ResampleConfig {
			out_rate: 16_000,
			filter_half_width: 8,
		},
	)?;
	assert_eq!(resampled.as_matrix().shape(), [2, 8]);
	assert!(
		resampled
			.as_matrix()
			.read_f32()?
			.iter()
			.all(|value| value.is_finite())
	);
	let dry_reverb = oa::audio::reverb(&input, 0.1, 0.0)?;
	assert_eq!(dry_reverb.samples(), 805);
	let rendered = dry_reverb.as_matrix().read_f32()?;
	close(&rendered[..4], &[0.0, 0.25, -0.5, 1.0], 1e-6);
	assert!(rendered[4..805].iter().all(|value| *value == 0.0));
	Ok(())
});

test_vk!(
	audio_upsampling_writes_past_the_input_dispatch_extent,
	runtime,
	{
		let samples = vec![1.0_f32; 257];
		let input = Audio::new_from_planar_f32(&runtime, &samples, 1, 8_000, AudioChannelLayout::Mono)?;
		let output = oa::audio::resample(
			&input,
			oa::audio::ResampleConfig {
				out_rate: 16_000,
				filter_half_width: 8,
			},
		)?;
		assert_eq!(output.samples(), 514);
		let values = output.as_matrix().read_f32()?;
		// At every integral source position the windowed sinc reproduces the sample,
		// including output 512, beyond the old input-sized two-workgroup dispatch.
		for index in (0..514).step_by(2) {
			assert!(
				(values[index] - 1.0).abs() < 2e-5,
				"output {index}: {}",
				values[index]
			);
		}
		Ok(())
	}
);

test_vk!(audio_feature_transforms_have_checked_layouts, runtime, {
	use oa::audio::{MelConfig, MfccConfig, StftConfig};

	let samples = (0..32)
		.map(|index| (std::f32::consts::TAU * index as f32 / 8.0).sin())
		.collect::<Vec<_>>();
	let input = Audio::new_from_planar_f32(&runtime, &samples, 1, 8_000, AudioChannelLayout::Mono)?;
	let stft_config = StftConfig {
		fft_size: 16,
		hop_size: 8,
		win_size: 16,
		center: false,
		..StftConfig::default()
	};
	let spectrum = oa::audio::stft(&input, stft_config)?;
	assert_eq!(spectrum.shape(), [1, 3, 9]);
	assert!(spectrum.read_f32()?.iter().all(|value| value.is_finite()));

	let mel_config = MelConfig {
		fft_size: 16,
		hop_size: 8,
		num_mels: 4,
		f_min: 0.0,
		f_max: 4_000.0,
		log_scale: true,
		normalize: true,
	};
	let mel = oa::audio::mel_spectrogram(&input, mel_config)?;
	assert_eq!(mel.shape(), [1, 4, 5]);
	assert!(mel.read_f32()?.iter().all(|value| value.is_finite()));
	let coefficients = oa::audio::mfcc(
		&input,
		MfccConfig {
			num_coeffs: 3,
			mel: mel_config,
		},
	)?;
	assert_eq!(coefficients.shape(), [1, 3, 5]);
	assert!(
		coefficients
			.read_f32()?
			.iter()
			.all(|value| value.is_finite())
	);
	Ok(())
});

test_vk!(
	default_audio_player_runs_incremental_session_lifecycle,
	runtime,
	"requires Vulkan plus a default 48 kHz mono output device",
	{
		struct TempAudio(std::path::PathBuf);
		impl Drop for TempAudio {
			fn drop(&mut self) {
				let _ = std::fs::remove_file(&self.0);
			}
		}

		let path = std::env::temp_dir().join(format!("oa-player-{}.wav", std::process::id()));
		let temp = TempAudio(path);
		let wav = oa::audio::encode_interleaved_wav_f32(&vec![0.0; 4_800], 48_000, 1)?;
		std::fs::write(&temp.0, wav).map_err(|error| oa::Error::callback(error.to_string()))?;
		let mut player = oa::AudioPlayer::new_from_uri(&runtime, &temp.0)?;
		assert!(player.is_open());
		assert_eq!(player.sample_rate(), 48_000);
		assert_eq!(player.channel_count(), 1);
		player.play()?;
		std::thread::sleep(std::time::Duration::from_millis(20));
		player.pause();
		player.seek(0)?;
		player.set_muted(true)?;
		assert!(player.is_muted());
		player.close()?;
		assert!(!player.is_open());
		Ok(())
	}
);

test_vk!(
	default_audio_capture_runs_explicit_session_lifecycle,
	runtime,
	"requires Vulkan plus a default 48 kHz stereo input device",
	{
		let mut capture = oa::AudioCapture::open(&runtime, AudioCaptureConfig::default())?;
		assert!(capture.is_open());
		assert!(!capture.is_started());
		capture.start()?;
		assert!(capture.is_started());
		std::thread::sleep(std::time::Duration::from_millis(20));
		if let Some(chunk) = capture.poll(4_096) {
			assert_eq!(chunk.sample_rate, 48_000);
			assert_eq!(chunk.channel_count, 2);
			assert_eq!(chunk.interleaved.len(), chunk.frame_count as usize * 2);
		}
		capture.stop()?;
		assert!(!capture.is_started());
		while capture.poll(4_096).is_some() {}
		std::thread::sleep(std::time::Duration::from_millis(20));
		assert!(
			capture.poll(4_096).is_none(),
			"stopped capture must not deliver frames"
		);
		capture.start()?;
		assert!(capture.is_started());
		std::thread::sleep(std::time::Duration::from_millis(20));
		if let Some(chunk) = capture.poll(4_096) {
			assert_eq!(
				chunk.first_frame_index, 0,
				"restart resets the capture epoch"
			);
		}
		capture.close()?;
		assert!(!capture.is_open());
		Ok(())
	}
);

test_vk!(
	real_wav_flac_and_mp3_assets_decode,
	runtime,
	"requires a hardware Vulkan 1.3 compute device and OA_DATA_DIR/audio/oaNarration assets",
	{
		let asset_root = std::env::var_os("OA_DATA_DIR").expect("OA_DATA_DIR is required");
		let audio_root = std::path::PathBuf::from(asset_root).join("audio");
		let wav = oa::audio::decode_file(audio_root.join("oaNarration.wav"))?;
		let flac = oa::audio::decode_file(audio_root.join("oaNarration.flac"))?;
		assert_eq!(wav.sample_rate(), 24_000);
		assert_eq!(flac.sample_rate(), wav.sample_rate());
		assert_eq!(flac.channels(), wav.channels());
		assert_eq!(flac.samples(), wav.samples());
		let wav_samples = wav.as_matrix().read_f32()?;
		let flac_samples = flac.as_matrix().read_f32()?;
		for index in (0..wav_samples.len()).step_by(31) {
			assert_eq!(flac_samples[index], wav_samples[index]);
		}

		let mp3 = oa::audio::decode_file(audio_root.join("oaNarration.mp3"))?;
		assert_eq!(mp3.sample_rate(), 24_000);
		assert_eq!(mp3.channels(), 1);
		assert!(mp3.samples() > 240_000);
		let mp3_samples = mp3.as_matrix().read_f32()?;
		assert!(mp3_samples.iter().all(|sample| sample.is_finite()));
		let mean_square = mp3_samples
			.iter()
			.map(|sample| f64::from(*sample) * f64::from(*sample))
			.sum::<f64>()
			/ mp3_samples.len() as f64;
		assert!(mean_square.sqrt() > 0.01);
		Ok(())
	}
);

test_vk!(
	real_opus_asset_decodes_through_symphonia_opus,
	runtime,
	"requires a hardware Vulkan 1.3 compute device and OA_DATA_DIR/audio/oaNarration assets",
	{
		use oa::audio::ResampleConfig;
		let asset_root = std::env::var_os("OA_DATA_DIR").expect("OA_DATA_DIR is required");
		let audio_root = std::path::PathBuf::from(asset_root).join("audio");
		let opus = oa::audio::decode_file(audio_root.join("oaNarration.opus"))?;
		assert_eq!(opus.sample_rate(), 48_000);
		assert_eq!(opus.channels(), 1);
		assert_eq!(opus.samples(), 600_960);
		let opus_samples = opus.as_matrix().read_f32()?;
		assert!(opus_samples.iter().all(|sample| sample.is_finite()));
		let rms = (opus_samples
			.iter()
			.map(|sample| f64::from(*sample) * f64::from(*sample))
			.sum::<f64>()
			/ opus_samples.len() as f64)
			.sqrt();
		assert!(rms > 0.05 && rms < 0.3);

		// Content oracle: the lossy Opus decode must still track the PCM
		// reference. SI-SDR against the resampled WAV original pins the
		// pre-skip/trim alignment, which a pure statistics check would miss.
		let wav = oa::audio::decode_file(audio_root.join("oaNarration.wav"))?;
		let wav_48k = wav.resample(ResampleConfig {
			out_rate: 48_000,
			..Default::default()
		})?;
		let overlap = opus_samples.len().min(wav_48k.samples());
		let estimate = oa::Matrix::new_from_f32([1, overlap], &opus_samples[..overlap])?;
		let reference =
			oa::Matrix::new_from_f32([1, overlap], &wav_48k.as_matrix().read_f32()?[..overlap])?;
		let si_sdr = oa::ml::metric::si_sdr(&estimate, &reference)?;
		assert!(
			si_sdr > 10.0,
			"Opus decode SI-SDR vs WAV reference: {si_sdr}"
		);
		Ok(())
	}
);

test_vk!(
	stft_window_and_zero_win_size_match_independent_dft,
	runtime,
	{
		use oa::audio::{StftConfig, StftWindow};
		let samples = (0..16)
			.map(|index| (std::f32::consts::TAU * index as f32 / 8.0).sin())
			.collect::<Vec<_>>();
		let input = Audio::new_from_planar_f32(&runtime, &samples, 1, 8_000, AudioChannelLayout::Mono)?;
		for window in [
			StftWindow::Hann,
			StftWindow::Hamming,
			StftWindow::Blackman,
			StftWindow::Rectangular,
		] {
			let output = oa::audio::stft(
				&input,
				StftConfig {
					fft_size: 16,
					hop_size: 16,
					win_size: 0,
					window,
					center: false,
				},
			)?;
			assert_eq!(output.shape(), [1, 1, 9]);
			let actual = output.read_f32()?;
			for (bin, magnitude) in actual.into_iter().enumerate() {
				let mut real = 0.0_f64;
				let mut imaginary = 0.0_f64;
				for (index, sample) in samples.iter().enumerate() {
					let phase = std::f64::consts::TAU * index as f64 / 16.0;
					let weight = match window {
						StftWindow::Hann => 0.5 - 0.5 * phase.cos(),
						StftWindow::Hamming => 0.54 - 0.46 * phase.cos(),
						StftWindow::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
						StftWindow::Rectangular => 1.0,
					};
					let angle = std::f64::consts::TAU * bin as f64 * index as f64 / 16.0;
					real += f64::from(*sample) * weight * angle.cos();
					imaginary -= f64::from(*sample) * weight * angle.sin();
				}
				let expected = real.hypot(imaginary);
				assert!(
					(f64::from(magnitude) - expected).abs() < 1e-4,
					"window {window:?}, bin {bin}: {magnitude} != {expected}"
				);
			}
		}
		Ok(())
	}
);

#[test]
fn generated_dsp_config_defaults_preserve_donor_contracts() {
	use oa::audio::{
		BiquadCoefficients, MelConfig, MfccConfig, NormalizeAudioConfig, NormalizeAudioMode,
		ResampleConfig, StftConfig, StftWindow,
	};
	let normalize = NormalizeAudioConfig::default();
	assert_eq!(normalize.target_db, -3.0);
	assert_eq!(normalize.mode, NormalizeAudioMode::Peak);
	assert_eq!(NormalizeAudioMode::default(), NormalizeAudioMode::Peak);
	let resample = ResampleConfig::default();
	assert_eq!(
		(resample.out_rate, resample.filter_half_width),
		(16_000, 64)
	);
	let biquad = BiquadCoefficients::default();
	assert_eq!(
		[biquad.b0, biquad.b1, biquad.b2, biquad.a1, biquad.a2],
		[1.0, 0.0, 0.0, 0.0, 0.0]
	);
	let stft = StftConfig::default();
	assert_eq!(
		(stft.fft_size, stft.hop_size, stft.win_size),
		(1_024, 256, 0)
	);
	assert_eq!(stft.window, StftWindow::Hann);
	assert_eq!(StftWindow::default(), StftWindow::Hann);
	assert!(stft.center);
	let mel = MelConfig::default();
	assert_eq!((mel.fft_size, mel.hop_size, mel.num_mels), (1_024, 256, 80));
	assert_eq!((mel.f_min, mel.f_max), (0.0, 0.0));
	assert!(mel.log_scale);
	assert!(!mel.normalize);
	let mfcc = MfccConfig::default();
	assert_eq!(mfcc.num_coeffs, 13);
	assert_eq!(mfcc.mel, mel);
}

test_vk!(stft_complex_matches_magnitude_spectrum, runtime, {
	use oa::audio::{StftConfig, stft, stft_complex};
	let samples = (0..512)
		.map(|index| {
			let phase = index as f32;
			(0.4 * (std::f32::consts::TAU * phase / 16.0).sin())
				+ (0.2 * (std::f32::consts::TAU * phase / 7.0).cos())
		})
		.collect::<Vec<_>>();
	let input = Audio::new_from_planar_f32(&runtime, &samples, 1, 48_000, AudioChannelLayout::Mono)?;
	let config = StftConfig {
		fft_size: 64,
		hop_size: 16,
		win_size: 0,
		center: true,
		..StftConfig::default()
	};
	let complex = stft_complex(&input, config)?;
	assert_eq!(complex.shape(), [1, 33, 33, 2]);
	let magnitude = stft(&input, config)?;
	assert_eq!(magnitude.shape(), [1, 33, 33]);
	let complex_values = complex.read_f32()?;
	let magnitude_values = magnitude.read_f32()?;
	for (bin, expected) in magnitude_values.iter().enumerate() {
		let real = complex_values[bin * 2];
		let imaginary = complex_values[bin * 2 + 1];
		let actual = (real * real + imaginary * imaginary).sqrt();
		assert!(
			(actual - expected).abs() < 1e-5,
			"bin {bin}: complex magnitude {actual} != stft {expected}"
		);
	}
	Ok(())
});

test_vk!(istft_roundtrip_reconstructs_audio, runtime, {
	use oa::audio::{IstftConfig, StftConfig, StftWindow, istft, stft_complex};
	let sample_count = 1_024usize;
	let samples = (0..sample_count)
		.map(|index| {
			let phase = index as f32;
			(0.5 * (std::f32::consts::TAU * phase / 32.0).sin())
				+ (0.3 * (std::f32::consts::TAU * phase / 11.0).cos())
				+ 0.1 * (phase * 0.37).sin()
		})
		.collect::<Vec<_>>();
	let input = Audio::new_from_planar_f32(&runtime, &samples, 1, 48_000, AudioChannelLayout::Mono)?;
	for window in [StftWindow::Hann, StftWindow::Rectangular] {
		let stft_config = StftConfig {
			fft_size: 256,
			hop_size: 64,
			win_size: 0,
			window,
			center: true,
		};
		let complex = stft_complex(&input, stft_config)?;
		let output = istft(
			&complex,
			IstftConfig {
				fft_size: 256,
				hop_size: 64,
				win_size: 0,
				window,
				center: true,
				sample_rate: 48_000,
			},
		)?;
		assert_eq!(output.channels(), 1);
		assert_eq!(output.samples(), sample_count);
		assert_eq!(output.sample_rate(), 48_000);
		let reconstructed = output.as_matrix().read_f32()?;
		for (index, (actual, expected)) in reconstructed.iter().zip(&samples).enumerate() {
			assert!(
				(actual - expected).abs() < 1e-4,
				"sample {index}: reconstructed {actual} != {expected}"
			);
		}
	}
	Ok(())
});

test_vk!(istft_rejects_invalid_inputs, runtime, {
	use oa::audio::{IstftConfig, istft};
	let matrix = oa::Matrix::new_from_f32_on(&runtime, [1, 4, 9, 2], &[0.0; 72])?;
	let config = IstftConfig {
		fft_size: 16,
		hop_size: 4,
		sample_rate: 48_000,
		..IstftConfig::default()
	};
	assert!(istft(&matrix, config).is_ok());
	assert!(
		istft(
			&matrix,
			IstftConfig {
				fft_size: 32,
				..config
			}
		)
		.is_err()
	);
	assert!(
		istft(
			&matrix,
			IstftConfig {
				fft_size: 12,
				..config
			}
		)
		.is_err()
	);
	assert!(
		istft(
			&matrix,
			IstftConfig {
				hop_size: 0,
				..config
			}
		)
		.is_err()
	);
	assert!(
		istft(
			&matrix,
			IstftConfig {
				sample_rate: 0,
				..config
			}
		)
		.is_err()
	);
	let rank_two = oa::Matrix::new_from_f32_on(&runtime, [4, 9], &[0.0; 36])?;
	assert!(istft(&rank_two, config).is_err());
	Ok(())
});

test_vk!(noise_like_is_deterministic_per_seed, runtime, {
	let samples: Vec<f32> = (0..128).map(|i| (i as f32 * 0.02).sin()).collect();
	let audio = Audio::new_from_planar_f32(&runtime, &samples, 1, 8_000, AudioChannelLayout::Mono)?;
	let first = oa::audio::noise_like(&audio, oa::audio::NoiseDistribution::Gaussian, 0.1, 42)?;
	let repeat = oa::audio::noise_like(&audio, oa::audio::NoiseDistribution::Gaussian, 0.1, 42)?;
	let other = oa::audio::noise_like(&audio, oa::audio::NoiseDistribution::Gaussian, 0.1, 43)?;
	let uniform = oa::audio::noise_like(&audio, oa::audio::NoiseDistribution::Uniform, 0.5, 42)?;
	assert_eq!(
		first.as_matrix().read_f32()?,
		repeat.as_matrix().read_f32()?
	);
	assert_ne!(first.as_matrix().read_f32()?, other.as_matrix().read_f32()?);
	assert!(
		uniform
			.as_matrix()
			.read_f32()?
			.iter()
			.all(|v| v.abs() <= 0.5 + f32::EPSILON)
	);
	assert!(oa::audio::noise_like(&audio, oa::audio::NoiseDistribution::Gaussian, -1.0, 42).is_err());
	assert!(
		oa::audio::noise_like(&audio, oa::audio::NoiseDistribution::Gaussian, f32::NAN, 42).is_err()
	);
	Ok(())
});

test_vk!(mix_snr_reaches_target_signal_to_noise_ratio, runtime, {
	let samples: Vec<f32> = (0..4096)
		.map(|i| ((i as f32 * 0.05).sin() + 0.5 * (i as f32 * 0.13).cos()) * 0.5)
		.collect();
	let signal = Audio::new_from_planar_f32(&runtime, &samples, 1, 8_000, AudioChannelLayout::Mono)?;
	let noise = oa::audio::noise_like(&signal, oa::audio::NoiseDistribution::Gaussian, 0.2, 7)?;
	let snr_db = 10.0_f32;
	let mixed = oa::audio::mix_snr(&signal, &noise, snr_db)?;
	let signal_read = signal.as_matrix().read_f32()?;
	let mixed_read = mixed.as_matrix().read_f32()?;
	// Host oracle: measured SNR between signal and the injected noise component.
	let mut signal_power = 0.0f64;
	let mut residual_power = 0.0f64;
	for (s, m) in signal_read.iter().zip(mixed_read.iter()) {
		signal_power += f64::from(*s) * f64::from(*s);
		let residual = f64::from(m - s);
		residual_power += residual * residual;
	}
	let measured_snr_db = 10.0 * (signal_power / residual_power).log10() as f32;
	assert!(
		(measured_snr_db - snr_db).abs() < 0.25,
		"measured SNR {measured_snr_db} dB differs from target {snr_db} dB"
	);
	let mismatched = oa::audio::noise_like(
		&Audio::new_from_planar_f32(&runtime, &samples[..64], 1, 8_000, AudioChannelLayout::Mono)?,
		oa::audio::NoiseDistribution::Gaussian,
		0.2,
		7,
	)?;
	assert!(oa::audio::mix_snr(&signal, &mismatched, snr_db).is_err());
	assert!(oa::audio::mix_snr(&signal, &noise, f32::INFINITY).is_err());
	Ok(())
});

test_vk!(
	captured_batched_transform_plan_reuses_inputs_across_streams,
	runtime,
	{
		use oa::audio::{IstftConfig, StftConfig, StftWindow, istft, pad_to, stack, stft_complex};

		// Two variable-length clips stack into one channel-row batch, the
		// inter-stream packing the roadmap assigns to variable-length inputs.
		let samples_a = deterministic_values(1_024, 11);
		let samples_b = deterministic_values(640, 29);
		let mut stream_a = samples_a.clone();
		stream_a.extend_from_slice(&samples_b);
		stream_a.resize(2_048, 0.0);
		let clip_a =
			Audio::new_from_planar_f32(&runtime, &samples_a, 1, 48_000, AudioChannelLayout::Mono)?;
		let clip_b =
			Audio::new_from_planar_f32(&runtime, &samples_b, 1, 48_000, AudioChannelLayout::Mono)?;
		let batched = stack(&[pad_to(&clip_a, 1_024)?, pad_to(&clip_b, 1_024)?])?;
		assert_eq!(batched.channels(), 2);
		assert_eq!(batched.samples(), 1_024);

		let stft_config = StftConfig {
			fft_size: 256,
			hop_size: 64,
			win_size: 0,
			window: StftWindow::Hann,
			center: true,
		};
		let istft_config = IstftConfig {
			fft_size: 256,
			hop_size: 64,
			win_size: 0,
			window: StftWindow::Hann,
			center: true,
			sample_rate: 48_000,
		};
		let expected_a = istft(&stft_complex(&batched, stft_config)?, istft_config)?
			.as_matrix()
			.read_f32()?;

		// The waveform input is consumed by the staged FFT dispatches, so its
		// stable slot supports the upload ring on every execution profile.
		let (mut plan, output) = runtime.capture(|| {
			let spectrum = stft_complex(&batched, stft_config)?;
			istft(&spectrum, istft_config)
		})?;
		assert_eq!(output.channels(), 2);
		assert_eq!(output.samples(), 1_024);

		runtime.submit(&plan)?.wait()?;
		let first = output.as_matrix().read_f32()?;
		assert_eq!(first.len(), expected_a.len());
		for (index, (actual, expected)) in first.iter().zip(&expected_a).enumerate() {
			assert!(
				(actual - expected).abs() <= 1e-4,
				"batch A sample {index}: plan {actual} != eager {expected}"
			);
		}

		// Each stream stages its upload into the next ring slot while the
		// previous replay is still in flight, then waits and reads the shared
		// output slot in submission order before the next replay begins.
		let oracle = |samples: &[f32]| -> oa::Result<Vec<f32>> {
			let batch =
				Audio::new_from_planar_f32(&runtime, samples, 2, 48_000, AudioChannelLayout::Stereo)?;
			istft(&stft_complex(&batch, stft_config)?, istft_config)?
				.as_matrix()
				.read_f32()
		};
		// Streams B and C stage into successive ring slots; the istft overlap-add
		// accumulators are re-zeroed by dedicated clip dispatches inside the
		// captured graph, so each replay is independent of prior submissions.
		let stream_b = deterministic_values(2_048, 53);
		plan.upload_matrix_input(batched.as_matrix(), &stream_b)?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output
			.as_matrix()
			.read_f32()?
			.iter()
			.zip(oracle(&stream_b)?)
			.enumerate()
		{
			assert!(
				(actual - expected).abs() <= 1e-4,
				"batch B sample {index}: plan {actual} != eager {expected}"
			);
		}

		let stream_c = deterministic_values(2_048, 97);
		plan.upload_matrix_input(batched.as_matrix(), &stream_c)?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output
			.as_matrix()
			.read_f32()?
			.iter()
			.zip(oracle(&stream_c)?)
			.enumerate()
		{
			assert!(
				(actual - expected).abs() <= 1e-4,
				"batch C sample {index}: plan {actual} != eager {expected}"
			);
		}

		// The ring wraps to the original input buffer; that binding set was
		// recorded already, so the fourth replay is a command-cache hit that
		// reproduces stream A's output up to istft's atomic overlap-add ordering,
		// which is not bit-deterministic between submissions.
		plan.upload_matrix_input(batched.as_matrix(), &stream_a)?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output
			.as_matrix()
			.read_f32()?
			.iter()
			.zip(&first)
			.enumerate()
		{
			assert!(
				(actual - expected).abs() <= 1e-4,
				"ring-wrap sample {index}: replay {actual} != first {expected}"
			);
		}

		// A read-only rebind swaps the input for a caller-owned buffer on the
		// final replay; it is a terminal swap for this plan because the upload
		// ring is released once an external binding replaces it.
		let stream_d = deterministic_values(2_048, 149);
		let matrix_d = oa::Matrix::new_from_f32_on(&runtime, [2, 1_024], &stream_d)?;
		plan.bind_matrix_input(batched.as_matrix(), &matrix_d)?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output
			.as_matrix()
			.read_f32()?
			.iter()
			.zip(oracle(&stream_d)?)
			.enumerate()
		{
			assert!(
				(actual - expected).abs() <= 1e-4,
				"batch D sample {index}: plan {actual} != eager {expected}"
			);
		}

		let diagnostics = plan.diagnostics();
		assert_eq!(diagnostics.submission_count(), 5);
		assert_eq!(diagnostics.input_upload_count(), 3);
		assert_eq!(diagnostics.input_rebinding_count(), 1);
		assert_eq!(diagnostics.command_recording_count(), 4);
		assert_eq!(diagnostics.command_cache_hit_count(), 1);
		assert_eq!(diagnostics.fallback_count(), 0);
		// input, scratch, norm and output persist as captured plan resources.
		assert!(diagnostics.captured_resource_count() >= 4);
		Ok(())
	}
);

test_vk!(
	captured_augmentation_plan_replays_deterministically,
	runtime,
	{
		let samples = deterministic_values(4_096, 31);
		let signal =
			Audio::new_from_planar_f32(&runtime, &samples, 1, 16_000, AudioChannelLayout::Mono)?;
		let recipe = || -> oa::Result<Audio> {
			let noise = oa::audio::noise_like(&signal, oa::audio::NoiseDistribution::Gaussian, 0.2, 42)?;
			oa::audio::mix_snr(&signal, &noise, 5.0)
		};
		let (plan, output) = runtime.capture(recipe)?;
		let measure_snr_db = |mixed: &[f32]| {
			let mut signal_power = 0.0f64;
			let mut residual_power = 0.0f64;
			for (clean, mixed) in samples.iter().zip(mixed.iter()) {
				signal_power += f64::from(*clean) * f64::from(*clean);
				let residual = f64::from(mixed - clean);
				residual_power += residual * residual;
			}
			10.0 * (signal_power / residual_power).log10() as f32
		};

		// Each replay advances the Philox counter: fresh noise per epoch while the
		// mixture stays on its 5 dB recipe.
		runtime.submit(&plan)?.wait()?;
		let first = output.as_matrix().read_f32()?;
		runtime.submit(&plan)?.wait()?;
		let second = output.as_matrix().read_f32()?;
		assert_ne!(first, second);
		for (replay, mixed) in [&first, &second].iter().enumerate() {
			let measured = measure_snr_db(mixed);
			assert!(
				(measured - 5.0).abs() < 0.25,
				"replay {replay} measured SNR {measured} dB differs from target 5 dB"
			);
		}

		// The recipe is still deterministic: recapturing the identical graph
		// reproduces the same replay-indexed sequence bit for bit.
		let (replayed_plan, replayed_output) = runtime.capture(recipe)?;
		assert_eq!(
			replayed_plan.diagnostics().graph_id(),
			plan.diagnostics().graph_id()
		);
		runtime.submit(&replayed_plan)?.wait()?;
		assert_eq!(replayed_output.as_matrix().read_f32()?, first);
		runtime.submit(&replayed_plan)?.wait()?;
		assert_eq!(replayed_output.as_matrix().read_f32()?, second);
		Ok(())
	}
);

fn scopeguard(path: std::path::PathBuf) -> impl Drop {
	struct Cleanup(std::path::PathBuf);
	impl Drop for Cleanup {
		fn drop(&mut self) {
			let _ = std::fs::remove_dir_all(&self.0);
		}
	}
	Cleanup(path)
}

fn deterministic_values(count: usize, seed: u64) -> Vec<f32> {
	let mut state = seed;
	(0..count)
		.map(|_| {
			state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
			((state >> 33) as f32 / u32::MAX as f32) * 0.2 - 0.1
		})
		.collect()
}

fn unit_values(count: usize, seed: u64) -> Vec<f32> {
	let mut state = seed;
	(0..count)
		.map(|_| {
			state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
			((state >> 33) as f32 / (u32::MAX as f32 * 0.5)) - 1.0
		})
		.collect()
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
	assert_eq!(a.len(), b.len());
	a.iter()
		.zip(b.iter())
		.map(|(&x, &y)| f64::from(x) * f64::from(y))
		.sum()
}

fn abs_dot_f64(a: &[f32], b: &[f32]) -> f64 {
	assert_eq!(a.len(), b.len());
	a.iter()
		.zip(b.iter())
		.map(|(&x, &y)| (f64::from(x) * f64::from(y)).abs())
		.sum()
}

test_vk!(stft_complex_backward_matches_finite_difference, runtime, {
	let cases: &[(usize, usize, oa::audio::StftConfig, &str)] = &[
		(
			1,
			128,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
			},
			"mono-centered-multiple",
		),
		(
			1,
			131,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
			},
			"mono-centered-non-multiple",
		),
		(
			1,
			131,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: false,
			},
			"mono-uncentered-trailing",
		),
		(
			1,
			45,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
			},
			"mono-shorter-than-fft",
		),
		(
			2,
			97,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 40,
				window: oa::audio::StftWindow::Hamming,
				center: true,
			},
			"stereo-short-win-hamming",
		),
		(
			1,
			100,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 32,
				win_size: 0,
				window: oa::audio::StftWindow::Blackman,
				center: false,
			},
			"mono-blackman-uncentered",
		),
		(
			1,
			100,
			oa::audio::StftConfig {
				fft_size: 64,
				hop_size: 32,
				win_size: 0,
				window: oa::audio::StftWindow::Rectangular,
				center: true,
			},
			"mono-rectangular-centered",
		),
		(
			1,
			1000,
			oa::audio::StftConfig {
				fft_size: 512,
				hop_size: 160,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
			},
			"mono-512-160-non-multiple",
		),
	];

	for (case_index, &(channels, samples, config, label)) in cases.iter().enumerate() {
		let layout = if channels == 1 {
			AudioChannelLayout::Mono
		} else {
			AudioChannelLayout::Stereo
		};
		let wave_values = unit_values(channels * samples, 101 + case_index as u64 * 17);
		let forward_only = |values: &[f32]| -> oa::Result<oa::Matrix> {
			let audio = Audio::new(
				oa::Matrix::new_from_f32_on(&runtime, [channels, samples], values)?,
				16_000,
				layout,
			)?;
			oa::audio::stft_complex(&audio, config)
		};
		let forward_spec = forward_only(&wave_values)?;
		let spec_count: usize = forward_spec.shape().iter().product();
		// Nonzero probe weights on all bins (including DC/Nyquist imaginary)
		// prove stft_complex_backward ignores imaginary DC/Nyquist gradients.
		let probe_values = unit_values(spec_count, 503 + case_index as u64 * 29);
		let probe =
			oa::Matrix::new_from_f32_on(&runtime, forward_spec.shape().to_vec(), &probe_values)?;

		let tape = oa::ml::GradientTape::new();
		let wave_param = oa::ml::Parameter::new(
			"wave",
			oa::Matrix::new_from_f32_on(&runtime, [channels, samples], &wave_values)?,
		)?;
		tape.watch(&wave_param)?;
		let audio = Audio::new(wave_param.data(), 16_000, layout)?;
		let spectrum = oa::audio::stft_complex(&audio, config)?;
		let loss =
			oa::matrix::sum(&oa::matrix::mul(&spectrum, &probe)?, -1)?.reshape([] as [usize; 0])?;
		tape.backward(&loss)?;
		let gradient = wave_param
			.gradient()
			.expect("stft_complex backward must reach the input waveform")
			.read_f32()?;
		assert_eq!(gradient.len(), channels * samples);

		// Exact adjoint identity: <STFT(x), v> == <x, STFT*(v)>.
		let forward_spec_values = forward_spec.read_f32()?;
		let lhs = dot_f64(&forward_spec_values, &probe_values);
		let rhs = dot_f64(&wave_values, &gradient);
		let scale = abs_dot_f64(&forward_spec_values, &probe_values).max(1.0);
		assert!(
			lhs.abs() > 0.1,
			"{label}: degenerate probe dot product {lhs}"
		);
		assert!(
			(lhs - rhs).abs() <= 1.0e-5 * scale,
			"{label}: adjoint mismatch <F(x), v>={lhs} vs <x, F*(v)>={rhs} (scale {scale})"
		);

		// Uncentered trailing samples outside the final frame must receive exact 0.
		if label == "mono-uncentered-trailing" {
			for (sample, &value) in gradient.iter().enumerate().take(samples).skip(128) {
				assert_eq!(
					value, 0.0,
					"{label}: uncovered trailing sample {sample} must have zero gradient"
				);
			}
		}

		// Central finite differences on representative indices across channels/edges.
		let mut probe_indices = vec![0_usize, 1, samples / 2, samples - 1];
		if channels > 1 {
			probe_indices.push(samples);
			probe_indices.push(samples + samples / 2);
			probe_indices.push(channels * samples - 1);
		}
		let epsilon = 0.25_f32;
		let mut nontrivial = 0_usize;
		for index in probe_indices {
			let mut plus = wave_values.clone();
			let mut minus = wave_values.clone();
			plus[index] += epsilon;
			minus[index] -= epsilon;
			let l_plus = dot_f64(&forward_only(&plus)?.read_f32()?, &probe_values);
			let l_minus = dot_f64(&forward_only(&minus)?.read_f32()?, &probe_values);
			let finite = ((l_plus - l_minus) / (2.0 * f64::from(epsilon))) as f32;
			let analytic = gradient[index];
			if finite.abs() > 0.1 {
				nontrivial += 1;
			}
			assert!(
				(finite - analytic).abs() <= 1.0e-3 * finite.abs() + 2.0e-4,
				"{label}: sample {index} finite {finite} vs analytic {analytic}"
			);
		}
		assert!(
			nontrivial >= 1,
			"{label}: expected at least one O(1) gradient sample"
		);
	}
	Ok(())
});

test_vk!(istft_backward_matches_finite_difference, runtime, {
	let cases: &[(usize, usize, oa::audio::IstftConfig, &str)] = &[
		(
			1,
			9,
			oa::audio::IstftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
				sample_rate: 16_000,
			},
			"mono-64-16-centered-hann",
		),
		(
			1,
			9,
			oa::audio::IstftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: false,
				sample_rate: 16_000,
			},
			"mono-64-16-uncentered-hann-zero-norm",
		),
		(
			2,
			7,
			oa::audio::IstftConfig {
				fft_size: 64,
				hop_size: 16,
				win_size: 40,
				window: oa::audio::StftWindow::Hamming,
				center: true,
				sample_rate: 16_000,
			},
			"stereo-64-16-short-win-hamming",
		),
		(
			1,
			5,
			oa::audio::IstftConfig {
				fft_size: 64,
				hop_size: 32,
				win_size: 0,
				window: oa::audio::StftWindow::Blackman,
				center: false,
				sample_rate: 16_000,
			},
			"mono-64-32-blackman",
		),
		(
			1,
			5,
			oa::audio::IstftConfig {
				fft_size: 64,
				hop_size: 32,
				win_size: 0,
				window: oa::audio::StftWindow::Rectangular,
				center: true,
				sample_rate: 16_000,
			},
			"mono-64-32-rectangular",
		),
		(
			1,
			9,
			oa::audio::IstftConfig {
				fft_size: 256,
				hop_size: 64,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
				sample_rate: 16_000,
			},
			"mono-256-64-centered-hann",
		),
		(
			1,
			7,
			oa::audio::IstftConfig {
				fft_size: 512,
				hop_size: 160,
				win_size: 0,
				window: oa::audio::StftWindow::Hann,
				center: true,
				sample_rate: 16_000,
			},
			"mono-512-160-centered-hann",
		),
	];

	for (case_index, &(channels, frames, config, label)) in cases.iter().enumerate() {
		let bins = (config.fft_size / 2 + 1) as usize;
		let spec_shape = [channels, frames, bins, 2];
		let spec_count = channels * frames * bins * 2;
		let spec_values = unit_values(spec_count, 307 + case_index as u64 * 23);
		let forward_only = |values: &[f32]| -> oa::Result<oa::Matrix> {
			let spec = oa::Matrix::new_from_f32_on(&runtime, spec_shape, values)?;
			Ok(oa::audio::istft(&spec, config)?.as_matrix().clone())
		};
		let forward_wave = forward_only(&spec_values)?;
		let wave_count: usize = forward_wave.shape().iter().product();
		// Scale probe by fft_size so individual bin gradients remain O(1) even at fft_size=512.
		let probe_scale = config.fft_size as f32;
		let probe_values: Vec<f32> = unit_values(wave_count, 709 + case_index as u64 * 31)
			.into_iter()
			.map(|v| v * probe_scale)
			.collect();
		let probe =
			oa::Matrix::new_from_f32_on(&runtime, forward_wave.shape().to_vec(), &probe_values)?;

		let tape = oa::ml::GradientTape::new();
		let spec_param = oa::ml::Parameter::new(
			"spec",
			oa::Matrix::new_from_f32_on(&runtime, spec_shape, &spec_values)?,
		)?;
		tape.watch(&spec_param)?;
		let audio = oa::audio::istft(&spec_param.data(), config)?;
		let loss = oa::matrix::sum(&oa::matrix::mul(audio.as_matrix(), &probe)?, -1)?
			.reshape([] as [usize; 0])?;
		tape.backward(&loss)?;
		let gradient = spec_param
			.gradient()
			.expect("istft backward must reach the input spectrum")
			.read_f32()?;
		assert_eq!(gradient.len(), spec_count);

		// Exact adjoint identity: <iSTFT(X), v> == <X, iSTFT*(v)>.
		let forward_wave_values = forward_wave.read_f32()?;
		let lhs = dot_f64(&forward_wave_values, &probe_values);
		let rhs = dot_f64(&spec_values, &gradient);
		let scale = abs_dot_f64(&forward_wave_values, &probe_values).max(1.0);
		assert!(
			lhs.abs() > 0.1,
			"{label}: degenerate probe dot product {lhs}"
		);
		assert!(
			(lhs - rhs).abs() <= 1.0e-5 * scale,
			"{label}: adjoint mismatch <F(X), v>={lhs} vs <X, F*(v)>={rhs} (scale {scale})"
		);

		// Verify DC (Re & Im==0), interior (Re & Im), and Nyquist (Re & Im==0)
		// on an interior frame, plus channel 1 when stereo.
		let idx = |ch: usize, frame: usize, bin: usize, part: usize| -> usize {
			(((ch * frames + frame) * bins + bin) * 2) + part
		};
		let mid_frame = frames / 2;
		let mid_bin = bins / 2;
		let mut probe_bins = vec![
			(0, mid_frame, 0, 0, "dc-re"),
			(0, mid_frame, 0, 1, "dc-im"),
			(0, mid_frame, 1, 0, "bin1-re"),
			(0, mid_frame, 1, 1, "bin1-im"),
			(0, mid_frame, mid_bin, 0, "mid-re"),
			(0, mid_frame, mid_bin, 1, "mid-im"),
			(0, mid_frame, bins - 1, 0, "nyq-re"),
			(0, mid_frame, bins - 1, 1, "nyq-im"),
			(0, 0, 2, 0, "edge-frame0-re"),
			(0, frames - 1, 2, 1, "edge-last-im"),
		];
		if channels > 1 {
			probe_bins.push((1, mid_frame, 0, 0, "ch1-dc-re"));
			probe_bins.push((1, mid_frame, mid_bin, 1, "ch1-mid-im"));
			probe_bins.push((1, mid_frame, bins - 1, 0, "ch1-nyq-re"));
		}

		let epsilon = 0.25_f32;
		let mut nontrivial = 0_usize;
		for (ch, frame, bin, part, bin_label) in probe_bins {
			let index = idx(ch, frame, bin, part);
			let analytic = gradient[index];
			let mut plus = spec_values.clone();
			let mut minus = spec_values.clone();
			plus[index] += epsilon;
			minus[index] -= epsilon;
			let l_plus = dot_f64(&forward_only(&plus)?.read_f32()?, &probe_values);
			let l_minus = dot_f64(&forward_only(&minus)?.read_f32()?, &probe_values);
			let finite = ((l_plus - l_minus) / (2.0 * f64::from(epsilon))) as f32;
			if (bin == 0 || bin == bins - 1) && part == 1 {
				assert_eq!(
					analytic, 0.0,
					"{label} {bin_label}: DC/Nyquist imaginary gradient must be exact 0.0"
				);
				assert!(
					finite.abs() <= 2.0e-4,
					"{label} {bin_label}: expected zero finite difference, got {finite}"
				);
				continue;
			}
			if finite.abs() > 0.1 {
				nontrivial += 1;
			}
			assert!(
				(finite - analytic).abs() <= 1.0e-3 * finite.abs() + 5.0e-4,
				"{label} {bin_label}: finite {finite} vs analytic {analytic}"
			);
		}
		assert!(
			nontrivial >= 3,
			"{label}: expected non-trivial O(1) bin gradients, got {nontrivial}"
		);
	}
	Ok(())
});

test_vk!(
	captured_stft_and_istft_backward_replay_matches_eager,
	runtime,
	{
		let stft_config = oa::audio::StftConfig {
			fft_size: 256,
			hop_size: 64,
			win_size: 0,
			window: oa::audio::StftWindow::Hann,
			center: true,
		};
		let istft_config = oa::audio::IstftConfig {
			fft_size: 256,
			hop_size: 64,
			win_size: 0,
			window: oa::audio::StftWindow::Hann,
			center: true,
			sample_rate: 16_000,
		};
		// Non-multiple sample count exercises edge framing alongside stft->mask->istft replay.
		let samples = 400_usize;
		let frames = samples / 64 + 1;
		let bins = 129_usize;
		let out_samples = (frames - 1) * 64;

		let wave_init = unit_values(samples, 911);
		let mask_init = unit_values(frames * bins * 2, 919);
		let target_a = unit_values(out_samples, 929);
		let target_b = unit_values(out_samples, 937);

		let eager_gradients = |target_values: &[f32]| -> oa::Result<(Vec<f32>, Vec<f32>)> {
			let wave_p = oa::ml::Parameter::new(
				"wave_ref",
				oa::Matrix::new_from_f32_on(&runtime, [1, samples], &wave_init)?,
			)?;
			let mask_p = oa::ml::Parameter::new(
				"mask_ref",
				oa::Matrix::new_from_f32_on(&runtime, [1, frames, bins, 2], &mask_init)?,
			)?;
			let target = oa::Matrix::new_from_f32_on(&runtime, [1, out_samples], target_values)?;
			let tape = oa::ml::GradientTape::new();
			tape.watch(&wave_p)?;
			tape.watch(&mask_p)?;
			let audio = Audio::new(wave_p.data(), 16_000, AudioChannelLayout::Mono)?;
			let spec = oa::audio::stft_complex(&audio, stft_config)?;
			let masked = oa::matrix::mul(&spec, &mask_p.data())?;
			let rebuilt = oa::audio::istft(&masked, istft_config)?;
			let loss = oa::ml::loss::mse(rebuilt.as_matrix(), &target)?;
			tape.backward(&loss)?;
			Ok((
				wave_p.gradient().unwrap().read_f32()?,
				mask_p.gradient().unwrap().read_f32()?,
			))
		};

		let (expected_wave_a, expected_mask_a) = eager_gradients(&target_a)?;
		let (expected_wave_b, expected_mask_b) = eager_gradients(&target_b)?;
		assert_ne!(expected_wave_a, expected_wave_b);

		let wave_param = oa::ml::Parameter::new(
			"wave_cap",
			oa::Matrix::new_from_f32_on(&runtime, [1, samples], &wave_init)?,
		)?;
		let mask_param = oa::ml::Parameter::new(
			"mask_cap",
			oa::Matrix::new_from_f32_on(&runtime, [1, frames, bins, 2], &mask_init)?,
		)?;
		let target_buf = oa::Matrix::new_from_f32_on(&runtime, [1, out_samples], &target_a)?;

		let (mut plan, _) = runtime.capture(|| {
			let tape = oa::ml::GradientTape::new();
			tape.watch(&wave_param)?;
			tape.watch(&mask_param)?;
			let audio = Audio::new(wave_param.data(), 16_000, AudioChannelLayout::Mono)?;
			let spec = oa::audio::stft_complex(&audio, stft_config)?;
			let masked = oa::matrix::mul(&spec, &mask_param.data())?;
			let rebuilt = oa::audio::istft(&masked, istft_config)?;
			let loss = oa::ml::loss::mse(rebuilt.as_matrix(), &target_buf)?;
			tape.backward(&loss)?;
			Ok(())
		})?;
		assert_eq!(
			plan.diagnostics().fallback_count(),
			0,
			"stft_complex + istft backward must capture with zero fallbacks"
		);

		// Three consecutive replays verify atomic accumulators re-zero inside the graph.
		for replay in 0..3 {
			runtime.submit(&plan)?.wait()?;
			let got_wave = wave_param.gradient().unwrap().read_f32()?;
			let got_mask = mask_param.gradient().unwrap().read_f32()?;
			for (i, (&actual, &expected)) in got_wave.iter().zip(&expected_wave_a).enumerate() {
				assert!(
					(actual - expected).abs() <= 1.0e-4,
					"replay {replay} wave grad[{i}]: {actual} != {expected}"
				);
			}
			for (i, (&actual, &expected)) in got_mask.iter().zip(&expected_mask_a).enumerate() {
				assert!(
					(actual - expected).abs() <= 1.0e-4,
					"replay {replay} mask grad[{i}]: {actual} != {expected}"
				);
			}
		}

		// Updating the input target buffer must refresh both captured gradients on replay.
		plan.upload_matrix_input(&target_buf, &target_b)?;
		runtime.submit(&plan)?.wait()?;
		let got_wave_b = wave_param.gradient().unwrap().read_f32()?;
		let got_mask_b = mask_param.gradient().unwrap().read_f32()?;
		for (i, (&actual, &expected)) in got_wave_b.iter().zip(&expected_wave_b).enumerate() {
			assert!(
				(actual - expected).abs() <= 1.0e-4,
				"rebound wave grad[{i}]: {actual} != {expected}"
			);
		}
		for (i, (&actual, &expected)) in got_mask_b.iter().zip(&expected_mask_b).enumerate() {
			assert!(
				(actual - expected).abs() <= 1.0e-4,
				"rebound mask grad[{i}]: {actual} != {expected}"
			);
		}
		Ok(())
	}
);

test_vk!(batch_pad_crop_stack_and_mask, runtime, {
	let clip_a = Audio::new(
		oa::Matrix::new_from_f32_on(&runtime, [1, 3], &[1.0, 2.0, 3.0])?,
		48_000,
		AudioChannelLayout::Mono,
	)?;
	let clip_b = Audio::new(
		oa::Matrix::new_from_f32_on(
			&runtime,
			[1, 16],
			&[
				4.0, 5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0,
			],
		)?,
		48_000,
		AudioChannelLayout::Mono,
	)?;

	let padded = oa::audio::pad_to(&clip_a, clip_b.samples())?;
	assert_eq!(padded.samples(), 16);
	assert_eq!(padded.sample_rate(), 48_000);
	let tail = &padded.as_matrix().read_f32()?[3..];
	assert!(tail.iter().all(|value| *value == 0.0));

	let cropped = oa::audio::crop_to(&clip_b, 4)?;
	assert_eq!(cropped.as_matrix().read_f32()?, [4.0, 5.0, 6.0, 7.0]);

	let batch = oa::audio::stack(&[padded, clip_b])?;
	assert_eq!(batch.channels(), 2);
	assert_eq!(batch.samples(), 16);
	assert_eq!(batch.as_matrix().read_f32()?[..3], [1.0, 2.0, 3.0]);

	let mask = oa::audio::length_mask(&batch, &[3, 16])?;
	assert_eq!(mask.shape(), [2, 16]);
	let values = mask.read_f32()?;
	assert_eq!(values[..3], [1.0, 1.0, 1.0]);
	assert!(values[3..16].iter().all(|value| *value == 0.0));
	assert!(values[16..].iter().all(|value| *value == 1.0));

	// A stacked mono batch feeds per-row ops without special batching code.
	let spectrum = oa::audio::stft_complex(
		&batch,
		oa::audio::StftConfig {
			fft_size: 16,
			hop_size: 4,
			win_size: 16,
			window: oa::audio::StftWindow::Rectangular,
			center: false,
		},
	)?;
	assert_eq!(spectrum.shape(), [2, 1, 9, 2]);
	Ok(())
});

test_vk!(batch_ops_reject_mismatched_inputs, runtime, {
	let clip = Audio::new(
		oa::Matrix::new_from_f32_on(&runtime, [1, 4], &[1.0; 4])?,
		48_000,
		AudioChannelLayout::Mono,
	)?;
	let other_rate = Audio::new(
		oa::Matrix::new_from_f32_on(&runtime, [1, 4], &[2.0; 4])?,
		44_100,
		AudioChannelLayout::Mono,
	)?;
	let other_length = Audio::new(
		oa::Matrix::new_from_f32_on(&runtime, [1, 6], &[3.0; 6])?,
		48_000,
		AudioChannelLayout::Mono,
	)?;
	let stereo = Audio::new(
		oa::Matrix::new_from_f32_on(&runtime, [2, 4], &[0.5; 8])?,
		48_000,
		AudioChannelLayout::Stereo,
	)?;

	assert!(oa::audio::pad_to(&clip, 2).is_err());
	assert!(oa::audio::crop_to(&clip, 0).is_err());
	assert!(oa::audio::crop_to(&clip, 5).is_err());
	assert!(oa::audio::stack(&[]).is_err());
	assert!(oa::audio::stack(&[clip.clone(), other_rate]).is_err());
	assert!(oa::audio::stack(&[clip.clone(), other_length]).is_err());
	assert!(oa::audio::stack(&[clip.clone(), stereo]).is_err());
	assert!(oa::audio::length_mask(&clip, &[4, 4]).is_err());
	assert!(oa::audio::length_mask(&clip, &[5]).is_err());
	Ok(())
});

test_vk!(
	ordered_audio_augmentation_preserves_layout_and_keys,
	runtime,
	{
		use oa::audio::{AudioChannelLayout, NoiseDistribution};
		use oa::audio::{AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform};

		let input = oa::Audio::new_from_planar_f32(
			&runtime,
			&[0.2; 384],
			3,
			16_000,
			AudioChannelLayout::Stereo21,
		)?;
		let recipe = AugmentationPipeline::new([
			Transform::Gain { db: -6. },
			Transform::RandomNoise {
				distribution: NoiseDistribution::Gaussian,
				min_snr_db: 12.,
				max_snr_db: 12.,
			},
		])?;
		let key = AugmentationSample {
			seed: 42,
			epoch: 0,
			id: 8,
		};
		let clean = recipe.prepare(&input, None)?.as_matrix().read_f32()?;
		let augmented = recipe.prepare(&input, Some(key))?;
		assert_eq!(augmented.layout(), AudioChannelLayout::Stereo21);
		assert_eq!(augmented.sample_rate(), 16_000);
		assert_eq!(augmented.samples(), 128);
		let values = augmented.as_matrix().read_f32()?;
		assert_eq!(
			values,
			recipe.prepare(&input, Some(key))?.as_matrix().read_f32()?
		);
		assert_ne!(
			values,
			recipe
				.prepare(&input, Some(AugmentationSample { epoch: 1, ..key }))?
				.as_matrix()
				.read_f32()?
		);
		let signal_power: f64 = clean.iter().map(|&x| f64::from(x).powi(2)).sum();
		let noise_power: f64 = clean
			.iter()
			.zip(values)
			.map(|(&a, b)| f64::from(a - b).powi(2))
			.sum();
		assert!((10. * (signal_power / noise_power).log10() - 12.).abs() < 0.02);
		Ok(())
	}
);

test_vk!(
	augmentation_sample_keys_are_iteration_order_independent,
	runtime,
	{
		use oa::audio::{AudioChannelLayout, NoiseDistribution};
		use oa::audio::{AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform};

		let input = oa::Audio::new_from_planar_f32(
			&runtime,
			&deterministic_values(384, 17),
			1,
			16_000,
			AudioChannelLayout::Mono,
		)?;
		let recipe = AugmentationPipeline::new([
			Transform::RandomGain {
				min_db: -9.,
				max_db: 3.,
			},
			Transform::RandomNoise {
				distribution: NoiseDistribution::Gaussian,
				min_snr_db: -5.,
				max_snr_db: 25.,
			},
		])?;
		let key = |seed: u64, epoch: u64, id: u64| AugmentationSample { seed, epoch, id };
		let prepare = |sample: AugmentationSample| -> oa::Result<Vec<f32>> {
			recipe.prepare(&input, Some(sample))?.as_matrix().read_f32()
		};
		let a = key(7, 0, 1);
		let b = key(7, 0, 2);
		let c = key(7, 1, 1);
		let first_a = prepare(a)?;
		// Interleaved keys must not perturb a's random stream.
		assert_ne!(first_a, prepare(b)?);
		assert_ne!(first_a, prepare(c)?);
		assert_eq!(first_a, prepare(a)?);
		// `id` alone distinguishes samples sharing seed and epoch.
		assert_ne!(prepare(b)?, prepare(AugmentationSample { id: 3, ..b })?);
		Ok(())
	}
);

test_vk!(
	augmentation_portfolio_stages_are_deterministic_and_matched,
	runtime,
	{
		use oa::audio::{AudioChannelLayout, NoiseDistribution};
		use oa::audio::{AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform};

		let input = oa::Audio::new_from_planar_f32(
			&runtime,
			&deterministic_values(2_048, 29),
			1,
			16_000,
			AudioChannelLayout::Mono,
		)?;
		let key = AugmentationSample {
			seed: 9,
			epoch: 2,
			id: 5,
		};
		let source = input.as_matrix().read_f32()?;
		let read = |pipeline: &AugmentationPipeline, sample: Option<AugmentationSample>| {
			pipeline.prepare(&input, sample)?.as_matrix().read_f32()
		};

		// RandomCrop emits the same contiguous window for a repeated key, and
		// skips entirely in eval mode.
		let crop = AugmentationPipeline::new([Transform::RandomCrop { samples: 1_024 }])?;
		let cropped = read(&crop, Some(key))?;
		assert_eq!(cropped, read(&crop, Some(key))?);
		assert_eq!(cropped.len(), 1_024);
		let crop_offset = source
			.windows(16)
			.position(|window| window == &cropped[..16])
			.expect("cropped output must be a contiguous source window");
		assert_eq!(cropped, source[crop_offset..crop_offset + 1_024]);
		assert_eq!(read(&crop, None)?, source);

		// RandomShift emits a length-preserving cyclic rotation.
		let shift = AugmentationPipeline::new([Transform::RandomShift { max_samples: 512 }])?;
		let shifted = read(&shift, Some(key))?;
		assert_eq!(shifted, read(&shift, Some(key))?);
		assert_eq!(shifted.len(), source.len());
		let boundary = source
			.windows(16)
			.position(|window| window == &shifted[..16])
			.expect("shifted output must be a cyclic rotation");
		let rotated: Vec<f32> = source[boundary..]
			.iter()
			.chain(source[..boundary].iter())
			.copied()
			.collect();
		assert_eq!(shifted, rotated);
		assert_eq!(read(&shift, None)?, source);

		// RandomReverb preserves the clip length and is keyed-deterministic.
		let verb = AugmentationPipeline::new([Transform::RandomReverb {
			min_decay_seconds: 0.2,
			max_decay_seconds: 0.8,
			min_wet: 0.2,
			max_wet: 0.6,
		}])?;
		let wet = read(&verb, Some(key))?;
		assert_eq!(wet.len(), source.len());
		assert_eq!(wet, read(&verb, Some(key))?);
		assert_ne!(wet, source);
		assert_eq!(read(&verb, None)?, source);

		// RandomLowpass suppresses high-frequency content of broadband noise.
		let noise = oa::audio::noise_like(&input, NoiseDistribution::Gaussian, 0.5, 77)?;
		let noise_values = noise.as_matrix().read_f32()?;
		let lowpass = AugmentationPipeline::new([Transform::RandomLowpass {
			min_hz: 300.,
			max_hz: 300.,
		}])?;
		let filtered = lowpass.prepare(&noise, Some(key))?.as_matrix().read_f32()?;
		assert_eq!(filtered.len(), noise_values.len());
		assert_eq!(
			filtered,
			lowpass.prepare(&noise, Some(key))?.as_matrix().read_f32()?
		);
		let derivative_energy = |values: &[f32]| {
			values
				.windows(2)
				.map(|pair| f64::from(pair[1] - pair[0]).powi(2))
				.sum::<f64>()
		};
		assert!(derivative_energy(&filtered) < derivative_energy(&noise_values) * 0.2);

		// RandomColoredNoise adds spectrally shaped noise at a keyed SNR.
		let colored = AugmentationPipeline::new([Transform::RandomColoredNoise {
			distribution: NoiseDistribution::Gaussian,
			min_snr_db: 10.,
			max_snr_db: 10.,
			min_hz: 200.,
			max_hz: 1_000.,
		}])?;
		let colored_out = read(&colored, Some(key))?;
		assert_eq!(colored_out.len(), source.len());
		assert_eq!(colored_out, read(&colored, Some(key))?);
		assert_ne!(colored_out, source);
		assert_eq!(read(&colored, None)?, source);

		// Invalid stage parameters are rejected at pipeline construction.
		assert!(AugmentationPipeline::new([Transform::RandomCrop { samples: 0 }]).is_err());
		assert!(
			AugmentationPipeline::new([Transform::Reverb {
				decay_seconds: 0.05,
				wet: 0.5,
			}])
			.is_err()
		);
		assert!(
			AugmentationPipeline::new([Transform::RandomLowpass {
				min_hz: 0.,
				max_hz: 1_000.,
			}])
			.is_err()
		);
		Ok(())
	}
);

test_vk!(
	denoise_pack_manifest_verifies_digests_and_splits_enumerate_clips,
	runtime,
	{
		use oa::audio::{
			AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform,
			DenoiseClipKind, NoiseDistribution,
		};

		let root = std::env::temp_dir().join(format!("oa-denoise-pack-{}", std::process::id()));
		let _cleanup = scopeguard(root.clone());
		let fs_err = |op: &'static str| move |source: std::io::Error| oa::Error::io(op, source);
		let wav = |seed: u64| {
			oa::Audio::new_from_planar_f32(
				&runtime,
				&deterministic_values(1_024, seed),
				1,
				16_000,
				AudioChannelLayout::Mono,
			)
		};
		for rel in ["clean/voicebank", "noise/demand", "splits"] {
			std::fs::create_dir_all(root.join(rel)).map_err(fs_err("pack dir create"))?;
		}
		let entries = [
			("clean/voicebank/p288_001.wav", wav(41)?),
			("clean/voicebank/p288_002.wav", wav(42)?),
			("noise/demand/DWASHING_1.wav", wav(43)?),
		];
		let mut manifest_entries = String::new();
		for (i, (rel, audio)) in entries.iter().enumerate() {
			oa::audio::save_wav_f32(root.join(rel), audio)?;
			let bytes = std::fs::read(root.join(rel)).map_err(fs_err("pack file read"))?;
			manifest_entries.push_str(&format!(
				"{}{{\"path\": {rel:?}, \"bytes\": {}, \"algorithm\": \"shake256\", \"digest\": {:?}}}",
				if i == 0 { "" } else { "," },
				bytes.len(),
				oa::crypto::hash(&bytes).to_hex(),
			));
		}
		std::fs::write(
			root.join("manifest.json"),
			format!("{{\"version\": \"denoise-v1\", \"files\": [{manifest_entries}]}}"),
		)
		.map_err(fs_err("pack file write"))?;
		std::fs::write(
			root.join("splits/train.json"),
			r#"{"split": "train", "clips": [
				{"id": 11, "kind": "clean", "speaker": "p288", "path": "clean/voicebank/p288_001.wav"},
				{"id": 12, "kind": "clean", "speaker": "p288", "path": "clean/voicebank/p288_002.wav"},
				{"id": 13, "kind": "noise", "environment": "DWASHING", "path": "noise/demand/DWASHING_1.wav"}
			]}"#,
		)
		.map_err(fs_err("pack file write"))?;
		std::fs::write(
			root.join("splits/heldout-noise.json"),
			r#"{"split": "heldout-noise", "clips": [
				{"id": 21, "kind": "noise", "environment": "SQUARE", "path": "noise/demand/SQUARE_1.wav"}
			]}"#,
		)
		.map_err(fs_err("pack file write"))?;

		let manifest = oa::audio::load_pack_manifest(&root)?;
		assert_eq!(manifest.version, "denoise-v1");
		assert_eq!(manifest.files.len(), 3);
		oa::audio::verify_pack(&root, &manifest)?;

		let train = oa::audio::load_split(&root, "train")?;
		assert_eq!(train.clips.len(), 3);
		assert_eq!(train.clips[0].kind, DenoiseClipKind::Clean);
		assert_eq!(train.clips[0].speaker.as_deref(), Some("p288"));
		assert_eq!(train.clips[2].environment.as_deref(), Some("DWASHING"));
		let heldout = oa::audio::load_split(&root, "heldout-noise")?;
		assert_eq!(heldout.clips[0].kind, DenoiseClipKind::Noise);

		// Clip ids drive keyed augmentation deterministically.
		let recipe = AugmentationPipeline::new([Transform::RandomNoise {
			distribution: NoiseDistribution::Gaussian,
			min_snr_db: 10.,
			max_snr_db: 10.,
		}])?;
		let clip = oa::audio::decode_file(root.join(&train.clips[0].path))?;
		let key = AugmentationSample {
			seed: 5,
			epoch: 0,
			id: train.clips[0].id,
		};
		assert_eq!(
			recipe.prepare(&clip, Some(key))?.as_matrix().read_f32()?,
			recipe.prepare(&clip, Some(key))?.as_matrix().read_f32()?
		);

		// A digest-mismatched file rejects the pack; so does a declared-name
		// mismatch between file and requested split.
		std::fs::write(root.join("clean/voicebank/p288_002.wav"), b"corrupt")
			.map_err(fs_err("pack file write"))?;
		assert!(oa::audio::verify_pack(&root, &manifest).is_err());
		assert!(oa::audio::load_split(&root, "dev").is_err());
		Ok(())
	}
);

#[test]
fn staged_denoise_v1_pack_loads_manifest_and_splits() {
	// Host-side smoke test over a real staged pack: `tool/denoise_stage.py`
	// produces `$OA_DATA_DIR/denoise/v1` from extracted oads trees. Skipped
	// when no pack is staged; `verify_pack` rehashes every staged file and is
	// the staging step's job, so this test spot-checks byte counts instead.
	let Ok(root) = oa::audio::pack_root() else {
		return;
	};
	if !root.join("manifest.json").exists() {
		return;
	}
	let manifest = oa::audio::load_pack_manifest(&root).expect("manifest parses");
	assert_eq!(manifest.version, "denoise-v1");
	let manifest_paths: std::collections::HashSet<&str> = manifest
		.files
		.iter()
		.map(|entry| entry.path.as_str())
		.collect();
	for entry in manifest.files.iter().step_by(997) {
		let meta =
			std::fs::metadata(root.join(&entry.path)).unwrap_or_else(|_| panic!("{} exists", entry.path));
		assert_eq!(meta.len(), entry.bytes, "{} byte count", entry.path);
	}
	let mut total = 0usize;
	for name in ["train", "dev", "test", "heldout-noise"] {
		let split = oa::audio::load_split(&root, name).unwrap_or_else(|_| panic!("{name}.json parses"));
		assert!(!split.clips.is_empty(), "{name} enumerates clips");
		assert_eq!(split.name, name);
		let mut ids = std::collections::HashSet::new();
		for clip in &split.clips {
			assert!(manifest_paths.contains(clip.path.as_str()));
			assert!(ids.insert(clip.id), "{name} clip ids are unique");
		}
		total += split.clips.len();
	}
	assert_eq!(total, manifest.files.len());
}

test_vk!(
	captured_augment_feature_chain_is_device_resident_and_reuses_buffers,
	runtime,
	{
		use oa::audio::{AugmentationPipeline, AugmentationTransform as Transform, MelConfig};

		let samples_a = deterministic_values(4_096, 53);
		let samples_b = deterministic_values(4_096, 71);
		let input_a =
			Audio::new_from_planar_f32(&runtime, &samples_a, 1, 16_000, AudioChannelLayout::Mono)?;
		let input_b =
			Audio::new_from_planar_f32(&runtime, &samples_b, 1, 16_000, AudioChannelLayout::Mono)?;
		let recipe = AugmentationPipeline::new([
			Transform::Gain { db: -3. },
			Transform::Clip {
				minimum: -0.9,
				maximum: 0.9,
			},
		])?;
		let mel = MelConfig {
			fft_size: 256,
			hop_size: 64,
			num_mels: 16,
			f_min: 0.0,
			f_max: 8_000.0,
			log_scale: true,
			normalize: false,
		};
		let chain = |a: &Audio, b: &Audio| -> oa::Result<oa::Matrix> {
			let mel_a = oa::audio::mel_spectrogram(
				&recipe.prepare(&oa::audio::pre_emphasis(a, 0.97)?, None)?,
				mel,
			)?;
			let mel_b = oa::audio::mel_spectrogram(
				&recipe.prepare(&oa::audio::pre_emphasis(b, 0.97)?, None)?,
				mel,
			)?;
			oa::matrix::add(&mel_a, &mel_b)
		};
		// The eager oracle flushes pending work so capture starts clean.
		let expected = chain(&input_a, &input_b)?.read_f32()?;
		let (mut plan, output) = runtime.capture(|| chain(&input_a, &input_b))?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output.read_f32()?.iter().zip(&expected).enumerate() {
			assert!(
				(actual - expected).abs() <= 1e-4,
				"feature {index}: plan {actual} != eager {expected}"
			);
		}

		// Optional timing/soak benchmark over the same captured plan; each
		// observed replay re-proves parity with the eager oracle.
		crate::bench_media::record(
			&runtime,
			&plan,
			serde_json::json!({
				"kind": "audio_feature_chain",
				"branches": 2,
				"samples_per_channel": input_a.samples(),
				"sample_rate": input_a.sample_rate(),
				"fft_size": mel.fft_size,
				"hop_size": mel.hop_size,
				"num_mels": mel.num_mels,
			}),
			|event| {
				event.wait()?;
				for (index, (actual, expected)) in output.read_f32()?.iter().zip(&expected).enumerate() {
					assert!(
						(actual - expected).abs() <= 1e-4,
						"bench feature {index}: replay {actual} != eager {expected}"
					);
				}
				Ok(())
			},
		)?;

		// Device residency: one submission turns two clips into fused features
		// with no intermediate readback. Branch A's STFT transient dies before
		// branch B's is born, so the memory planner aliases them into one arena.
		let diagnostics = plan.diagnostics();
		assert!(diagnostics.alias_candidate_count() >= 2);
		assert!(diagnostics.planned_alias_group_count() >= 1);
		assert!(diagnostics.materialized_alias_savings() > 0);
		assert_eq!(diagnostics.fallback_count(), 0);

		// End-to-end input reuse: restage a new clip through the upload ring and
		// replay the same plan (fused elementwise operands cannot rebind under
		// the core profile, so the slot is rewritten in place instead).
		let stream_c = deterministic_values(4_096, 97);
		let input_c =
			Audio::new_from_planar_f32(&runtime, &stream_c, 1, 16_000, AudioChannelLayout::Mono)?;
		let expected_c = chain(&input_c, &input_b)?.read_f32()?;
		plan.upload_matrix_input(input_a.as_matrix(), &stream_c)?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output.read_f32()?.iter().zip(&expected_c).enumerate() {
			assert!(
				(actual - expected).abs() <= 1e-4,
				"feature {index}: rebound plan {actual} != eager {expected}"
			);
		}
		Ok(())
	}
);

#[test]
#[ignore = "requires a hardware Vulkan 1.3 compute device and OA_DATA_DIR/audio/oaNarration assets"]
fn reference_audio_assets_match_pinned_baselines() {
	let manifest: serde_json::Value = serde_json::from_str(include_str!(
		"../../../fixtures/audio/reference/manifest.json"
	))
	.unwrap();
	let audio_root =
		std::path::PathBuf::from(std::env::var_os("OA_DATA_DIR").expect("OA_DATA_DIR is required"))
			.join("audio");
	for (name, baseline) in manifest["baselines"].as_object().unwrap() {
		let audio = oa::audio::decode_file(audio_root.join(name))
			.unwrap_or_else(|error| panic!("{name}: {error}"));
		let samples = audio.as_matrix().read_f32().unwrap();
		assert_eq!(
			audio.sample_rate(),
			baseline["sample_rate"].as_u64().unwrap() as u32,
			"{name}"
		);
		assert_eq!(
			audio.channels(),
			baseline["channels"].as_u64().unwrap() as usize,
			"{name}"
		);
		assert_eq!(
			samples.len(),
			baseline["samples"].as_u64().unwrap() as usize,
			"{name}"
		);
		let mut sum_sq = 0.0f64;
		let mut sum_abs = 0.0f64;
		let mut peak = 0.0f32;
		for &sample in &samples {
			sum_sq += f64::from(sample) * f64::from(sample);
			sum_abs += f64::from(sample.abs());
			peak = peak.max(sample.abs());
		}
		let n = samples.len() as f64;
		for (actual, field) in [
			((sum_sq / n).sqrt(), "rms"),
			(f64::from(peak), "peak"),
			(sum_abs / n, "mean_abs"),
		] {
			let expected = baseline[field].as_f64().unwrap();
			assert!(
				(actual - expected).abs() <= 1e-6,
				"{name} {field}: {actual} != pinned {expected}"
			);
		}
	}
}

test_vk!(
	reference_speech_stft_istft_roundtrip_holds_baseline_snr,
	runtime,
	"requires a hardware Vulkan compute device and OA_DATA_DIR/audio/oaNarration.wav",
	{
		let audio_root =
			std::path::PathBuf::from(std::env::var_os("OA_DATA_DIR").expect("OA_DATA_DIR is required"))
				.join("audio");
		let clip = oa::audio::decode_file_on(&runtime, audio_root.join("oaNarration.wav"))?;
		let stft_config = oa::audio::StftConfig {
			fft_size: 512,
			hop_size: 128,
			win_size: 512,
			center: false,
			..Default::default()
		};
		let spectrum = oa::audio::stft_complex(&clip, stft_config)?;
		let rebuilt = oa::audio::istft(
			&spectrum,
			oa::audio::IstftConfig {
				fft_size: 512,
				hop_size: 128,
				win_size: 512,
				center: false,
				sample_rate: clip.sample_rate(),
				..Default::default()
			},
		)?;
		let clean = clip.as_matrix().read_f32()?;
		let rebuilt = rebuilt.as_matrix().read_f32()?;
		let mut signal = 0.0f64;
		let mut residual = 0.0f64;
		for (&a, &b) in clean.iter().zip(rebuilt.iter()) {
			signal += f64::from(a) * f64::from(a);
			residual += f64::from(b - a) * f64::from(b - a);
		}
		let snr_db = 10.0 * (signal / residual).log10();
		// Pinned in test/fixtures/audio/reference/manifest.json at 108.41 dB on
		// Intel Iris Xe; keep the bound loose enough for other devices.
		assert!(
			snr_db >= 80.0,
			"stft->istft reconstruction SNR {snr_db} dB fell below the 80 dB baseline floor"
		);
		Ok(())
	}
);

test_vk!(
	convolve_matches_host_reference_and_validates_contracts,
	runtime,
	{
		let cases: &[(usize, usize, usize, usize, &str)] = &[
			(1, 17, 1, 5, "short-odd"),
			(1, 1_037, 1, 613, "multi-tile-mono"),
			(2, 521, 1, 307, "stereo-broadcast-mono-ir"),
			(2, 300, 2, 260, "stereo-per-channel-ir"),
		];
		for &(channels, in_samples, ir_channels, ir_samples, label) in cases {
			let x_host = deterministic_values(channels * in_samples, 0xC011_0001 + in_samples as u64);
			let h_host = deterministic_values(ir_channels * ir_samples, 0xC011_0002 + ir_samples as u64);
			let layout = if channels == 1 {
				oa::audio::AudioChannelLayout::Mono
			} else {
				oa::audio::AudioChannelLayout::Stereo
			};
			let ir_layout = if ir_channels == 1 {
				oa::audio::AudioChannelLayout::Mono
			} else {
				oa::audio::AudioChannelLayout::Stereo
			};
			let x = oa::Audio::new(
				oa::Matrix::new_from_slice_on(&runtime, vec![channels, in_samples], &x_host)?,
				16_000,
				layout,
			)?;
			let h = oa::Audio::new(
				oa::Matrix::new_from_slice_on(&runtime, vec![ir_channels, ir_samples], &h_host)?,
				16_000,
				ir_layout,
			)?;
			let y = oa::audio::convolve(&x, &h)?;
			let out_samples = in_samples + ir_samples - 1;
			assert_eq!(y.channels(), channels, "{label} channels");
			assert_eq!(y.samples(), out_samples, "{label} samples");
			assert_eq!(y.sample_rate(), 16_000, "{label} rate");
			assert_eq!(y.layout(), layout, "{label} layout");
			let got = y.as_matrix().read_f32()?;
			let mut max_err = 0.0_f64;
			for c in 0..channels {
				let hc = if ir_channels == 1 { 0 } else { c };
				for n in 0..out_samples {
					let k_start = n.saturating_sub(in_samples - 1);
					let k_end = n.min(ir_samples - 1);
					let mut acc = 0.0_f64;
					for k in k_start..=k_end {
						acc +=
							f64::from(x_host[c * in_samples + (n - k)]) * f64::from(h_host[hc * ir_samples + k]);
					}
					let err = (f64::from(got[c * out_samples + n]) - acc).abs();
					max_err = max_err.max(err);
				}
			}
			assert!(
				max_err < 1e-4,
				"{label} max convolution error {max_err:.3e} exceeded 1e-4"
			);
		}

		// Realistic RIR workload check (2.55 s speech x 0.5 s RIR): spot-check exactness.
		let in_n = 40_800usize;
		let ir_n = 8_000usize;
		let x_long = deterministic_values(in_n, 0x51A1);
		let h_long = deterministic_values(ir_n, 0x51A2);
		let x = oa::Audio::new(
			oa::Matrix::new_from_slice_on(&runtime, vec![1, in_n], &x_long)?,
			16_000,
			oa::audio::AudioChannelLayout::Mono,
		)?;
		let h = oa::Audio::new(
			oa::Matrix::new_from_slice_on(&runtime, vec![1, ir_n], &h_long)?,
			16_000,
			oa::audio::AudioChannelLayout::Mono,
		)?;
		let y = oa::audio::convolve(&x, &h)?;
		let got = y.as_matrix().read_f32()?;
		assert_eq!(got.len(), in_n + ir_n - 1);
		for &probe in &[0usize, 17, 255, 256, 7_999, 8_000, 20_400, 40_799, 48_798] {
			let k_start = probe.saturating_sub(in_n - 1);
			let k_end = probe.min(ir_n - 1);
			let mut acc = 0.0_f64;
			for k in k_start..=k_end {
				acc += f64::from(x_long[probe - k]) * f64::from(h_long[k]);
			}
			let err = (f64::from(got[probe]) - acc).abs();
			assert!(err < 1e-3, "long RIR probe {probe} error {err:.3e}");
		}

		// Contract rejections: rate mismatch and channel mismatch.
		let wrong_rate = oa::Audio::new(
			oa::Matrix::new_from_slice_on(&runtime, vec![1, 8], &[1.0; 8])?,
			48_000,
			oa::audio::AudioChannelLayout::Mono,
		)?;
		assert!(oa::audio::convolve(&x, &wrong_rate).is_err());
		let stereo_ir = oa::Audio::new(
			oa::Matrix::new_from_slice_on(&runtime, vec![2, 8], &[1.0; 16])?,
			16_000,
			oa::audio::AudioChannelLayout::Stereo,
		)?;
		assert!(oa::audio::convolve(&x, &stereo_ir).is_err());
		Ok(())
	}
);
