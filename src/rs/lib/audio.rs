//! Semantic planar FP32 audio, stateless DSP, codecs, and device sessions.
//!
//! Numerical algorithms and PCM/WAV encoding are OA ports. Private host
//! adapters decode audio, and CPAL owns device I/O.

#[allow(clippy::module_inception)]
mod audio;
mod augmentation;
pub(crate) mod autograd;
mod batch;
#[cfg(feature = "audio-io")]
mod capture;
mod codec;
mod dataset;
mod decoder;
mod demux;
#[cfg(feature = "audio-io")]
mod device;
mod encoder;
#[path = "audio/audio.gen.rs"]
mod methods;
#[cfg(feature = "audio-io")]
mod player;
#[path = "audio/signal.gen.rs"]
mod signal;
#[path = "audio/transform.gen.rs"]
mod transform;

pub(crate) use audio::validate_sample_buffer;
pub use audio::{Audio, AudioChannelLayout};
pub use augmentation::{
	AugmentationPipeline, AugmentationSample, AugmentationTransform, NoiseDistribution, mix_snr,
	noise_like,
};
pub use batch::{crop_to, length_mask, pad_to, stack};
#[cfg(feature = "audio-io")]
pub use capture::{AudioCapture, AudioCaptureChunk};
pub use codec::wav::{encode_interleaved_wav_f32, encode_wav_f32, save_wav_f32};
#[cfg(feature = "crypto")]
pub use dataset::verify_pack;
pub use dataset::{
	DenoiseClip, DenoiseClipKind, DenoisePackEntry, DenoisePackManifest, DenoiseSplit,
	PACK_DIGEST_ALGORITHM, load_pack_manifest, load_split, pack_root,
};
pub use decoder::{decode_file, decode_file_on, decode_memory, decode_memory_on};
pub use encoder::{AudioCodec, AudioEncodeProfile, AudioEncoder, EncodedAudioPacket};
#[cfg(feature = "audio-io")]
pub use player::AudioPlayer;
pub use signal::{
	BiquadCoefficients, NormalizeAudioConfig, NormalizeAudioMode, ResampleConfig, amplitude_to_db,
	biquad, clip, convolve, fade, gain, mix, normalize, pre_emphasis, resample, reverb, saturate,
	sos_filter, to_mono, waveform_envelope,
};
pub use transform::{
	IstftConfig, MelConfig, MfccConfig, StftConfig, StftWindow, istft, mel_spectrogram, mfcc, stft,
	stft_complex,
};
pub use types::{AudioCaptureConfig, AudioPlayerConfig};

#[cfg(feature = "audio-io")]
#[path = "audio/parity.gen.rs"]
mod parity;
#[path = "audio/type.gen.rs"]
mod types;
