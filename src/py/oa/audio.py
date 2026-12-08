"""Audio values, codecs, DSP, feature extraction, capture, player, and encoder."""

from ._gen.audio import *
from ._gen.audio import __all__ as _GEN_ALL
from ._native import (
	Audio,
	AudioAugmentationPipeline as AugmentationPipeline,
	AudioAugmentationTransform as AugmentationTransform,
	AudioCapture,
	AudioCaptureChunk,
	AudioCaptureConfig,
	AudioEncodeProfile,
	AudioEncoder,
	AudioPlayer,
	AudioPlayerConfig,
	EncodedAudioPacket,
	audio_decode_file as decode_file,
	audio_decode_memory as decode_memory,
	audio_encode_interleaved_wav_f32 as encode_interleaved_wav_f32,
	audio_crop_to as crop_to,
	audio_length_mask as length_mask,
	audio_mix_snr as mix_snr,
	audio_noise_like as noise_like,
	audio_pad_to as pad_to,
	audio_stack as stack,
	audio_encode_wav_f32 as encode_wav_f32,
	audio_player_from_audio as player_from_audio,
	audio_save_wav_f32 as save_wav_f32,
)

Sequential = AugmentationPipeline
Gain = AugmentationTransform.gain
Normalize = AugmentationTransform.normalize
Clip = AugmentationTransform.clip
Shift = AugmentationTransform.shift
Crop = AugmentationTransform.crop
Reverb = AugmentationTransform.reverb
Lowpass = AugmentationTransform.lowpass
RandomGain = AugmentationTransform.random_gain
RandomNoise = AugmentationTransform.random_noise
RandomShift = AugmentationTransform.random_shift
RandomCrop = AugmentationTransform.random_crop
RandomReverb = AugmentationTransform.random_reverb
RandomLowpass = AugmentationTransform.random_lowpass
RandomColoredNoise = AugmentationTransform.random_colored_noise

__all__ = _GEN_ALL + [
	"Audio",
	"AugmentationPipeline",
	"AugmentationTransform",
	"Sequential",
	"Gain",
	"Normalize",
	"Clip",
	"Shift",
	"Crop",
	"Reverb",
	"Lowpass",
	"RandomGain",
	"RandomNoise",
	"RandomShift",
	"RandomCrop",
	"RandomReverb",
	"RandomLowpass",
	"RandomColoredNoise",
	"AudioCapture",
	"AudioCaptureChunk",
	"AudioCaptureConfig",
	"AudioEncodeProfile",
	"AudioEncoder",
	"AudioPlayer",
	"AudioPlayerConfig",
	"EncodedAudioPacket",
	"crop_to",
	"length_mask",
	"mix_snr",
	"noise_like",
	"pad_to",
	"stack",
	"decode_file",
	"decode_memory",
	"encode_interleaved_wav_f32",
	"encode_wav_f32",
	"player_from_audio",
	"save_wav_f32",
]
