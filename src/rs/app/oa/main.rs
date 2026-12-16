//! `oa` — command-line application over the OA library.
//!
//! One binary with subcommands. The Viewer and Editor own their application
//! policy; both use the presentation and rendering services in `oa`.

use std::error::Error;

use oa::Cli;

#[cfg(test)]
#[path = "../../../../test/rs/support/test_vk_fixture.rs"]
mod test_vk_fixture;

mod anilm;
mod editor;
mod record;
mod tune;
mod viewer;

#[derive(Default)]
struct Args {
	path: String,
	screenshot: String,
	layout: String,
	camera: u32,
	window: bool,
	hide_cursor: bool,
	device: u32,
	samples: u32,
	shapes: String,
	anilm: anilm::AnilmArgs,
}

fn main() -> Result<(), Box<dyn Error>> {
	let mut cli: Cli<Args> = Cli::new("oa", "OA GPU compute runtime");
	{
		let view = cli.add_subcommand(
			"view",
			"preview a glTF model, image, video, or audio file without scene editing",
		);
		view.add_positional("path", |a: &mut Args| &mut a.path, "file to open", true);
		view.add_option(
			"--screenshot",
			|a: &mut Args| &mut a.screenshot,
			"save a headless 1280×720 GLB screenshot to this image path",
		);
	}
	{
		let edit = cli.add_subcommand(
			"edit",
			"open a glTF or USD model/animation (or a new empty scene) in the scene editor",
		);
		edit.add_positional(
			"path",
			|a: &mut Args| &mut a.path,
			"optional GLB, glTF, or USD file to edit (omit for a new empty scene)",
			false,
		);
	}
	{
		let record = cli.add_subcommand(
			"record",
			"preview and record a camera to hardware-encoded MP4",
		);
		record.add_option(
			"--camera",
			|a: &mut Args| &mut a.camera,
			"camera device index (default 0)",
		);
	}
	{
		let capture = cli.add_subcommand(
			"capture",
			"preview and record a desktop-selected screen or window",
		);
		capture.add_flag(
			"--window",
			|a: &mut Args, value| a.window = value,
			"select a window instead of a screen",
		);
		capture.add_flag(
			"--hide-cursor",
			|a: &mut Args, value| a.hide_cursor = value,
			"exclude the pointer from the recording",
		);
	}
	{
		let workspace = cli.add_subcommand(
			"workspace",
			"open the viewer's workspace mode with two demo figure panes",
		);
		workspace.add_option(
			"--layout",
			|a: &mut Args| &mut a.layout,
			"restore a dock layout JSON produced by Workspace::to_json",
		);
	}
	{
		let tune = cli.add_subcommand(
			"tune",
			"run the measured GEMM tile search and persist the tuned record to .vkcache",
		);
		tune.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
		tune.add_option(
			"--samples",
			|a: &mut Args| &mut a.samples,
			"dispatches per geometry (default 16)",
		);
		tune.add_option(
			"--shapes",
			|a: &mut Args| &mut a.shapes,
			"comma-separated MxNxK list (default suite)",
		);
	}
	{
		let anilm = cli.add_subcommand(
			"anilm",
			"train the ANILM motion model or generate motion sequences",
		);
		anilm.add_positional(
			"op",
			|a: &mut Args| &mut a.anilm.op,
			"operation: generate|train|import-clip",
			true,
		);
		anilm.add_option(
			"--preset",
			|a: &mut Args| &mut a.anilm.preset,
			"train: named architecture preset: tiny|small|demo-4m|medium|medium-9m|large",
		);
		anilm.add_option(
			"--config",
			|a: &mut Args| &mut a.anilm.config,
			"train: optional JSON config file overriding preset defaults",
		);
		anilm.add_option(
			"--stage",
			|a: &mut Args| &mut a.anilm.stage,
			"train: stage to run: all|tokenizer|prior",
		);
		anilm.add_option(
			"--tokenizer-ckpt",
			|a: &mut Args| &mut a.anilm.tokenizer_checkpoint,
			"train: pre-trained tokenizer checkpoint or bundle for --stage prior",
		);
		anilm.add_option(
			"--prior-ckpt",
			|a: &mut Args| &mut a.anilm.prior_checkpoint,
			"bundle: pre-trained prior checkpoint to package",
		);
		anilm.add_option(
			"--text-cache",
			|a: &mut Args| &mut a.anilm.text_cache,
			"train: disk directory for cached native CLIP caption features (empty disables)",
		);
		anilm.add_option(
			"--cfg-dropout",
			|a: &mut Args| &mut a.anilm.cfg_dropout,
			"train: text conditioning dropout probability for CFG (default 0.10)",
		);
		anilm.add_option(
			"--lm-dropout",
			|a: &mut Args| &mut a.anilm.prior_dropout,
			"train: prior residual dropout probability (0 disables)",
		);
		anilm.add_option(
			"--metrics",
			|a: &mut Args| &mut a.anilm.metrics_dir,
			"train: JSONL metrics directory (empty disables)",
		);
		anilm.add_option(
			"--cfg-scale",
			|a: &mut Args| &mut a.anilm.cfg_scale,
			"generate: classifier-free guidance scale (1.0 disables CFG)",
		);
		anilm.add_option(
			"--safetensors",
			|a: &mut Args| &mut a.anilm.safetensors,
			"import-clip: source HuggingFace CLIP SafeTensors file",
		);
		anilm.add_option(
			"--model",
			|a: &mut Args| &mut a.anilm.model,
			"generate: ANILM bundle path (required)",
		);
		anilm.add_option(
			"--dataset",
			|a: &mut Args| &mut a.anilm.dataset,
			"corpus directory",
		);
		anilm.add_option(
			"--split",
			|a: &mut Args| &mut a.anilm.split,
			"corpus split name",
		);
		anilm.add_option("--seed", |a: &mut Args| &mut a.anilm.seed, "random seed");
		anilm.add_option(
			"--out-dir",
			|a: &mut Args| &mut a.anilm.out_dir,
			"generate: output directory",
		);
		anilm.add_option(
			"--gen-count",
			|a: &mut Args| &mut a.anilm.count,
			"generate: number of sequences",
		);
		anilm.add_option(
			"--gen-temp",
			|a: &mut Args| &mut a.anilm.temperature,
			"generate: sampling temperature",
		);
		anilm.add_option(
			"--gen-len",
			|a: &mut Args| &mut a.anilm.max_len,
			"generate: max generation length (tokens)",
		);
		anilm.add_option(
			"--conditioning-clip",
			|a: &mut Args| &mut a.anilm.conditioning_clip,
			"generate: conditioning clip index",
		);
		anilm.add_option(
			"--caption-index",
			|a: &mut Args| &mut a.anilm.caption_index,
			"generate: caption index within clip",
		);
		anilm.add_option(
			"--prompt",
			|a: &mut Args| &mut a.anilm.prompt,
			"generate: text prompt (requires native CLIP)",
		);
		anilm.add_flag(
			"--usdz",
			|a: &mut Args, value| a.anilm.usdz = value,
			"generate: also save a 22-joint CMP skeleton preview as USDZ",
		);
		anilm.add_option(
			"--val-split",
			|a: &mut Args| &mut a.anilm.validation_split,
			"train: validation split name",
		);
		anilm.add_option(
			"--val-batches",
			|a: &mut Args| &mut a.anilm.validation_batches,
			"train: max validation batches (0=all)",
		);
		anilm.add_option(
			"--output",
			|a: &mut Args| &mut a.anilm.output,
			"train: output model path",
		);
		anilm.add_option(
			"--max-clips",
			|a: &mut Args| &mut a.anilm.max_clips,
			"train: max clips to load (0=all)",
		);
		anilm.add_option(
			"--tok-epochs",
			|a: &mut Args| &mut a.anilm.tokenizer_epochs,
			"train: tokenizer training epochs",
		);
		anilm.add_option(
			"--lm-epochs",
			|a: &mut Args| &mut a.anilm.prior_epochs,
			"train: prior training epochs",
		);
		anilm.add_option(
			"--steps-per-epoch",
			|a: &mut Args| &mut a.anilm.steps_per_epoch,
			"train: cap steps per epoch (0=full pass)",
		);
		anilm.add_option(
			"--batch",
			|a: &mut Args| &mut a.anilm.batch_size,
			"train: batch size",
		);
		anilm.add_option(
			"--seq-len",
			|a: &mut Args| &mut a.anilm.sequence_len,
			"train: tokenizer sequence length",
		);
		anilm.add_option(
			"--lm-seq-len",
			|a: &mut Args| &mut a.anilm.prior_sequence_len,
			"train: prior sequence length",
		);
		anilm.add_option(
			"--codes",
			|a: &mut Args| &mut a.anilm.num_codes,
			"train: number of VQ codes",
		);
		anilm.add_option(
			"--width",
			|a: &mut Args| &mut a.anilm.tokenizer_width,
			"train: tokenizer width",
		);
		anilm.add_option(
			"--code-dim",
			|a: &mut Args| &mut a.anilm.code_dim,
			"train: code dimension",
		);
		anilm.add_option(
			"--down-t",
			|a: &mut Args| &mut a.anilm.downsample_stages,
			"train: downsample stages",
		);
		anilm.add_option(
			"--depth",
			|a: &mut Args| &mut a.anilm.depth,
			"train: tokenizer depth",
		);
		anilm.add_option(
			"--commit-beta",
			|a: &mut Args| &mut a.anilm.commitment_beta,
			"train: VQ commitment beta",
		);
		anilm.add_option(
			"--ema-decay",
			|a: &mut Args| &mut a.anilm.ema_decay,
			"train: EMA decay",
		);
		anilm.add_option(
			"--ema-eps",
			|a: &mut Args| &mut a.anilm.ema_epsilon,
			"train: EMA epsilon",
		);
		anilm.add_option(
			"--dead-thresh",
			|a: &mut Args| &mut a.anilm.dead_threshold,
			"train: dead code threshold",
		);
		anilm.add_option(
			"--dmodel",
			|a: &mut Args| &mut a.anilm.model_width,
			"train: prior model width",
		);
		anilm.add_option(
			"--lm-heads",
			|a: &mut Args| &mut a.anilm.num_heads,
			"train: prior attention heads",
		);
		anilm.add_option(
			"--lm-layers",
			|a: &mut Args| &mut a.anilm.num_layers,
			"train: prior layers",
		);
		anilm.add_option(
			"--lm-ffn",
			|a: &mut Args| &mut a.anilm.hidden_width,
			"train: prior FFN hidden width",
		);
		anilm.add_option(
			"--lm-max-seq-len",
			|a: &mut Args| &mut a.anilm.max_sequence_len,
			"train: prior max sequence length",
		);
		anilm.add_option(
			"--lm-ffn-type",
			|a: &mut Args| &mut a.anilm.ffn_type,
			"train: FFN type: dense|moe|hybrid",
		);
		anilm.add_option(
			"--lm-moe-experts",
			|a: &mut Args| &mut a.anilm.moe_num_experts,
			"train: MoE expert count",
		);
		anilm.add_option(
			"--lm-moe-top-k",
			|a: &mut Args| &mut a.anilm.moe_experts_per_token,
			"train: MoE top-k",
		);
		anilm.add_option(
			"--lm-moe-every",
			|a: &mut Args| &mut a.anilm.moe_every,
			"train: MoE every N layers",
		);
		anilm.add_option(
			"--lm-moe-balance-rate",
			|a: &mut Args| &mut a.anilm.moe_balance_rate,
			"train: MoE balance rate",
		);
		anilm.add_option(
			"--lm-moe-aux-alpha",
			|a: &mut Args| &mut a.anilm.moe_aux_loss_alpha,
			"train: MoE aux loss alpha",
		);
		anilm.add_option(
			"--lm-moe-z-beta",
			|a: &mut Args| &mut a.anilm.moe_router_z_loss_beta,
			"train: MoE router z-loss beta",
		);
		anilm.add_option(
			"--tok-lr",
			|a: &mut Args| &mut a.anilm.tokenizer_learning_rate,
			"train: tokenizer learning rate",
		);
		anilm.add_option(
			"--tok-min-lr",
			|a: &mut Args| &mut a.anilm.tokenizer_minimum_learning_rate,
			"train: tokenizer min lr",
		);
		anilm.add_option(
			"--tok-warmup",
			|a: &mut Args| &mut a.anilm.tokenizer_warmup_steps,
			"train: tokenizer warmup steps",
		);
		anilm.add_option(
			"--tok-wd",
			|a: &mut Args| &mut a.anilm.tokenizer_weight_decay,
			"train: tokenizer weight decay",
		);
		anilm.add_option(
			"--lm-lr",
			|a: &mut Args| &mut a.anilm.prior_learning_rate,
			"train: prior learning rate",
		);
		anilm.add_option(
			"--lm-min-lr",
			|a: &mut Args| &mut a.anilm.prior_minimum_learning_rate,
			"train: prior min lr",
		);
		anilm.add_option(
			"--lm-warmup",
			|a: &mut Args| &mut a.anilm.prior_warmup_steps,
			"train: prior warmup steps",
		);
		anilm.add_option(
			"--lm-wd",
			|a: &mut Args| &mut a.anilm.prior_weight_decay,
			"train: prior weight decay",
		);
		anilm.add_option(
			"--text-conditioning",
			|a: &mut Args| &mut a.anilm.text_conditioning,
			"train: text conditioning: clip|none",
		);
		anilm.add_option(
			"--clip-text-model",
			|a: &mut Args| &mut a.anilm.clip_text_model,
			"train: CLIP text model path",
		);
		anilm.add_option(
			"--clip-merges",
			|a: &mut Args| &mut a.anilm.clip_merges,
			"train: CLIP BPE merges path",
		);
		anilm.add_option(
			"--checkpoint-dir",
			|a: &mut Args| &mut a.anilm.checkpoint_directory,
			"train: checkpoint directory",
		);
		anilm.add_option(
			"--model-dir",
			|a: &mut Args| &mut a.anilm.checkpoint_directory,
			"train: checkpoint directory (alias)",
		);
		anilm.add_option(
			"--checkpoint-save-every",
			|a: &mut Args| &mut a.anilm.checkpoint_save_every,
			"train: save every N steps",
		);
		anilm.add_option(
			"--ckpt-save-every",
			|a: &mut Args| &mut a.anilm.checkpoint_save_every,
			"train: save every N steps (alias)",
		);
		anilm.add_option(
			"--checkpoint-keep",
			|a: &mut Args| &mut a.anilm.checkpoint_keep,
			"train: max checkpoints to keep",
		);
		anilm.add_option(
			"--ckpt-max-keep",
			|a: &mut Args| &mut a.anilm.checkpoint_keep,
			"train: max checkpoints to keep (alias)",
		);
		anilm.add_flag(
			"--resume",
			|a: &mut Args, v| a.anilm.resume = v,
			"train: resume from latest checkpoint",
		);
		anilm.add_flag(
			"--no-checkpoint",
			|a: &mut Args, v| a.anilm.no_checkpoint = v,
			"train: disable checkpointing",
		);
		anilm.add_flag(
			"--restore-best",
			|a: &mut Args, v| a.anilm.restore_best = v,
			"train: restore best checkpoint after training",
		);
		anilm.add_flag(
			"--ckpt-restore-best",
			|a: &mut Args, v| a.anilm.restore_best = v,
			"train: restore best (alias)",
		);
		anilm.add_flag(
			"--no-restore-best",
			|a: &mut Args, v| a.anilm.restore_best = !v,
			"train: do not restore best",
		);
		anilm.add_flag(
			"--unconditional",
			|a: &mut Args, v| {
				if v {
					a.anilm.text_conditioning = "none".into();
				}
			},
			"train: disable text conditioning",
		);
	}
	cli.require_subcommand(1, 1);
	cli.set_epilog(
		"`oa view` previews media; `oa edit` opens the scene editor; `oa record` previews a camera; `oa capture` shares a screen/window. Space records/stops and Ctrl+S saves. `oa workspace` opens two demo figures. `oa anilm generate` produces ANILM motion sequences; `oa anilm train` trains the tokenizer and prior.",
	);

	let argv: Vec<String> = std::env::args().collect();
	if !cli.parse_args(&argv[1..]) {
		if cli.help_requested() {
			return Ok(());
		}
		return Err("invalid command line (see `oa --help`)".into());
	}
	match cli.active_subcommand() {
		"view" => Ok(viewer::run(&cli.config().path, &cli.config().screenshot)?),
		"edit" => Ok(editor::run(&cli.config().path)?),
		"record" => Ok(record::run(cli.config().camera)?),
		"capture" => Ok(record::capture(
			cli.config().window,
			cli.config().hide_cursor,
		)?),
		"workspace" => Ok(viewer::run_workspace(&cli.config().layout)?),
		"anilm" => Ok(anilm::run(&cli.config().anilm)?),
		"tune" => Ok(tune::run(
			cli.config().device as usize,
			if cli.config().samples == 0 {
				16
			} else {
				cli.config().samples
			},
			&cli.config().shapes,
		)?),
		name => Err(format!("unknown subcommand `{name}`").into()),
	}
}
