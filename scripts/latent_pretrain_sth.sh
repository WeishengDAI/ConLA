#!/usr/bin/env bash
set -e

# Locate the checkout without storing a machine-specific directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# Make local Python modules importable when the script is launched from bash.
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# TPU / XLA runtime flags copied from the original training setup.
export LIBTPU_INIT_ARGS="--xla_tpu_megacore_fusion_allow_ags=false --xla_enable_async_collective_permute=true --xla_tpu_enable_ag_backward_pipelining=true --xla_tpu_enable_data_parallel_all_reduce_opt=true --xla_tpu_data_parallel_opt_different_sized_ops=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true"

# Optional environment overrides keep local paths out of source control.
export absolute_path="${CONLA_ROOT:-$PROJECT_DIR}"
export llama_tokenizer_path="$absolute_path/LWM-Chat-1M-Jax/tokenizer.model"
export output_dir="${CONLA_OUTPUT_DIR:-$absolute_path/outputs}"

# WandB / output naming.
export project_id='ConLA'
export experiment_note='conla'

# This dataset is the pseudo-delta corpus generated from Something-Something V2.
export dataset_path="${CONLA_DATASET_PATH:-$absolute_path/conla_ckpt/inf_dataset/dual_output_split_inverse.jsonl}"
export experiment_id='conla'


# Launch ConLA latent pretraining from the LWM base checkpoint.
python3 -u -m latent_pretraining.train \
    --modality='vision,text,delta' \
    --mesh_dim='!-1,4,1,1' \
    --dtype='bf16' \
    --total_steps=6000 \
    --log_freq=1 \
    --eval_steps=0 \
    --save_model_freq=0 \
    --eval_log_freq=100 \
    --save_milestone_freq=6000 \
    --load_llama_config='7b' \
    --load_checkpoint="params::$absolute_path/LWM-Chat-1M-Jax/params" \
    --update_llama_config="dict(delta_vocab_size=8,theta=50000000,max_sequence_length=2048,use_flash_attention=True,scan_attention=True,scan_query_chunk_size=512,scan_key_chunk_size=1024,remat_attention='nothing_saveable',scan_mlp=True,scan_mlp_chunk_size=8192,remat_mlp='nothing_saveable',remat_block='nothing_saveable',scan_layers=True)" \
    --tokenizer.vocab_file="$llama_tokenizer_path" \
    --optimizer.type='adamw' \
    --llama.delta_vocab_size=8 \
    --optimizer.accumulate_gradient_steps=1 \
    --optimizer.adamw_optimizer.weight_decay=0 \
    --optimizer.adamw_optimizer.lr=2e-5 \
    --optimizer.adamw_optimizer.end_lr=2e-5 \
    --optimizer.adamw_optimizer.lr_warmup_steps=0 \
    --optimizer.adamw_optimizer.lr_decay_steps=100 \
    --use_data_sharded_loader=True \
    --train_dataset.type='json_vision_delta' \
    --train_dataset.delta_vision_text_processor.fields_from_example='fields' \
    --train_dataset.delta_vision_text_processor.n_tokens_per_delta=4 \
    --train_dataset.delta_vision_text_processor.max_n_frames=1 \
    --train_dataset.delta_vision_text_processor.img_aug=False \
    --train_dataset.json_delta_dataset.mode="pad" \
    --train_dataset.json_delta_dataset.path="$dataset_path" \
    --train_dataset.json_delta_dataset.seq_length=384 \
    --train_dataset.json_delta_dataset.batch_size=256 \
    --train_dataset.json_delta_dataset.tokenizer_processes=1 \
    --train_dataset.json_delta_dataset.tokenizer_parallel_chunk_size=256 \
    --train_dataset.json_delta_dataset.tokenizer_parallel_batch_size=256 \
    --train_dataset.json_delta_dataset.use_data_sharded_loader=True \
    --checkpointer.save_optimizer_state=False \
    --autoresume=False \
    --logger.append_uuid=False \
    --logger.online=True \
    --logger.project_id="$project_id" \
    --logger.experiment_id="$experiment_id" \
    --logger.experiment_note="$experiment_note" \
    --logger.output_dir="$output_dir" \
    --logger.wandb_dir="$HOME/experiment_output/$project_id"
