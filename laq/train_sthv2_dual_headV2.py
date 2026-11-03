"""Launch dual-head LAQ training on Something-Something V2 frame pairs.

This file is intentionally tiny: it defines the model hyperparameters used in
ConLA and hands the actual training loop over to LAQTrainer.
"""

from laq_model.laq_trainer_dual_head import LAQTrainer
from laq_model.latent_action_quantization_dual_headV2 import LatentActionQuantization


# Build the dual-head quantizer used to turn frame-pair motion into a short
# sequence of discrete latent action codes.
laq = LatentActionQuantization(
    dim = 1024,
    quant_dim=32,
    codebook_size = 8,
    image_size = 256,
    patch_size = 32,
    spatial_depth = 8, #8
    temporal_depth = 8, #8
    dim_head = 64,
    heads = 16,
    code_seq_len=4,
).cuda()


# Wrap the model with the trainer that owns the dataset loader, optimizer,
# checkpointing, and visualization logic.
trainer = LAQTrainer(
    laq,
    folder = '../data/something_somethingV2/frames/all_data/',
    offsets = 30,
    batch_size = 96,
    grad_accum_every = 1,
    train_on_images = False,
    use_ema = False,
    num_train_steps = 100005,
    results_folder='results_sth',
    lr=1e-4,
    save_model_every=10000,
    save_results_every=5000,
)


# Start the full optimization loop.
trainer.train()
