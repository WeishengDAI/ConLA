"""Training loop wrapper for ConLA dual-head latent action quantization."""

from math import sqrt
from random import choice
from pathlib import Path
from shutil import rmtree
import wandb

from beartype import beartype

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.utils import make_grid, save_image

import torchvision.transforms as T

from laq_model.optimizer import get_optimizer

from ema_pytorch import EMA


from laq_model.con_dataset_dual_head import ImageVideoDataset


from accelerate import Accelerator, DistributedDataParallelKwargs

from einops import rearrange


def exists(val):
    """Return True when a value is not None."""
    return val is not None

def noop(*args, **kwargs):
    """Default no-op callback used by train()."""
    pass

def cycle(dl):
    """Turn a finite DataLoader into an infinite iterator."""
    while True:
        for data in dl:
            yield data



def accum_log(log, new_logs):
    """Accumulate scalar logs across gradient accumulation steps."""
    for key, new_value in new_logs.items():
        old_value = log.get(key, 0.)
        log[key] = old_value + new_value
    return log

# main trainer class

@beartype
class LAQTrainer(nn.Module):
    """Own the optimizer, data pipeline, checkpoints, and validation images."""
    def __init__(
        self,
        vae,
        *,
        num_train_steps,
        batch_size,
        folder,
        traj_info=None,
        train_on_images = False,
        lr = 3e-4,
        grad_accum_every = 1,
        wd = 0.,
        max_grad_norm = 0.5,
        discr_max_grad_norm = None,
        save_results_every = 50,
        save_model_every = 9998,
        results_folder = './results',
        use_ema = True,
        ema_update_after_step = 0,
        ema_update_every = 1,
        accelerate_kwargs: dict = dict(),
        weights = None,
        offsets = None,
    ):
        super().__init__()
        image_size = vae.image_size

        # Accelerate handles single-GPU and multi-GPU execution behind one API.
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters = True)
        self.accelerator = Accelerator(**accelerate_kwargs, kwargs_handlers=[ddp_kwargs])

        self.vae = vae
        self.results_folder_str = results_folder
        self.lr = lr

        self.use_ema = use_ema
        if self.is_main and use_ema:
            self.ema_vae = EMA(vae, update_after_step = ema_update_after_step, update_every = ema_update_every)

        self.register_buffer('steps', torch.Tensor([0]))

        self.num_train_steps = num_train_steps
        self.batch_size = batch_size
        self.grad_accum_every = grad_accum_every

        # The current ConLA branch trains without a discriminator branch.
        self.vae.discr = None # this seems to be missing

        if exists(self.vae.discr):
            all_parameters = set(vae.parameters())
            discr_parameters = set(vae.discr.parameters())
            vae_parameters = all_parameters - discr_parameters

            self.vae_parameters = vae_parameters

            self.optim = get_optimizer(vae_parameters, lr = lr, wd = wd)
            self.discr_optim = get_optimizer(discr_parameters, lr = lr, wd = wd)
        else:
            self.vae_parameters  = set(vae.parameters())
            self.optim = get_optimizer(self.vae_parameters, lr = lr, wd = wd)

        self.max_grad_norm = max_grad_norm
        self.discr_max_grad_norm = discr_max_grad_norm

        # Record whether the model should be interpreted as image-only or
        # frame-pair training.
        self.train_on_images = train_on_images
        
        
        # Build the Something-Something V2 dataset and loaders.
        self.ds = ImageVideoDataset(folder, image_size, offset=offsets)

        self.valid_ds = self.ds


        self.dl = DataLoader(
            self.ds,
            batch_size = batch_size,
            shuffle=True,
            num_workers=4,  # or more depending on your CPU cores
            pin_memory=True,  # Helps with faster data transfer to GPU
            prefetch_factor=2,
            )

        self.valid_dl = DataLoader(
            self.valid_ds,
            batch_size = batch_size,
            num_workers = 4)

        if exists(self.vae.discr):
            (
                self.vae,
                self.optim,
                self.discr_optim,
                self.dl
            ) = self.accelerator.prepare(
                self.vae,
                self.optim,
                self.discr_optim,
                self.dl
            )
        else:
            (
                self.vae,
                self.optim,
                self.dl
            ) = self.accelerator.prepare(
                self.vae,
                self.optim,
                self.dl
            )

        self.dl_iter = cycle(self.dl)
        self.valid_dl_iter = cycle(self.valid_dl)

        self.save_model_every = save_model_every
        self.save_results_every = save_results_every

        # All visualizations and checkpoints land under results_folder.
        self.results_folder = Path(results_folder)


        self.results_folder.mkdir(parents = True, exist_ok = True)

    def save(self, path):
        """Save model / optimizer state on the local main process."""
        if not self.accelerator.is_local_main_process:
            return

        if exists(self.vae.discr):
            pkg = dict(
                model = self.accelerator.get_state_dict(self.vae),
                optim = self.optim.state_dict(),
                discr_optim = self.discr_optim.state_dict(),
                steps = self.steps.item()
            )
        else:
            pkg = dict(
                model=self.accelerator.get_state_dict(self.vae),
                optim=self.optim.state_dict(),
                steps=self.steps.item()
            )

        # Save the iterator state as well so long runs can be resumed.
        pkg['dl_iter_state'] = self.get_dl_state(self.dl_iter)

        torch.save(pkg, path)

    def load(self, path):
        """Restore model and optimizer state from a checkpoint file."""
        path = Path(path)
        assert path.exists()
        pkg = torch.load(path)

        vae = self.accelerator.unwrap_model(self.vae)
        vae.load_state_dict(pkg['model'])

        self.optim.load_state_dict(pkg['optim'])
        if exists(self.vae.discr):
            self.discr_optim.load_state_dict(pkg['discr_optim'])
        


    def print(self, msg):
        """Print once through Accelerate-aware stdout."""
        self.accelerator.print(msg)

    @property
    def device(self):
        return self.accelerator.device

    @property
    def is_distributed(self):
        return not (self.accelerator.distributed_type == DistributedType.NO and self.accelerator.num_processes == 1)

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    @property
    def is_local_main(self):
        return self.accelerator.is_local_main_process

    def train_step(self):
        """Run one optimization step including logging and periodic exports."""
        device = self.device

        steps = int(self.steps.item())

        self.vae.train()

        # Collect step metrics in a plain dict so they can be logged once per
        # optimizer update.
        logs = {}

        # Gradient accumulation is used to emulate a larger effective batch size.
        for _ in range(self.grad_accum_every):
            img,img2,label = next(self.dl_iter)
            img = img.to(device)
            img2 = img2.to(device)
            label =label.to(device)

            # The model returns both the training loss and the number of unique
            # codebook ids used in the current batch.
            loss, num_unique_indices = self.vae(
                img,
                img2,
                label,
                step=steps,
            )

            self.accelerator.backward(loss / self.grad_accum_every)

            accum_log(logs, {'loss': loss.item() / self.grad_accum_every})
            accum_log(logs, {'num_unique_indices': num_unique_indices})

        if exists(self.max_grad_norm):
            self.accelerator.clip_grad_norm_(self.vae.parameters(), self.max_grad_norm)

        self.optim.step()
        self.optim.zero_grad()

        # Only one process should talk to WandB.
        if self.is_main:  # Ensure only the main process logs in a distributed setting
            wandb.log(logs)

        if self.is_main and self.use_ema:
            self.ema_vae.update()

        # Periodically export reconstructions to monitor training quality.
        if self.is_main and not (steps % self.save_results_every):
            unwrapped_vae = self.accelerator.unwrap_model(self.vae)
            vaes_to_evaluate = ((unwrapped_vae, str(steps)),)

            if self.use_ema:
                vaes_to_evaluate = ((self.ema_vae.ema_model, f'{steps}.ema'),) + vaes_to_evaluate

            for model, filename in vaes_to_evaluate:
                model.eval()

                valid_data,data2,label = next(self.valid_dl_iter)


                valid_data = valid_data.to(device)
                label = label.to(device)
                data2 = data2.to(device)
                recons = model(valid_data,data2,label,return_recons_only = True)


                if self.train_on_images:
                    imgs_and_recons = torch.stack((valid_data, recons), dim = 0)
                    # imgs_and_recons = torch.stack((valid_data, recons), dim = 0)
                    imgs_and_recons = rearrange(imgs_and_recons, 'r b ... -> (b r) ...')

                    imgs_and_recons = imgs_and_recons.detach().cpu().float().clamp(0., 1.)
                    grid = make_grid(imgs_and_recons, nrow = 2, normalize = True, value_range = (0, 1))

                    logs['reconstructions'] = grid
                    save_image(grid, str(self.results_folder / f'{filename}.png'))
                else:
                    # imgs_and_recons = torch.stack((valid_data[:,:,0],valid_data[:,:,-1], recons, recons+valid_data[:,:,0]), dim = 0)
                    imgs_and_recons = torch.stack((valid_data[:,:,0],valid_data[:,:,-1], recons), dim = 0)
                    # imgs_and_recons = torch.stack((valid_data, recons), dim = 0)
                    imgs_and_recons = rearrange(imgs_and_recons, 'r b ... -> (b r) ...')

                    imgs_and_recons = imgs_and_recons.detach().cpu().float().clamp(0., 1.)
                    grid = make_grid(imgs_and_recons, nrow = 3, normalize = True, value_range = (0, 1))

                    logs['reconstructions'] = grid

                    save_image(grid, str(self.results_folder / f'{filename}.png'))

            self.print(f'{steps}: saving to {str(self.results_folder)}')

        # Save model weights on a separate cadence from reconstruction images.
        if self.is_main and not (steps % self.save_model_every):
            state_dict = self.vae.state_dict()
            model_path = str(self.results_folder / f'vae.{steps}.pt')
            torch.save(state_dict, model_path)
            
            if self.use_ema:
                ema_state_dict = self.ema_vae.state_dict()
                model_path = str(self.results_folder / f'vae.{steps}.ema.pt')
                torch.save(ema_state_dict, model_path)

            self.print(f'{steps}: saving model to {str(self.results_folder)}')
            self.print(f'{steps}: loss and num_unique_indices {str(logs)}')

        self.steps += 1

        # Mirror the most important metrics to a local text file for quick
        # terminal-side inspection.
        if self.is_main and steps % 100 == 0:
            log_msg = f"[Step {steps}] loss: {logs['loss']:.4f}, num_unique_indices: {logs['num_unique_indices']}"
            print(log_msg)

            log_file_path = self.results_folder / "result.txt"
            with open(log_file_path, 'a') as f:
                f.write(log_msg + '\n')
        return logs

    def train(self, log_fn = noop):
        """Run the full training loop until num_train_steps is reached."""
        device = next(self.vae.parameters()).device
        if self.accelerator.is_main_process:
            wandb.init(project='phenaki_cnn',name=self.results_folder_str.split('/')[-1], config={
                "learning_rate": self.lr,
                "batch_size": self.batch_size,
                "num_train_steps": self.num_train_steps,
            })

        while self.steps < self.num_train_steps:
            logs = self.train_step()
            log_fn(logs)

        self.print('training complete')
        if self.accelerator.is_main_process:
            wandb.finish()  
