import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image
from typing import Optional
import os


@torch.no_grad()
def generate_samples(
    model,
    device: str = "cpu",
    num_samples: int = 10,
    diffusion_steps: int = 100,
    nz: int = 100,
    model_type: str = "auto",
):
    """
    Generate samples from a trained model (VAE, GAN, or Diffusion).

    Args:
        model: trained model (VAE, GAN generator, or DiffusionModel)
        device: 'cpu' or 'cuda'
        num_samples: number of samples to generate
        diffusion_steps: number of reverse diffusion steps (for Diffusion model)
        nz: latent vector size (only used for GAN)
        model_type: 'VAE', 'GAN', 'Diffusion', or 'auto' (automatically infer type)
    """
    model.to(device)
    model.eval()

    # --------- auto-detect model type ---------
    if model_type == "auto":
        if hasattr(model, "encoder") and hasattr(model, "decoder"):
            model_type = "VAE"
        # DiffusionModel has schedule_fn & reverse_diffusion in our implementation
        elif hasattr(model, "schedule_fn") and hasattr(model, "reverse_diffusion"):
            model_type = "Diffusion"
        else:
            model_type = "GAN"

    # ============ VAE Generate ============
    if model_type == "VAE":
        latent_dim = model.encoder.fc_mu.out_features
        z = torch.randn(num_samples, latent_dim).to(device)
        samples = model.decoder(z).cpu()
        samples = samples.view(-1, 1, 28, 28)

    # ============ GAN Generate ============
    elif model_type == "GAN":
        z = torch.randn(num_samples, nz, device=device)
        samples = model(z).detach().cpu()
        # [-1, 1] → [0, 1] for Tanh output
        samples = (samples + 1) / 2 if samples.min() < 0 else samples.clamp_(0, 1)

    # ============ Diffusion Generate ============
    elif model_type == "Diffusion":
        # Our DiffusionModel wraps a UNet with attributes: num_channels, image_size
        C = model.network.num_channels
        H = W = model.network.image_size

        initial_noise = torch.randn(num_samples, C, H, W, device=device)

        # DiffusionModel.generate() already does reverse diffusion + denormalize
        samples = model.generate(
            num_images=num_samples,
            diffusion_steps=diffusion_steps,
            image_size=H,
            initial_noise=initial_noise,
        ).cpu()

        # Ensure in [0,1] for visualization
        samples = samples.clamp(0, 1)
    
    elif model_type == "EBM":
        # CIFAR-10: start from random noise images
        C, H, W = 3, 32, 32
        x = torch.rand(num_samples, C, H, W, device=device) * 2 - 1

        for _ in range(diffusion_steps):
            x.requires_grad_(True)
            energy = model(x).sum()
            grad_x, = torch.autograd.grad(energy, x)

            with torch.no_grad():
                x = x - 50.0 * grad_x
                x.clamp_(-1, 1)

        samples = (x.clamp(-1, 1) + 1) / 2
        samples = samples.cpu()
        model_type = "EBM"

    else:
        raise ValueError("model_type must be 'VAE', 'GAN', 'Diffusion', 'EBM', or 'auto'")

    # ============ Visualization ============
    nrow = min(10, num_samples)
    grid = make_grid(samples, nrow=nrow, padding=2)

    plt.figure(figsize=(nrow, 1.5))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0))
    plt.title(f"Generated Samples ({model_type})")
    plt.show()

    return samples
