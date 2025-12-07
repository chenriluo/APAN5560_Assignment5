import torch
import torch.nn.functional as F
import os
import torch.nn as nn
from torchvision.utils import save_image
from tqdm.auto import tqdm

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

def train_model(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    """
    Train a given PyTorch model.

    Args:
        model: The neural network to train.
        data_loader: DataLoader for training data.
        criterion: Loss function (e.g., nn.CrossEntropyLoss()).
        optimizer: Optimizer (e.g., torch.optim.Adam).
        device: 'cpu' or 'cuda'.
        epochs: Number of training epochs.

    Returns:
        model: The trained model.
    """
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(data_loader):
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward + optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(data_loader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")

    print("Training complete.")
    return model

# ---- New function for Variational Autoencoder ----
def vae_loss_function(recon_x, x, mu, logvar, beta=500):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return beta * BCE + KLD


def train_vae_model(model, data_loader, optimizer, device='cpu', epochs=10):
    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for data, _ in progress_bar:
            inputs = data.to(device)
            optimizer.zero_grad()

            recon, mu, logvar = model(inputs)
            loss = vae_loss_function(recon, inputs, mu, logvar)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {running_loss/len(data_loader):.4f}")

    print("Training complete.")
    return model



@torch.no_grad()
def _save_gan_samples(G, fixed_noise, epoch, out_dir="gan_samples"):
    os.makedirs(out_dir, exist_ok=True)
    G.eval()
    fake = G(fixed_noise).cpu()

    save_image((fake + 1) / 2, f"{out_dir}/epoch_{epoch:03d}.png", nrow=8)


def train_gan(models,
              data_loader,
              criterion=None,
              optimizer=None,
              device='cpu',
              epochs=10,
              nz=100,
              lr=2e-4,
              betas=(0.5, 0.999),
              out_dir="gan_samples",
              label_smooth=1.0):
    
    assert isinstance(models, (tuple, list)) and len(models) == 2, \
        "models as (G, D)"
    G, D = models
    G.to(device); D.to(device)

    bce = nn.BCEWithLogitsLoss()

    # optimizers
    if optimizer is None:
        optG = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
        optD = torch.optim.Adam(D.parameters(), lr=lr, betas=betas)
    else:
        optG = optimizer["G"]
        optD = optimizer["D"]

    fixed_noise = torch.randn(64, nz, device=device)

    for ep in range(1, epochs + 1):
        G.train(); D.train()
        iterator = tqdm(data_loader, desc=f"Epoch {ep}/{epochs}") if _HAS_TQDM else data_loader
        for real, _ in iterator:
            real = real.to(device)
            bsz = real.size(0)

            optD.zero_grad()
            real_targets = torch.full((bsz, 1), label_smooth, device=device)
            logits_real = D(real)                       # (B,1)
            d_loss_real = bce(logits_real, real_targets)

            z = torch.randn(bsz, nz, device=device)
            fake = G(z)                                 # (B,1,28,28)
            fake_targets = torch.zeros(bsz, 1, device=device)
            logits_fake = D(fake.detach())
            d_loss_fake = bce(logits_fake, fake_targets)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optD.step()

            optG.zero_grad()
            logits_fake_for_g = D(fake)
            g_loss = bce(logits_fake_for_g, real_targets)
            g_loss.backward()
            optG.step()

            if _HAS_TQDM:
                iterator.set_postfix(D=f"{d_loss.item():.3f}", G=f"{g_loss.item():.3f}")

        _save_gan_samples(G, fixed_noise, ep, out_dir=out_dir)
        print(f"Epoch {ep}/{epochs} | D: {d_loss.item():.3f} | G: {g_loss.item():.3f}")

    return G, D



def train_diffusion(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    """
    Train the DiffusionModel using the same style as other trainer functions,
    """
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        pbar = tqdm(data_loader, desc=f"[Diffusion] Epoch {epoch+1}/{epochs}")

        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(device)

            loss = model.train_step(images, optimizer, criterion)
            running_loss += loss

            pbar.set_postfix({"loss": f"{loss:.4f}"})

        avg_loss = running_loss / len(data_loader)
        print(f"[Diffusion] Epoch {epoch+1}/{epochs}  Avg Loss: {avg_loss:.4f}")

    print("Training completed.")
    return model



def train_energy(
    model,
    data_loader,
    optimizer,
    device='cpu',
    epochs=10,
    n_neg_steps=60,
    step_size=50.0,
):
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        pbar = tqdm(data_loader, desc=f"[EBM] Epoch {epoch+1}/{epochs}")

        for x_pos, _ in pbar:
            x_pos = x_pos.to(device)

            # ----- 1) init negative samples -----
            x_neg = torch.rand_like(x_pos) * 2 - 1
            x_neg = x_neg.to(device)

            # ----- 2) gradient descent on input -----
            for _ in range(n_neg_steps):
                x_neg.requires_grad_(True)
                energy_neg = model(x_neg).sum()
                grad_x, = torch.autograd.grad(energy_neg, x_neg)

                with torch.no_grad():
                    x_neg = x_neg - step_size * grad_x
                    x_neg.clamp_(-1, 1)

            x_neg = x_neg.detach()

            # ----- 3) compute energies -----
            energy_pos = model(x_pos)
            energy_neg = model(x_neg)

            loss = energy_pos.mean() - energy_neg.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss:.4f}"})

        avg_loss = running_loss / len(data_loader)
        print(f"[EBM] Epoch {epoch+1}/{epochs}  Avg Loss: {avg_loss:.4f}")

    return model

