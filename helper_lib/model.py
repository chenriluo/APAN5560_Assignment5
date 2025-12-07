import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
import math
import copy



# ---- 1. Fully Connected Neural Network ----
class FCNN(nn.Module):
    def __init__(self, input_size=32*32*3, num_classes=10):
        super(FCNN, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ---- 2. Simple CNN ----
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # Conv2D layer 1
        # Input: 3x64x64 → Output: 16x64x64
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        # MaxPooling layer 1
        # 16x64x64 → 16x32x32
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)       
        # Conv2D layer 2
        # 16x32x32 → 32x32x32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        # MaxPooling layer 2
        # 32x32x32 → 32x16x16
        # Flatten: 32 * 16 * 16 = 8192
        self.fc1 = nn.Linear(32 * 16 * 16, 100)  # Fully connected layer (100 units)
        self.fc2 = nn.Linear(100, 10)            # Output layer (10 classes)

    def forward(self, x):
        # Conv1 + ReLU + Pool
        x = self.pool(F.relu(self.conv1(x)))
        # Conv2 + ReLU + Pool
        x = self.pool(F.relu(self.conv2(x)))
        # Flatten
        x = x.view(-1, 32 * 16 * 16)
        # FC1 + ReLU
        x = F.relu(self.fc1(x))
        # FC2 (output logits)
        x = self.fc2(x)
        return x


# ---- 3. Enhanced CNN  ----
class EnhancedCNN(nn.Module):
    def __init__(self):
        super(EnhancedCNN, self).__init__()
        # Convolutional Layer 1 with BatchNorm
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)  # Batch Normalization after Conv1
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolutional Layer 2 with BatchNorm
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)  # Batch Normalization after Conv2

        # Third convolutional layer
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # Output channels = 64
        self.bn3 = nn.BatchNorm2d(64)  # Batch Normalization after Conv3

        # Fourth convolutional layer
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # Output channels = 128
        self.bn4 = nn.BatchNorm2d(128)  # Batch Normalization after Conv4

        # Fully connected layers with Dropout
        self.fc1 = nn.Linear(128 * 2 * 2, 128)
        self.dropout = nn.Dropout(0.5)  # Dropout with 50% probability
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # First convolutional layer
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Second convolutional layer
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Third convolutional layer
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Fourth convolutional layer
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Flatten the feature map
        x = x.view(-1, 128 * 2 * 2)

        # Fully connected layer 1 with Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # Fully connected layer 2 (output)
        x = self.fc2(x)
        return x

# -------- Variational Encoder --------
class VariationalEncoder(nn.Module):
    def __init__(self, latent_dim=2):
        super(VariationalEncoder, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.flatten(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar   

# -------- Decoder --------
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(2, 128 * 4 * 4)
        self.convtrans1 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.convtrans2 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.convtrans3 = nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 4, 4)
        x = F.relu(self.convtrans1(x))
        x = F.relu(self.convtrans2(x))
        x = torch.sigmoid(self.convtrans3(x))
        return x

# -------- VAE Wrapper --------
class VAE(nn.Module):
    def __init__(self, encoder, decoder, beta=1.0):
        super(VAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mu, logvar


# GAN for 28x28
class GANGenerator28(nn.Module):
    
    def __init__(self, nz=100):
        super().__init__()
        self.nz = nz
        self.fc = nn.Linear(nz, 7*7*128)
        self.net = nn.Sequential(
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        if z.dim() == 2:  # (B, nz) -> (B, nz,1,1)
            z = z.view(z.size(0), z.size(1), 1, 1)
        x = self.fc(z.view(z.size(0), -1))                # (B, 7*7*128)
        x = x.view(z.size(0), 128, 7, 7)                  # (B,128,7,7)
        x = self.net(x)                                   # (B,1,28,28)
        return x


class GANDiscriminator28(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Linear(128*7*7, 1)

    def forward(self, x):
        h = self.net(x)                     # (B,128,7,7)
        h = h.view(h.size(0), -1)           # (B, 128*7*7)
        logit = self.head(h)                # (B,1)
        return logit

# ----- Diffusion model components -----

def offset_cosine_diffusion_schedule(diffusion_times, min_signal_rate=0.02, max_signal_rate=0.95):
    """
    diffusion_times: Tensor in [0,1], any shape.
    Returns:
        noise_rates, signal_rates with same shape as diffusion_times.
    This matches the offset-cosine schedule from the practical.
    """
    original_shape = diffusion_times.shape
    t = diffusion_times.flatten()

    # angles corresponding to min/max signal rates
    start_angle = torch.acos(torch.tensor(max_signal_rate, dtype=torch.float32, device=diffusion_times.device))
    end_angle = torch.acos(torch.tensor(min_signal_rate, dtype=torch.float32, device=diffusion_times.device))

    diffusion_angles = start_angle + t * (end_angle - start_angle)

    signal_rates = torch.cos(diffusion_angles).reshape(original_shape)
    noise_rates = torch.sin(diffusion_angles).reshape(original_shape)
    return noise_rates, signal_rates


class SinusoidalEmbedding(nn.Module):
    """
    Time/noise-level embedding (like positional encoding).
    Expects input shape (B,1,1,1) and outputs (B,1,1,2*num_frequencies).
    """
    def __init__(self, num_frequencies=16):
        super().__init__()
        self.num_frequencies = num_frequencies
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_frequencies))
        self.register_buffer(
            "angular_speeds",
            2.0 * math.pi * frequencies.view(1, 1, 1, -1)
        )

    def forward(self, x):
        # x: (B,1,1,1)
        x = x.expand(-1, 1, 1, self.num_frequencies)
        sin_part = torch.sin(self.angular_speeds * x)
        cos_part = torch.cos(self.angular_speeds * x)
        return torch.cat([sin_part, cos_part], dim=-1)  # (B,1,1,2*num_frequencies)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.needs_projection = in_channels != out_channels
        if self.needs_projection:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.proj = nn.Identity()

        self.norm = nn.BatchNorm2d(in_channels, affine=False)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        residual = self.proj(x)
        # x = self.norm(x)
        x = self.swish(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, width, in_channels, block_depth):
        """
        width:  number of output channels
        in_channels: channels of input feature map
        block_depth: how many residual blocks at this resolution
        """
        super().__init__()
        self.blocks = nn.ModuleList()
        current_in = in_channels
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(current_in, width))
            current_in = width
        self.pool = nn.MaxPool2d(2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        x = self.pool(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, width, in_channels, block_depth):
        """
        width: number of output channels at this resolution
        in_channels: channels of incoming feature map before concatenating skip
        """
        super().__init__()
        self.blocks = nn.ModuleList()
        current_in = in_channels
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(current_in + width, width))
            current_in = width

    def forward(self, x, skips):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        for block in self.blocks:
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        return x


class UNet(nn.Module):
    """
    UNet backbone used inside the Diffusion Model.
    """
    def __init__(self, image_size, num_channels, embedding_dim=32):
        super().__init__()
        self.initial = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.num_channels = num_channels
        self.image_size = image_size
        self.embedding_dim = embedding_dim

        self.embedding = SinusoidalEmbedding(num_frequencies=embedding_dim // 2)
        # embedding produces (B,1,1,embedding_dim) which we will treat as 32 channels after permute.

        # Down path
        self.down1 = DownBlock(width=32, in_channels=32 + embedding_dim, block_depth=2)
        self.down2 = DownBlock(width=64, in_channels=32, block_depth=2)
        self.down3 = DownBlock(width=96, in_channels=64, block_depth=2)

        # Bottleneck
        self.mid1 = ResidualBlock(in_channels=96, out_channels=128)
        self.mid2 = ResidualBlock(in_channels=128, out_channels=128)

        # Up path
        self.up1 = UpBlock(width=96, in_channels=128, block_depth=2)
        self.up2 = UpBlock(width=64, in_channels=96, block_depth=2)
        self.up3 = UpBlock(width=32, in_channels=64, block_depth=2)

        self.final = nn.Conv2d(32, num_channels, kernel_size=1)
        nn.init.zeros_(self.final.weight)

    def forward(self, noisy_images, noise_variances):
        """
        noisy_images: (B,C,H,W)
        noise_variances: (B,1,1,1) – we pass noise_rates**2
        """
        skips = []

        x = self.initial(noisy_images)  # (B,32,H,W)

        noise_emb = self.embedding(noise_variances)  # (B,1,1,embedding_dim)
        noise_emb = F.interpolate(
            noise_emb.permute(0, 3, 1, 2),
            size=(self.image_size, self.image_size),
            mode="nearest",
        )  # (B,embedding_dim,H,W)

        x = torch.cat([x, noise_emb], dim=1)  # (B,32+embedding_dim,H,W)

        x = self.down1(x, skips)
        x = self.down2(x, skips)
        x = self.down3(x, skips)

        x = self.mid1(x)
        x = self.mid2(x)

        x = self.up1(x, skips)
        x = self.up2(x, skips)
        x = self.up3(x, skips)

        return self.final(x)


class DiffusionModel(nn.Module):
    """
    Wrapper that handles:
      - noise schedule
      - forward diffusion (adding noise)
      - reverse diffusion sampling
      - train_step / test_step (as in the practical)
    """

    def __init__(self, model, schedule_fn):
        super().__init__()
        self.network = model
        # EMA copy for sampling
        self.ema_network = copy.deepcopy(model)
        self.ema_network.eval()
        self.ema_decay = 0.8

        self.schedule_fn = schedule_fn
        self.normalizer_mean = 0.0
        self.normalizer_std = 1.0

    def to(self, device):
        # ensure both networks move together
        self.network.to(device)
        self.ema_network.to(device)
        return super().to(device)

    # ------------------- helpers -------------------
    def set_normalizer(self, mean, std):
        """
        mean, std: tensors of shape (C,) or scalar – same convention as torchvision.
        These are used to undo dataset normalization when generating samples.
        """
        self.normalizer_mean = mean
        self.normalizer_std = std

    def denormalize(self, x):
        return x * self.normalizer_std + self.normalizer_mean

    def denoise(self, noisy_images, noise_rates, signal_rates, training=True):
        """
        Predict noise given noisy image and time; then reconstruct the clean image.
        """
        if training:
            network = self.network
            network.train()
        else:
            network = self.ema_network
            network.eval()

        # The UNet takes noise_variances as second input
        noise_variances = noise_rates ** 2
        pred_noises = network(noisy_images, noise_variances)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    # ------------------- sampling -------------------
    def reverse_diffusion(self, initial_noise, diffusion_steps):
        """
        Starting from pure Gaussian noise, iteratively apply the learned
        reverse diffusion process.
        """
        step_size = 1.0 / diffusion_steps
        current_images = initial_noise

        for step in range(diffusion_steps):
            t = torch.ones(
                (initial_noise.shape[0], 1, 1, 1),
                device=initial_noise.device,
                dtype=torch.float32,
            ) * (1.0 - step * step_size)

            noise_rates, signal_rates = self.schedule_fn(t)
            pred_noises, pred_images = self.denoise(
                current_images, noise_rates, signal_rates, training=False
            )

            next_t = t - step_size
            next_noise_rates, next_signal_rates = self.schedule_fn(next_t)
            current_images = next_signal_rates * pred_images + next_noise_rates * pred_noises

        return pred_images

    def generate(self, num_images, diffusion_steps, image_size=28, initial_noise=None):
        """
        Generate new images from random noise (for MNIST 1x28x28 by default).
        """
        if initial_noise is None:
            initial_noise = torch.randn(
                (num_images, self.network.num_channels, image_size, image_size),
                device=next(self.parameters()).device,
            )
        with torch.no_grad():
            images = self.reverse_diffusion(initial_noise, diffusion_steps)
            return self.denormalize(images)

    # ------------------- training API -------------------
    def train_step(self, images, optimizer, loss_fn):
        """
        Single optimization step. This matches the code pattern from the
        Module 8 diffusion practical.
        """
        # Normalize images (inverse of dataset normalization)
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)

        diffusion_times = torch.rand(
            (images.size(0), 1, 1, 1), device=images.device
        )
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        pred_noises, _ = self.denoise(
            noisy_images, noise_rates, signal_rates, training=True
        )
        loss = loss_fn(pred_noises, noises)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # EMA update
        with torch.no_grad():
            for ema_param, param in zip(
                self.ema_network.parameters(), self.network.parameters()
            ):
                ema_param.copy_(
                    self.ema_decay * ema_param + (1.0 - self.ema_decay) * param
                )

        return loss.item()

    def test_step(self, images, loss_fn):
        """
        Validation step – no optimizer/EMA update.
        """
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)

        diffusion_times = torch.rand(
            (images.size(0), 1, 1, 1), device=images.device
        )
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        with torch.no_grad():
            pred_noises, _ = self.denoise(
                noisy_images, noise_rates, signal_rates, training=False
            )
            loss = loss_fn(pred_noises, noises)

        return loss.item()

# ===================== CIFAR-10 Energy-Based Model =====================

class CIFAREnergyModel(nn.Module):
    """
    Simple CNN that outputs a scalar energy for each image.
    Input: (B,3,32,32)
    Output: (B,1)
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2),      # 16x16

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2),      # 8x8

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),  # (B,256,1,1)
        )
        self.head = nn.Linear(256, 1)

    def forward(self, x):
        h = self.net(x)
        h = h.view(h.size(0), -1)      # (B,256)
        energy = self.head(h)          # (B,1)
        return energy

# ---- 5. Factory Function ----
def get_model(model_name):
    """
    Return the appropriate model based on name: 'FCNN', 'CNN', 'EnhancedCNN', 'VAE'.
    """
    if model_name == "FCNN":
        model = FCNN()
    elif model_name == "CNN":
        model = CNN()
    elif model_name == "EnhancedCNN":
        model = EnhancedCNN()
    elif model_name == "VAE":
        model = VAE()
    elif model_name == "GAN":
        generator = GANGenerator28()
        discriminator = GANDiscriminator28()
        return generator, discriminator
    elif model_name == "Diffusion":
        # For this assignment we use MNIST (1x28x28) as in the GAN module.
        unet = UNet(image_size=32, num_channels=3, embedding_dim=32)
        diffusion_model = DiffusionModel(unet, schedule_fn=offset_cosine_diffusion_schedule)
        model = diffusion_model
    elif model_name == "EBM":
        model = CIFAREnergyModel()
    else:
        raise ValueError(
            f"Unknown model_name '{model_name}'. Choose from: FCNN, CNN, EnhancedCNN, VAE, GAN, Diffusion, EBM."
        )
    return model
