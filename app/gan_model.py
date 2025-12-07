import io, base64, torch
from PIL import Image
from torchvision.utils import make_grid
from helper_lib.model import GANGenerator28

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NZ = 100
MODEL_PATH = "saved_models/gan_generator_mnist.pth"


G = GANGenerator28(nz=NZ).to(DEVICE)
G.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
G.eval()

@torch.no_grad()
def sample_grid_tensor(num=32, nrow=8):
    z = torch.randn(num, NZ, device=DEVICE)
    imgs = G(z).cpu()
    imgs = (imgs + 1) / 2  # [-1,1] -> [0,1]
    grid = make_grid(imgs, nrow=nrow, padding=2)  # (C,H,W)
    return grid

@torch.no_grad()
def sample_png_base64(num=32, nrow=8):
    grid = sample_grid_tensor(num=num, nrow=nrow).permute(1, 2, 0).numpy()  # (H,W,C)
    grid = (grid * 255).clip(0, 255).astype("uint8")
    img = Image.fromarray(grid.squeeze(), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

@torch.no_grad()
def sample_png_bytes(num=32, nrow=8):
    grid = sample_grid_tensor(num=num, nrow=nrow).permute(1, 2, 0).numpy()
    grid = (grid * 255).clip(0, 255).astype("uint8")
    img = Image.fromarray(grid.squeeze(), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
