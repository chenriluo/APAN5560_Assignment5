import torch
import base64
import io
from PIL import Image
from helper_lib.model import get_model
from helper_lib.generator import generate_samples

# load trained diffusion model
# saved at: saved_models/diffusion_cifar10.pth
device = "cuda" if torch.cuda.is_available() else "cpu"

diffusion_model = get_model("Diffusion").to(device)
diffusion_model.load_state_dict(torch.load("saved_models/diffusion_cifar10.pth", map_location=device))
diffusion_model.eval()

def diffusion_generate_base64(num: int = 16, diffusion_steps: int = 100):
    samples = generate_samples(
        diffusion_model,
        device=device,
        num_samples=num,
        diffusion_steps=diffusion_steps,
        model_type="Diffusion"
    )

    # convert to PIL grid
    grid = (samples * 255).byte()
    grid = grid.permute(0, 2, 3, 1)[0].numpy()  # single image, HWC
    pil_img = Image.fromarray(grid)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_bytes = buf.getvalue()
    return base64.b64encode(img_bytes).decode()
