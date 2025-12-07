import torch
import base64
import io
from PIL import Image
from helper_lib.model import get_model
from helper_lib.generator import generate_samples

device = "cuda" if torch.cuda.is_available() else "cpu"

ebm_model = get_model("EBM").to(device)
ebm_model.load_state_dict(torch.load("saved_models/ebm_cifar10.pth", map_location=device))
ebm_model.eval()

def ebm_generate_base64(num: int = 16, steps: int = 60):
    samples = generate_samples(
        ebm_model,
        device=device,
        num_samples=num,
        diffusion_steps=steps,   # we treat this as #Langevin steps
        model_type="EBM"
    )

    # convert to PIL
    grid = (samples * 255).byte()
    grid = grid.permute(0, 2, 3, 1)[0].numpy()
    pil_img = Image.fromarray(grid)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_bytes = buf.getvalue()
    return base64.b64encode(img_bytes).decode()
