from typing import Union
from fastapi import FastAPI
from pydantic import BaseModel
from app.bigram_model import BigramModel
from PIL import Image
from fastapi import File, UploadFile
from fastapi.responses import Response
from app.cnn_model import predict_image
from app.gan_model import sample_png_base64, sample_png_bytes
from app.diffusion_model import diffusion_generate_base64
from app.ebm_model import ebm_generate_base64
import io
import base64
import torch
from torchvision.utils import make_grid
from helper_lib.model import get_model
from helper_lib.generator import generate_samples
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"


diffusion_model = get_model("Diffusion").to(device)
diffusion_model.load_state_dict(
    torch.load("saved_models/diffusion_cifar10.pth", map_location=device)
)
diffusion_model.eval()

diffusion_model.set_normalizer(
    mean=torch.tensor(0.0, device=device),
    std=torch.tensor(1.0, device=device),
)

ebm_model = get_model("EBM").to(device)
ebm_model.load_state_dict(
    torch.load("saved_models/ebm_cifar10.pth", map_location=device)
)
ebm_model.eval()


def tensor_to_base64_grid(images, nrow: int = 4) -> str:
    """
    images: (B,C,H,W), assumed in [0,1] for visualization
    """
    images = images.clamp(0, 1).cpu()
    grid = make_grid(images, nrow=nrow, padding=2)
    arr = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_bytes = buf.getvalue()
    return base64.b64encode(img_bytes).decode("utf-8")


app = FastAPI()

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
    It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]

bigram_model = BigramModel(corpus)

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

# ====== LLM Section（fine-tuned GPT-2 for QA） ======

from transformers import AutoTokenizer, AutoModelForCausalLM

LLM_MODEL_DIR = "dlwts/gpt2_qa_finetuned"

tokenizer_llm = AutoTokenizer.from_pretrained(LLM_MODEL_DIR)
model_llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL_DIR)
model_llm.to(device)
model_llm.eval()


@app.get("/")
def read_root():
    return {"Hello": "World", "services": ["bigram", "cnn", "gan"]}

@app.post("/generate")
def generate_text(req: TextGenerationRequest):
    text = bigram_model.generate_text(req.start_word, req.length)
    return {"generated_text": text}


# ---------------- LLM Text Generation (fine-tuned GPT-2) ----------------
@app.post("/generate_with_llm")
def generate_with_llm(req: TextGenerationRequest):
   
    question = req.start_word.strip()

    prompt = (
    f"{question}\nAnswer:"
    )

    inputs = tokenizer_llm(
        prompt,
        return_tensors="pt",
    ).to(device)

    output_ids = model_llm.generate(
        **inputs,
        max_new_tokens=req.length,
        do_sample=False,
        repetition_penalty=1.2,
        pad_token_id=tokenizer_llm.eos_token_id,
    )

    raw_answer = tokenizer_llm.decode(output_ids[0], skip_special_tokens=True)

    final_answer = (
        f"That is a great question. {raw_answer}. Let me know if you have any other questions."
    )

    return {"generated_text": final_answer}


# ---------------- CNN Section ----------------
@app.post("/cnn/predict")
async def predict_cnn(file: UploadFile = File(...)):
    """
    Upload an image and get CIFAR-10 class prediction.
    """
    image_bytes = await file.read()
    prediction = predict_image(image_bytes)
    return {"predicted_class": prediction}

# ---------------- GAN Section ----------------
@app.get("/gan/generate")
def gan_generate(num: int = 32, nrow: int = 8):
    b64 = sample_png_base64(num=num, nrow=nrow)
    return {"image_base64": b64}

@app.get("/gan/generate_png")
def gan_generate_png(num: int = 32, nrow: int = 8):
    png_bytes = sample_png_bytes(num=num, nrow=nrow)
    return Response(content=png_bytes, media_type="image/png")


# ---------------- Diffusion Section ----------------
@app.get("/diffusion/generate")
def diffusion_generate(num: int = 16, steps: int = 100, nrow: int = 4):
    with torch.no_grad():
        samples = generate_samples(
            diffusion_model,
            device=device,
            num_samples=num,
            diffusion_steps=steps,
            model_type="Diffusion",
        )
    b64 = tensor_to_base64_grid(samples, nrow=nrow)
    return {"image_base64": b64}


# ---------------- EBM Section ----------------
@app.get("/ebm/generate")
def ebm_generate(num: int = 16, steps: int = 50, nrow: int = 4):
    with torch.no_grad():
        samples = generate_samples(
            ebm_model,
            device=device,
            num_samples=num,
            diffusion_steps=steps,
            model_type="EBM",
        )
    b64 = tensor_to_base64_grid(samples, nrow=nrow)
    return {"image_base64": b64}
