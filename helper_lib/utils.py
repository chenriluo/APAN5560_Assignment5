import torch
import os

def save_model(model, path='model.pth'):
    """
    Save the trained model to disk.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"💾 Model saved to {path}")

def load_model(model, path='model.pth', device='cpu'):
    """
    Load model weights from disk.
    """
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"📂 Model loaded from {path}")
    return model
