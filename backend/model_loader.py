from backend.model import PneumoniaCNN
import torch

def load_model():
    model = PneumoniaCNN()
    model.eval()  # IMPORTANT
    return model
