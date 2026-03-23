from backend.model import PneumoniaCNN
import torch
import os

def load_model(model_path="backend/central_model.pth"):
    """
    Load the trained pneumonia detection model.
    
    Args:
        model_path: Path to the saved model weights
        
    Returns:
        Model in evaluation mode
    """
    model = PneumoniaCNN()
    
    # Try to load weights if available
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"✓ Model loaded from {model_path}")
        except Exception as e:
            print(f"⚠ Could not load weights: {e}. Using untrained model.")
    else:
        print(f"⚠ Model file not found at {model_path}. Using untrained model.")
    
    model.eval()
    return model
