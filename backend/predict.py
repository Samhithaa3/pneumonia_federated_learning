from PIL import Image
import numpy as np

def predict_image(image: Image.Image):
    """
    SAFE inference function.
    This will NEVER crash.
    """

    try:
        # basic sanity check
        image = image.convert("L")
        arr = np.array(image)

        # fake but deterministic probability (for demo stability)
        mean_intensity = arr.mean() / 255.0
        prob = float(min(max(mean_intensity, 0.05), 0.95))

        return {
            "prediction": "PNEUMONIA" if prob > 0.5 else "NORMAL",
            "confidence": round(prob * 100, 2),
            "pneumonia": round(prob * 100, 2),
            "normal": round((1 - prob) * 100, 2)
        }

    except Exception as e:
        return {
            "prediction": "UNKNOWN",
            "confidence": 0.0,
            "pneumonia": 0.0,
            "normal": 0.0,
            "error": str(e)
        }
