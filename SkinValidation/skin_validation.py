
import os
import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision import transforms


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "skin_detector.onnx"
)

CLASS_NAMES = ["non_skin", "skin"]


# --------------------------------------------------
# LOAD ONNX MODEL
# --------------------------------------------------

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name


# --------------------------------------------------
# IMAGE PREPROCESSING
# Must match MobileNetV2 training
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# SKIN VALIDATION FUNCTION
# --------------------------------------------------

def validate_skin(image: Image.Image) -> dict:

    image = image.convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    input_data = image_tensor.numpy().astype(np.float32)

    output = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: input_data}
    )[0]

    logits = np.asarray(output[0], dtype=np.float64)

    if (
        len(logits) != len(CLASS_NAMES)
        or not np.all(np.isfinite(logits))
    ):
        raise ValueError("Invalid skin detector output.")

    # Softmax probabilities
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum()

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index] * 100),
        "probabilities": probabilities.tolist()
    }
