from PIL import Image
import numpy as np

def extract_features(image_path):
    print("Opening:", image_path)

    img = Image.open(image_path)
    img = img.resize((100, 100))

    return np.array(img).flatten()