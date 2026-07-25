import os
from feature_extraction import extract_features
from similarity import find_top_k

# dataset folder path


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "dataset")

# read all images automatically
dataset = []
for file in os.listdir(dataset_path):
    if file.endswith(".jpg") or file.endswith(".png"):
        dataset.append(os.path.join(dataset_path, file))

# extract dataset features
dataset_features = []
for img in dataset:
    features = extract_features(img)
    dataset_features.append(features)

# query image
query_path = "query.jpg"
query_features = extract_features(query_path)

# find similar image
top_indices, similarities = find_top_k(
    query_features,
    dataset_features,
    k=3
)

print("\nTop 3 Similar Images:\n")

for rank, idx in enumerate(top_indices, start=1):

    print(
        f"{rank}. {dataset[idx]}"
        f" (Score: {similarities[idx]:.4f})"
    )
print("Similarity scores:", similarities)
from PIL import Image
import matplotlib.pyplot as plt

# Open query image
query_img = Image.open("query.jpg")

# Open best matching image
result_img = Image.open(dataset[top_indices[0]])

# Create window
plt.figure(figsize=(8,4))

# Show query image
plt.subplot(1,2,1)
plt.imshow(query_img)
plt.title("Query Image")
plt.axis("off")

# Show similar image
plt.subplot(1,2,2)
plt.imshow(result_img)
plt.title("Most Similar")
plt.axis("off")

# Display window
plt.show()