import pickle
import matplotlib.pyplot as plt

# Load the same file
file_path = "80786.pkl"
with open(file_path, 'rb') as f:
    data = pickle.load(f)

# Extract the 4 arrays
arrays = data[:4]

# Set up a 1x4 grid of images
fig, axes = plt.subplots(1, 4, figsize=(15, 5))
titles = ["Channel 1 (Boundary?)", "Channel 2 (Walls?)", "Channel 3 (Rooms?)", "Channel 4 (Doors?)"]

for i, ax in enumerate(axes):
    # Display the numpy array as a grayscale image
    ax.imshow(arrays[i], cmap='gray')
    ax.set_title(titles[i])
    ax.axis('off')

plt.tight_layout()
plt.show()