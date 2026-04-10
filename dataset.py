import os
import pickle
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class ArchitectXpertDataset(Dataset):
    def __init__(self, folder_path):
        """
        folder_path: The path to the folder containing all the .pkl files (e.g., the 'train' folder)
        """
        self.folder_path = folder_path
        # Get a list of all .pkl files in the folder
        self.file_names = [f for f in os.listdir(folder_path) if f.endswith('.pkl')]
        print(f"Dataset initialized with {len(self.file_names)} floor plans.")

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        # 1. Load the specific pickle file
        file_path = os.path.join(self.folder_path, self.file_names[idx])
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            
        masks = data[:4] # The 4 arrays we visualized earlier

        # 2. X (The Input): Channel 1 (Boundary)
        # We add a channel dimension so shape becomes (1, 256, 256)
        # We divide by 255.0 to normalize the data for the neural network
        x = np.expand_dims(masks[0], axis=0).astype(np.float32) / 255.0

        # 3. Y (The Targets): Channels 2, 3, and 4 (Ext Walls, Int Walls, Doors)
        # We stack them together so shape becomes (3, 256, 256)
        y = np.stack([masks[1], masks[2], masks[3]], axis=0).astype(np.float32) / 255.0

        # 4. Convert numpy arrays to PyTorch Tensors
        return torch.tensor(x), torch.tensor(y)

# --- TEST THE DATALOADER LOCALLY ---
if __name__ == "__main__":
    # IMPORTANT: Change this path to point to the actual folder containing your .pkl files
    # For testing, you can put just 5 or 10 .pkl files in a folder named 'sample_data'
    TRAIN_FOLDER = "sample_data" 
    
    # Create the dataset
    dataset = ArchitectXpertDataset(folder_path=TRAIN_FOLDER)
    
    # Create the DataLoader (batches of 4 houses at a time)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Fetch one batch to verify
    for batch_x, batch_y in dataloader:
        print("\n--- Batch Successfully Loaded ---")
        print(f"Input X shape (Batch Size, Channels, Height, Width): {batch_x.shape}")
        print(f"Target Y shape (Batch Size, Channels, Height, Width): {batch_y.shape}")
        break # Just test the first batch and stop