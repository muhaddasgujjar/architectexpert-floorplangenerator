import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ArchitectXpertDataset
from model import UNet

def train_model():
    # 1. Setup device (Use GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 2. Load Dataset
    train_dataset = ArchitectXpertDataset(folder_path="train")
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

    # 3. Initialize Model, Loss Function, and Optimizer
    model = UNet().to(device)
    
    # We use BCEWithLogitsLoss because we are predicting binary pixels (Is this a wall? Yes/No)
    criterion = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. The Training Loop (Just 5 epochs for testing)
    epochs = 5
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # Move data to the same device as the model
            inputs = inputs.to(device)
            targets = targets.to(device)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass: predict the walls
            outputs = model(inputs)

            # Calculate the error
            loss = criterion(outputs, targets)

            # Backward pass: learn from the error
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            if (batch_idx + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] | Batch [{batch_idx+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")
            
            # Save checkpoint every 2000 batches to prevent progress loss
            if (batch_idx + 1) % 2000 == 0:
                torch.save(model.state_dict(), "architectxpert_unet.pth")
                print(f"--> Saved checkpoint at batch {batch_idx+1}.")

    # 5. Save the trained "brain" to use in your Express/Node microservice later
    torch.save(model.state_dict(), "architectxpert_unet.pth")
    print("\nTraining complete! Model saved to architectxpert_unet.pth")

if __name__ == "__main__":
    train_model()