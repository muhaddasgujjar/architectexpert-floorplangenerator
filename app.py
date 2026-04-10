import torch
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Import the pieces we already built
from model import UNet
from renderer import generate_blueprint_image

app = FastAPI(title="ArchitectXpert Floorplan Generator")

# --- 1. LOAD THE TRAINED BRAIN INTO MEMORY ---
print("Loading U-Net model...")
device = torch.device("cpu") # Using CPU for local laptop inference
model = UNet()
model.load_state_dict(torch.load("architectxpert_unet.pth", map_location=device))
model.eval() # CRITICAL: Sets the model to "prediction" mode, not "training" mode
print("Model loaded successfully.")

# --- 2. DEFINE THE API INPUT FORMAT ---
class GenerateRequest(BaseModel):
    width_ft: float
    height_ft: float

def create_boundary_mask(width_ft, height_ft):
    """Converts real-world feet into a 256x256 pixel boundary mask (Channel 1)"""
    mask = np.zeros((256, 256), dtype=np.uint8)
    
    # Scale: Let's assume the max plot size ArchitectXpert handles is 100x100 feet
    # 100 feet = 200 pixels (leaving a nice margin around the edges)
    pixels_per_foot = 2.0 
    
    pixel_w = int(width_ft * pixels_per_foot)
    pixel_h = int(height_ft * pixels_per_foot)
    
    # Center the house on the 256x256 canvas
    start_x = (256 - pixel_w) // 2
    start_y = (256 - pixel_h) // 2
    
    # Draw the solid white boundary block
    mask[start_y:start_y+pixel_h, start_x:start_x+pixel_w] = 255
    return mask

# --- 3. THE API ENDPOINT ---
@app.post("/api/tools/generate-floorplan")
def generate_floorplan(request: GenerateRequest):
    try:
        # Step A: Create the Input (Channel 1) from user dimensions
        boundary_np = create_boundary_mask(request.width_ft, request.height_ft)
        
        # Format for PyTorch: (Batch=1, Channel=1, H=256, W=256) and normalize
        x_tensor = torch.tensor(np.expand_dims(boundary_np, axis=(0, 1)), dtype=torch.float32) / 255.0
        x_tensor = x_tensor.to(device)
        
        # Step B: Run the Neural Network (Inference)
        with torch.no_grad(): # Don't track gradients (saves memory & runs faster)
            raw_predictions = model(x_tensor)
            
            # We used BCEWithLogitsLoss in training. 
            # So we must use Sigmoid now to squash values between 0.0 and 1.0
            probabilities = torch.sigmoid(raw_predictions)
            
            # Thresholding: If probability > 50%, it's a wall/door. Otherwise, empty space.
            binary_predictions = (probabilities > 0.5).float()
        
        # Step C: Extract the 3 output channels (Ext Walls, Int Walls, Doors)
        predicted_arrays = binary_predictions[0].cpu().numpy() * 255
        ext_walls = predicted_arrays[0].astype(np.uint8)
        int_walls = predicted_arrays[1].astype(np.uint8)
        doors = predicted_arrays[2].astype(np.uint8)
        
        # Step D: Render the final image for the React Frontend
        masks_for_renderer = [boundary_np, ext_walls, int_walls, doors]
        base64_image = generate_blueprint_image(masks_for_renderer)
        
        return {
            "status": "success",
            "message": "AI generation complete.",
            "image_data": base64_image
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Runs the server on Port 8001 (changed from 8000 due to port conflicts)
    uvicorn.run(app, host="0.0.0.0", port=8001)