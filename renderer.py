import numpy as np
import cv2
import base64

def generate_blueprint_image(predicted_masks):
    """
    Takes the 4 predicted channels and converts them into a professional 2D floor plan.
    predicted_masks: list of 4 numpy arrays of shape (256, 256)
    """
    boundary, ext_walls, int_walls, doors = predicted_masks

    # 1. Create a blank white canvas (256x256x3 for RGB)
    canvas = np.ones((256, 256, 3), dtype=np.uint8) * 255

    # 2. Add the Plot Boundary (Light Grey)
    # Using > 0 to catch any pixel that isn't empty black space
    canvas[boundary > 0] = [245, 245, 245] 

    # 3. Add Internal and External Walls (Black)
    canvas[ext_walls > 0] = [0, 0, 0]
    canvas[int_walls > 0] = [0, 0, 0]

    # 4. Add Doors and Windows (Tailwind Blue-500)
    # Note: OpenCV uses BGR format, not RGB. So [Red, Green, Blue] becomes [Blue, Green, Red]
    canvas[doors > 0] = [246, 130, 59] # BGR for #3B82F6

    # 5. Upscale the image for the frontend (from 256x256 to 1024x1024)
    # INTER_NEAREST keeps the lines sharp like a blueprint, rather than blurry
    high_res_canvas = cv2.resize(canvas, (1024, 1024), interpolation=cv2.INTER_NEAREST)

    # 6. Convert to Base64 to send via your Express API
    _, buffer = cv2.imencode('.png', high_res_canvas)
    base64_image = base64.b64encode(buffer).decode('utf-8')

    return f"data:image/png;base64,{base64_image}"

# --- TEST IT LOCALLY ON YOUR LAPTOP ---
if __name__ == "__main__":
    import pickle
    
    # Load that same test file
    with open("80786.pkl", 'rb') as f:
        data = pickle.load(f)
    
    masks = data[:4] # Grab the 4 arrays
    
    # Render it
    base64_result = generate_blueprint_image(masks)
    print("Success! Image generated.")
    
    # Optional: Pop it open on your screen to verify it looks good
    # cv2.imshow("ArchitectXpert Output", cv2.imread(...) if you saved it to disk)
    # Or just save it to look at it:
    # cv2.imwrite("test_output.png", cv2.resize(...))