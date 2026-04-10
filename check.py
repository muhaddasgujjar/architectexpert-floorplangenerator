import pickle

# Point this to just ONE of the downloaded .pkl files
file_path = "80786.pkl" 

with open(file_path, 'rb') as f:
    floorplan_data = pickle.load(f)

print(f"Data type: {type(floorplan_data)}")

# Since it's a single floor plan, it is likely a dictionary. Let's inspect its keys.
if isinstance(floorplan_data, dict):
    print("\nContents of this floor plan:")
    for key, value in floorplan_data.items():
        print(f"- {key}: {type(value)}")
        # If the value is a tensor or numpy array, print its shape
        if hasattr(value, 'shape'): 
            print(f"  Shape: {value.shape}")
else:
    print(floorplan_data)