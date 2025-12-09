import os
from rembg import remove
from PIL import Image

input_folder = 'assets/frames'
output_folder = 'assets/frames_nobg'
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.endswith(".png"):
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        with open(input_path, 'rb') as i:
            input_data = i.read()
            output_data = remove(input_data)

        with open(output_path, 'wb') as o:
            o.write(output_data)

print("✅ All backgrounds removed!")
