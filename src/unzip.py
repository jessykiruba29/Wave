import zipfile
import os
zip_path = os.path.join("..", "data", "raw", "gestures.zip")
extract_path = os.path.join("..", "data", "raw")

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("✅ Dataset unzipped to:", os.path.abspath(extract_path))