import sys
import traceback

print("Python executable:", sys.executable)
print("Python version:", sys.version)

try:
    print("Importing numpy...")
    import numpy as np
    print("numpy version:", np.__version__)
except Exception as e:
    print("Numpy import failed!")
    traceback.print_exc()

try:
    print("Importing cv2...")
    import cv2
    print("cv2 version:", cv2.__version__)
except Exception as e:
    print("cv2 import failed!")
    traceback.print_exc()

try:
    print("Importing onnxruntime...")
    import onnxruntime as ort
    print("onnxruntime version:", ort.__version__)
except Exception as e:
    print("onnxruntime import failed!")
    traceback.print_exc()

try:
    print("Importing deepface...")
    from deepface import DeepFace
    print("deepface imported successfully")
except Exception as e:
    print("deepface import failed!")
    traceback.print_exc()
