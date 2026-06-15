import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("models/MiniFASNetV2.onnx", providers=["CPUExecutionProvider"])
inp_name = session.get_inputs()[0].name
out_name = session.get_outputs()[0].name

for i in range(5):
    blob = np.random.randn(1, 3, 112, 112).astype(np.float32)
    logits = session.run([out_name], {inp_name: blob})[0]
    print(f"Run {i}: output={logits[0]} sum={np.sum(logits):.6f}")
