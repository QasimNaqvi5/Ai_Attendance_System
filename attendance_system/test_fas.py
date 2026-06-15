import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("models/MiniFASNetV2.onnx", providers=["CPUExecutionProvider"])
inp_name = session.get_inputs()[0].name
out_name = session.get_outputs()[0].name

print("Input shape:", session.get_inputs()[0].shape)
print("Output shape:", session.get_outputs()[0].shape)

# Run with dummy input
blob = np.random.randn(1, 3, 112, 112).astype(np.float32)
logits = session.run([out_name], {inp_name: blob})[0]
print("Logits output:", logits)
print("Sum of output:", np.sum(logits))

# Let's apply softmax
def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

print("Softmax output:", softmax(logits))
