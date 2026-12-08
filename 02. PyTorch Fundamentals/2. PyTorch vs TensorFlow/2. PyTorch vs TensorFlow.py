"""
02. PyTorch vs TensorFlow

Concept:
    Both are deep learning frameworks. The main practical difference is how the
    computation graph is built.
    - PyTorch: dynamic graph (define-by-run). The graph is built while the code runs.
    - TensorFlow 2.x: eager mode by default, with tf.function to compile graphs.
"""
import torch


# ---------- 1. PyTorch: dynamic graph with normal Python control flow ----------
def f(x):
    if x > 2:
        return x ** 2
    return x ** 3


x = torch.tensor(3.0, requires_grad=True)
y = f(x)
y.backward()
print('PyTorch: y =', y.item(), '| dy/dx =', x.grad.item())  # y = 9.0, dy/dx = 6.0

# ---------- 2. The same idea in TensorFlow (runs only if TensorFlow is installed) ----------
try:
    import tensorflow as tf

    v = tf.Variable(3.0)
    with tf.GradientTape() as tape:
        out = v ** 2
    print('TensorFlow: y =', out.numpy(), '| dy/dx =', tape.gradient(out, v).numpy())
except ImportError:
    print('TensorFlow is not installed, skipping the TensorFlow example.')

# ---------- 3. Quick comparison ----------
rows = [
    ('Graph style', 'Dynamic (define-by-run)', 'Eager + tf.function graphs'),
    ('Debugging', 'Plain Python debugger / print', 'Easier in eager mode'),
    ('Main use', 'Research, prototyping', 'Production, mobile, web'),
    ('Deployment', 'TorchScript, ONNX, TorchServe', 'TF Serving, TF Lite, TF.js'),
    ('High-level API', 'torch.nn, Lightning', 'Keras'),
]
fmt = '{:<16}{:<34}{:<30}'
print(fmt.format('Feature', 'PyTorch', 'TensorFlow'))
print('-' * 80)
for row in rows:
    print(fmt.format(*row))
