"""
02. PyTorch vs TensorFlow

Concept:
    Both are deep learning frameworks. The main practical difference is how the
    computation graph is built.
    - PyTorch: dynamic graph (define-by-run). The graph is built while the code runs.
    - TensorFlow 2.x: eager mode by default, with tf.function to compile graphs.
"""
# বাংলা ব্যাখ্যা:
#   PyTorch ও TensorFlow দুটোই deep learning framework। প্রধান পার্থক্য হলো computation graph কীভাবে তৈরি হয়।
#   - PyTorch: dynamic graph (define-by-run), অর্থাৎ কোড চলার সময়ই graph বানানো হয়।
#     ফলে সাধারণ Python-এর if/for দিয়েই লজিক লেখা যায় ও debug করা সহজ।
#   - TensorFlow 2.x: ডিফল্টে eager mode, আর tf.function দিয়ে graph compile করা যায়।

import torch


# ---------- 1. PyTorch: dynamic graph with normal Python control flow ----------
# বাংলা: এখানে সাধারণ Python if ব্যবহার করা হয়েছে; x-এর মান অনুযায়ী আলাদা সূত্র চলে।
def f(x):
    if x > 2:
        return x ** 2        # x > 2 হলে x²
    return x ** 3            # না হলে x³


x = torch.tensor(3.0, requires_grad=True)   # requires_grad=True: PyTorch এই x-এর gradient হিসাব করবে
y = f(x)                                     # x=3 > 2, তাই y = 3² = 9
y.backward()                                 # backward(): dy/dx হিসাব করে x.grad-এ রাখে
print('PyTorch: y =', y.item(), '| dy/dx =', x.grad.item())  # y = 9.0, dy/dx = 6.0
                                                              # সূত্র: d(x²)/dx = 2x = 6

# ---------- 2. The same idea in TensorFlow (runs only if TensorFlow is installed) ----------
# বাংলা: TensorFlow ইনস্টল থাকলে তবেই এই অংশ চলবে, না থাকলে except-এ যাবে
try:
    import tensorflow as tf

    v = tf.Variable(3.0)
    with tf.GradientTape() as tape:      # GradientTape: ভেতরের অপারেশনগুলো রেকর্ড করে রাখে
        out = v ** 2
    print('TensorFlow: y =', out.numpy(), '| dy/dx =', tape.gradient(out, v).numpy())   # রেকর্ড থেকে gradient বের
except ImportError:
    print('TensorFlow is not installed, skipping the TensorFlow example.')

# ---------- 3. Quick comparison ----------
# বাংলা: দুটো framework-এর সংক্ষিপ্ত তুলনা-সারণি (প্রতিটা tuple = একটা সারি)
rows = [
    ('Graph style', 'Dynamic (define-by-run)', 'Eager + tf.function graphs'),
    ('Debugging', 'Plain Python debugger / print', 'Easier in eager mode'),
    ('Main use', 'Research, prototyping', 'Production, mobile, web'),
    ('Deployment', 'TorchScript, ONNX, TorchServe', 'TF Serving, TF Lite, TF.js'),
    ('High-level API', 'torch.nn, Lightning', 'Keras'),
]
fmt = '{:<16}{:<34}{:<30}'                       # তিনটা column-এর চওড়া (বাম-সারিবদ্ধ) ঠিক করা ফরম্যাট
print(fmt.format('Feature', 'PyTorch', 'TensorFlow'))
print('-' * 80)
for row in rows:
    print(fmt.format(*row))                      # *row দিয়ে tuple-এর তিনটা মান আলাদা করে দেওয়া
