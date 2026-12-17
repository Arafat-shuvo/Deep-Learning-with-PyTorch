"""
02. Computational Graph

Concept:
    PyTorch records every operation on tensors that require gradients as a graph.
    - Leaf nodes  : tensors created by you (inputs, weights)
    - Other nodes : results of operations, each with a grad_fn
    backward() walks this graph from the output back to the leaves.
    The graph is dynamic: it is rebuilt on every forward pass.
"""
# বাংলা ব্যাখ্যা:
#   requires_grad=True tensor-এর উপর যা যা অপারেশন হয় PyTorch সব একটা graph আকারে মনে রাখে।
#   - Leaf node: নিজে বানানো tensor (input, weight)
#   - অন্য node: অপারেশনের ফল, প্রতিটির grad_fn থাকে (কোন অপারেশনে তৈরি সেটা)
#   backward() আউটপুট থেকে পেছনে leaf পর্যন্ত এই graph ধরে হেঁটে gradient হিসাব করে।
#   Graph dynamic: প্রতিবার forward pass-এ নতুন করে তৈরি হয়।
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

c = a * b          # c = 6
d = c + a          # d = 8
e = d ** 2         # e = 64

# ---------- Inspect the graph ----------
# বাংলা: graph-এর ভেতরের খবর দেখা
print('a.is_leaf:', a.is_leaf, '| c.is_leaf:', c.is_leaf)     # a leaf, c leaf নয়
print('c.grad_fn:', c.grad_fn)                               # c যে অপারেশনে (গুণ) তৈরি
print('d.grad_fn:', d.grad_fn)                               # d (যোগ)
print('e.grad_fn:', e.grad_fn)                               # e (ঘাত)
print('e.grad_fn.next_functions:', e.grad_fn.next_functions) # পেছনের কোন অপারেশনগুলোর সাথে সংযুক্ত

# ---------- Backward through the graph ----------
# Intermediate (non-leaf) gradients are not kept unless we ask for them.
# বাংলা: মাঝের (non-leaf) tensor-এর gradient সাধারণত ফেলে দেওয়া হয়, retain_grad() দিলে রাখা হয়
c.retain_grad()
d.retain_grad()
e.backward()

print('\nde/dd =', d.grad.item(), '(2d = 16)')
print('de/dc =', c.grad.item(), '(16)')
print('de/da =', a.grad.item(), '(16 * (b + 1) = 64)')   # a দুই পথে আসে (c ও d), তাই সব পথের যোগ
print('de/db =', b.grad.item(), '(16 * a = 32)')

# ---------- The graph is freed after backward ----------
# বাংলা: backward() করার পর graph মেমরি থেকে মুছে যায়, তাই দ্বিতীয়বার চালালে error
u = a * b
u.backward()
try:
    u.backward()
except RuntimeError as err:
    print('\nSecond backward failed: the graph was already freed.')

v = a * b
v.backward(retain_graph=True)     # keep the graph alive
                                  # retain_graph=True দিলে graph রেখে দেয়
v.backward()                      # works now
                                  # এখন দ্বিতীয়বার চলবে
print('retain_graph=True allows a second backward pass.')

# ---------- Dynamic graph: Python control flow is allowed ----------
# বাংলা: Graph dynamic, তাই while/if-এর মতো Python control flow ব্যবহার করা যায়; ধাপ সংখ্যা মানের উপর নির্ভর করে
x = torch.tensor(1.5, requires_grad=True)
y = x
while y.item() < 10:              # the number of steps depends on the value
    y = y * 2                     # ১.৫ → ৩ → ৬ → ১২, ৩ বার দ্বিগুণ
y.backward()
print('\ny =', y.item(), '| dy/dx =', x.grad.item(), '(3 doublings -> 2^3 = 8)')
