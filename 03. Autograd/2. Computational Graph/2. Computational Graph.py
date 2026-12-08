"""
02. Computational Graph

Concept:
    PyTorch records every operation on tensors that require gradients as a graph.
    - Leaf nodes  : tensors created by you (inputs, weights)
    - Other nodes : results of operations, each with a grad_fn
    backward() walks this graph from the output back to the leaves.
    The graph is dynamic: it is rebuilt on every forward pass.
"""
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

c = a * b          # c = 6
d = c + a          # d = 8
e = d ** 2         # e = 64

# ---------- Inspect the graph ----------
print('a.is_leaf:', a.is_leaf, '| c.is_leaf:', c.is_leaf)
print('c.grad_fn:', c.grad_fn)
print('d.grad_fn:', d.grad_fn)
print('e.grad_fn:', e.grad_fn)
print('e.grad_fn.next_functions:', e.grad_fn.next_functions)

# ---------- Backward through the graph ----------
# Intermediate (non-leaf) gradients are not kept unless we ask for them.
c.retain_grad()
d.retain_grad()
e.backward()

print('\nde/dd =', d.grad.item(), '(2d = 16)')
print('de/dc =', c.grad.item(), '(16)')
print('de/da =', a.grad.item(), '(16 * (b + 1) = 64)')
print('de/db =', b.grad.item(), '(16 * a = 32)')

# ---------- The graph is freed after backward ----------
u = a * b
u.backward()
try:
    u.backward()
except RuntimeError as err:
    print('\nSecond backward failed: the graph was already freed.')

v = a * b
v.backward(retain_graph=True)     # keep the graph alive
v.backward()                      # works now
print('retain_graph=True allows a second backward pass.')

# ---------- Dynamic graph: Python control flow is allowed ----------
x = torch.tensor(1.5, requires_grad=True)
y = x
while y.item() < 10:              # the number of steps depends on the value
    y = y * 2
y.backward()
print('\ny =', y.item(), '| dy/dx =', x.grad.item(), '(3 doublings -> 2^3 = 8)')
