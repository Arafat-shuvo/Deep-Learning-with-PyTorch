"""
04. Scalar, Vector and Matrix

Concept:
    Scalar : 0-D tensor, a single number
    Vector : 1-D tensor, a list of numbers
    Matrix : 2-D tensor, rows and columns
    Tensor : n-D (n >= 3), e.g. a batch of images
"""
# বাংলা ব্যাখ্যা:
#   Scalar = ০-D tensor (একটা সংখ্যা), Vector = 1-D (সংখ্যার তালিকা),
#   Matrix = 2-D (row ও column), Tensor = 3-D বা তার বেশি (যেমন ছবির batch)।

import torch

# ---------- Scalar ----------
scalar = torch.tensor(7)
print('Scalar :', scalar, '| ndim =', scalar.ndim, '| shape =', scalar.shape)   # ndim = 0, shape খালি
print('Python value:', scalar.item())      # .item() দিয়ে সাধারণ Python সংখ্যা

# ---------- Vector ----------
vector = torch.tensor([1.0, 2.0, 3.0])
print('\nVector :', vector, '| ndim =', vector.ndim, '| shape =', vector.shape)   # ndim = 1, shape (3,)
print('First element:', vector[0])
print('Dot product with itself:', torch.dot(vector, vector))   # 1 + 4 + 9 = 14
                                                               # dot product = প্রতিটা জোড়ার গুণফলের যোগ
print('Length (L2 norm):', torch.linalg.norm(vector))          # vector-এর দৈর্ঘ্য = √14

# ---------- Matrix ----------
matrix = torch.tensor([[1.0, 2.0],
                       [3.0, 4.0]])
print('\nMatrix :\n', matrix, '\nndim =', matrix.ndim, '| shape =', matrix.shape)
print('Element [1, 0]:', matrix[1, 0])             # দ্বিতীয় row, প্রথম column = 3
print('Transpose:\n', matrix.T)                      # transpose: row ↔ column
print('Determinant:', torch.linalg.det(matrix))                # 1*4 - 2*3 = -2
print('Inverse:\n', torch.linalg.inv(matrix))       # inverse matrix

# ---------- 3-D tensor ----------
# বাংলা: ২টা (2x2) matrix-এর স্তূপ = shape (2, 2, 2)
tensor3d = torch.tensor([[[1, 2], [3, 4]],
                         [[5, 6], [7, 8]]])
print('\n3-D tensor shape:', tensor3d.shape, '| ndim =', tensor3d.ndim)  # (2, 2, 2)

# ---------- Summary ----------
# বাংলা: চারটার ndim ও shape একসাথে দেখানো (:<9 মানে নামটা বাম-সারিবদ্ধ, ৯ ঘর জায়গা)
for name, obj in [('scalar', scalar), ('vector', vector), ('matrix', matrix), ('tensor3d', tensor3d)]:
    print(f'{name:<9} ndim={obj.ndim} shape={tuple(obj.shape)}')
