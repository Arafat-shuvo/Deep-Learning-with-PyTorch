"""
04. Scalar, Vector and Matrix

Concept:
    Scalar : 0-D tensor, a single number
    Vector : 1-D tensor, a list of numbers
    Matrix : 2-D tensor, rows and columns
    Tensor : n-D (n >= 3), e.g. a batch of images
"""
import torch

# ---------- Scalar ----------
scalar = torch.tensor(7)
print('Scalar :', scalar, '| ndim =', scalar.ndim, '| shape =', scalar.shape)
print('Python value:', scalar.item())

# ---------- Vector ----------
vector = torch.tensor([1.0, 2.0, 3.0])
print('\nVector :', vector, '| ndim =', vector.ndim, '| shape =', vector.shape)
print('First element:', vector[0])
print('Dot product with itself:', torch.dot(vector, vector))   # 1 + 4 + 9 = 14
print('Length (L2 norm):', torch.linalg.norm(vector))

# ---------- Matrix ----------
matrix = torch.tensor([[1.0, 2.0],
                       [3.0, 4.0]])
print('\nMatrix :\n', matrix, '\nndim =', matrix.ndim, '| shape =', matrix.shape)
print('Element [1, 0]:', matrix[1, 0])
print('Transpose:\n', matrix.T)
print('Determinant:', torch.linalg.det(matrix))                # 1*4 - 2*3 = -2
print('Inverse:\n', torch.linalg.inv(matrix))

# ---------- 3-D tensor ----------
tensor3d = torch.tensor([[[1, 2], [3, 4]],
                         [[5, 6], [7, 8]]])
print('\n3-D tensor shape:', tensor3d.shape, '| ndim =', tensor3d.ndim)  # (2, 2, 2)

# ---------- Summary ----------
for name, obj in [('scalar', scalar), ('vector', vector), ('matrix', matrix), ('tensor3d', tensor3d)]:
    print(f'{name:<9} ndim={obj.ndim} shape={tuple(obj.shape)}')
