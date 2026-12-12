import numpy as np
import torch

#1. Create a one-dimensional tensor containing 2, 4, 6, 8.
data = np.array([2, 4, 6, 8])
res1 = torch.from_numpy(data)
print(res1)

#2. Create an integer tensor of zeros with shape (3, 4).
#shape is a tuple which contains the dimensions of the tensor
shape = (3,4)
res2 = torch.randint(0, 10,shape)
print(res2)

#3. Create a floating-point tensor of ones with shape (2, 3).
shape = (2, 3)
res3 = torch.ones(shape)
print(res3)

#4. Create a tensor containing the integers 0 through 9 without typing each value.
res4 = torch.arange(0,9)
print(res4)

#5. Create a tensor of five evenly spaced values from 0 to 1, including both endpoints.
res5 = torch.linspace(0, 1,5)
print(res5)

#6. Set a random seed, then create a (2, 3) tensor of random values. Run the code twice. Do you get the same values?
torch.manual_seed(42)
shape = (2, 3)
res6 = torch.rand(shape)
print(res6)

#7. Create a tensor from [[1, 2], [3, 4], [5, 6]]. Print its shape, number of dimensions, number of elements, and data type.
data = [[1, 2], [3, 4], [5, 6]]
data1 = torch.tensor(data)
print(data1.shape)
print("No of dimensions : ",data1.ndim)
print("No of elements : ",data1.numel())
print(data1.dtype)