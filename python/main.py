from numx.core import Array, f32, b8, i32, from_numpy, full, zeros, ones
from numx.random import normal, randint, uniform, randbool
from numx.nn import Linear, cross_entropy_loss
from numx.optim import GradientDescent
from numx.profiler import enable_memory_profile, save_memory_profile
from mnist import MnistModel, load_mnist, test_mnist, train_mnist, plot_train_and_validation_losses
import numpy as np
import torch
import time
from tqdm import tqdm
import mlx.core as mx
import matplotlib.pyplot as plt


def run_random():
    a = randbool([2, 3, 4])
    print(a)
    b = randint([10000], low=10, high=100)
    plt.hist(b.numpy().flatten(), bins=90, edgecolor="black")
    plt.title("Histogram of Data")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.show()


def run_gevv():
    np_a1 = np.random.randn(*[4]).astype(np.float32)
    np_a2 = np.random.randn(*[4]).astype(np.float32)
    nx_a1 = from_numpy(np_a1)
    nx_a2 = from_numpy(np_a2)
    nx_a3 = nx_a1 @ nx_a2
    np_a3 = np_a1 @ np_a2
    print(nx_a3)
    print(np_a3)


def run_train_mnist():
    train_loader, validation_loader, test_loader = load_mnist()
    model = MnistModel()
    loss_fn = cross_entropy_loss
    optimizer = GradientDescent(lr=1e-3)
    start_time = time.perf_counter()
    train_losses, validation_losses = train_mnist(train_loader, validation_loader, model, loss_fn, optimizer)
    end_time = time.perf_counter()
    print(f"Training time taken: {end_time - start_time:0.4f} seconds")
    test_loss, test_accuracy = test_mnist(test_loader, model, loss_fn)
    print(f"Test loss: {test_loss}")
    print(f"Test accuracy: {test_accuracy}")
    plot_train_and_validation_losses(train_losses, validation_losses)


def benchmark():
    size = 1024
    num_run = 1
    torch_time = 0
    mlx_time = 0

    print(
        f"Matrix Multiplication Comparison. Size: [{size},{size}]x[{size},{size}]. Take the sum of {num_run} trials.\n"
    )

    # PyTorch
    a = torch.randn(size, size).to("mps")
    b = torch.randn(size, size).to("mps")
    # # Warmup
    # for i in range(5):
    #     b = torch.matmul(a, b)
    # torch.mps.synchronize()
    start_time = time.time()
    for i in range(num_run):
        b = torch.matmul(a, b)
    torch.mps.synchronize()
    end_time = time.time()
    torch_time = end_time - start_time
    print(f"PyTorch GPU Time: {torch_time:.9f} seconds")

    # mlx
    a = mx.random.normal(shape=(size, size))
    b = mx.random.normal(shape=(size, size))
    # mx.eval(a, b)
    with mx.stream(mx.gpu):
        # # Warmup
        # for i in range(5):
        #     b = mx.matmul(a, b)
        # mx.eval(b)
        start_time = time.time()
        for i in range(num_run):
            b = mx.matmul(a, b)
        mx.eval(b)
        end_time = time.time()
        mlx_time = end_time - start_time
    print(f"    mlx GPU Time: {mlx_time:.9f} seconds")

    # numx
    a = normal([size, size])
    b = normal([size, size])
    # # Warmup
    # c = a + b
    # c.eval()
    start_time = time.time()
    for i in range(num_run):
        b = a @ b
    b.eval()
    end_time = time.time()
    nx_time = end_time - start_time
    print(f"    numx GPU Time: {nx_time:.9f} seconds")


if __name__ == "__main__":
    enable_memory_profile()
    # run_train_mnist()
    # run_random()
    # run_gevv()
    benchmark()
    save_memory_profile("memory_profile.json")
