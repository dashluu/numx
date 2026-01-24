from numx.core import Array, f32, b8, i32, from_numpy, full, zeros, ones
from numx.random import normal, randint, uniform, randbool
from numx.nn import Linear, cross_entropy_loss
from numx.optim import SGD
from numx.profiler import enable_memory_profile, save_memory_profile
from mnist import MnistModel, load_mnist, test_mnist, train_mnist, plot_train_and_validation_losses
import numpy as np
import torch
import time
import timeit
from tqdm import tqdm
import mlx.core as mx
import matplotlib.pyplot as plt


def run_basic():
    a = ones([2, 3, 4])
    b = zeros([1, 3, 1])
    c = a + b
    print(c)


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
    optimizer = SGD(lr=1e-3, momentum=0.9, nesterov=True)
    start_time = time.perf_counter()
    train_losses, validation_losses = train_mnist(train_loader, validation_loader, model, loss_fn, optimizer)
    end_time = time.perf_counter()
    print(f"Training time taken: {end_time - start_time:0.4f} seconds")
    test_loss, test_accuracy = test_mnist(test_loader, model, loss_fn)
    print(f"Test loss: {test_loss}")
    print(f"Test accuracy: {test_accuracy}")
    plot_train_and_validation_losses(train_losses, validation_losses)


def time_pytorch_matmul(a: torch.Tensor, b: torch.Tensor, num_run: int):
    for _ in range(num_run):
        b = torch.matmul(a, b)
    torch.mps.synchronize()


def time_mlx_matmul(a: mx.array, b: mx.array, num_run: int):
    with mx.stream(mx.gpu):
        for _ in range(num_run):
            b = mx.matmul(a, b)
        mx.eval(b)


def time_numx_matmul(a: Array, b: Array, num_run: int):
    for _ in range(num_run):
        b = a @ b
    b.eval()


def benchmark_matmul(size: int, num_run: int):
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
    total_time = timeit.timeit(lambda: time_pytorch_matmul(a, b, num_run), number=num_run)
    avg_time = total_time / num_run
    print(f"PyTorch GPU Time: {avg_time:.4f} seconds")

    # mlx
    a = mx.random.normal(shape=(size, size))
    b = mx.random.normal(shape=(size, size))
    # mx.eval(a, b)
    total_time = timeit.timeit(lambda: time_mlx_matmul(a, b, num_run), number=num_run)
    avg_time = total_time / num_run
    print(f"    mlx GPU Time: {avg_time:.4f} seconds")

    # numx
    a = normal([size, size])
    b = normal([size, size])
    total_time = timeit.timeit(lambda: time_numx_matmul(a, b, num_run), number=num_run)
    avg_time = total_time / num_run
    print(f"   numx GPU Time: {avg_time:.4f} seconds")


if __name__ == "__main__":
    enable_memory_profile()
    run_train_mnist()
    # run_random()
    # run_gevv()
    # benchmark_matmul(256, 5)
    # save_memory_profile("memory_profile.json")
