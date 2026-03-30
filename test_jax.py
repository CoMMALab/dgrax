import jax

if __name__ == "__main__":
    print("Jax:", jax.__version__)

    gpu_check = jax.default_backend() == "gpu" and jax.local_device_count()
    if gpu_check:
        print("GPU check passed!")
    else:
        print("GPU check failed!")
