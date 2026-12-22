import time
import numpy as np
import warp as wp
import os
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.colors import Normalize

wp.config.kernel_cache_dir = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), ".warp_cache"
)

@wp.kernel
def generate_lattice(lattice: wp.array2d(dtype=wp.int8), rng_seed: int):
    # Get this thread's 2-D coordinates within the lattice
    # wp.tid() returns (i, j) where i∈[0,LATTICE_SIZE), j∈[0,LATTICE_SIZE)
    i, j = wp.tid() # type: ignore

    # Initialize random number generator state for this specific thread
    # - rng_seed: Shared across all threads for reproducible simulations
    # - offset: Unique per thread to ensure independent random sequences
    # - Linear indexing: thread (i,j) gets offset = i*width + j
    thread_offset = i * lattice.shape[1] + j
    rng_state = wp.rand_init(rng_seed, thread_offset)

    # Generate random spin value: +1 or -1 with equal probability
    # wp.randf() produces uniform random float in [0.0, 1.0)
    # 50% probability for each spin direction
    random_value = wp.randf(rng_state, 0.0, 1.0)
    if random_value < 0.5:
        lattice[i, j] = wp.int8(1)  # Spin up
    else:
        lattice[i, j] = wp.int8(-1)  # Spin down

@wp.kernel
def combine_lattices(
    lattice_b: wp.array2d(dtype=wp.int8),
    lattice_w: wp.array2d(dtype=wp.int8),
    combined_lattice: wp.array2d(dtype=wp.int8),
):
    i, j = wp.tid() # type: ignore

    if i % 2 == 0:  # for even rows, white spins are at even indices and black spins are at odd indices
        combined_lattice[i, 2 * j] = lattice_w[i, j]
        combined_lattice[i, 2 * j + 1] = lattice_b[i, j]
    else:  # for odd rows, black spins are at even indices and white spins are at odd indices
        combined_lattice[i, 2 * j] = lattice_b[i, j]
        combined_lattice[i, 2 * j + 1] = lattice_w[i, j]

@wp.kernel
def update_lattice(
    beta: float,  # Inverse temperature parameter (β = 1/kT)
    rng_seed: int,  # Random seed for Monte Carlo sampling
    is_black: bool,  # True if updating black sublattice, False if updating white sublattice
    op_lattice: wp.array2d(dtype=wp.int8),  # Opposite color sublattice (N × N/2)
    lattice: wp.array2d(dtype=wp.int8),  # Current color sublattice being updated (N × N/2)
):

    # Get thread coordinates in the current sublattice
    i, j = wp.tid() # type: ignore

    lattice_size = lattice.shape[0]  # N (number of rows)
    num_sub_cols = lattice_size // 2  # N/2 (columns per sublattice)

    # Helper indices for horizontal neighbors (with periodic boundary conditions)
    sub_col_left_idx = (j - 1 + num_sub_cols) % num_sub_cols
    sub_col_right_idx = (j + 1) % num_sub_cols

    # Determine which column index to use for the "second" horizontal neighbor
    # op_lattice[i, j] is always the "first" horizontal neighbor due to checkerboard mapping

    # Here we are just codifying the checkerboard indexing logic discussed in the markdown cell above
    if is_black:
        # Current spin is B[i, j]
        # op_lattice is W
        if i % 2 == 0:  # row is even
            # B is at global (i, 2*j + 1)
            # Horizontal W neighbors are W[i, j] (global left)
            # and W[i, sub_col_right_idx] (global right)
            second_horizontal_neighbor_sub_col_idx = sub_col_right_idx
        else:  # row is odd
            # B is at global (i, 2*j)
            # Horizontal W neighbors are W[i, sub_col_left_idx] (global left)
            # and W[i, j] (global right)
            second_horizontal_neighbor_sub_col_idx = sub_col_left_idx
    else:
        # Current spin is W[i, j]
        # op_lattice is B
        if i % 2 == 0:  # row is even
            # W is at global (i, 2*j)
            # Horizontal B neighbors are B[i, sub_col_left_idx] (global left)
            # and B[i, j] (global right)
            second_horizontal_neighbor_sub_col_idx = sub_col_left_idx
        else:  # row is odd
            # W is at global (i, 2*j + 1)
            # Horizontal B neighbors are B[i, j] (global left)
            # and B[i, sub_col_right_idx] (global right)
            second_horizontal_neighbor_sub_col_idx = sub_col_right_idx

    nn_sum = (
        op_lattice[(i - 1 + lattice_size) % lattice_size, j]  # Top neighbor
        + op_lattice[(i + 1) % lattice_size, j]  # Bottom neighbor
        + op_lattice[i, j]  # First horizontal neighbor
        + op_lattice[
            i, second_horizontal_neighbor_sub_col_idx
        ]  # Second horizontal neighbor
    )

    spin_ij = lattice[i, j]  # Current spin value (+1 or -1)

    acceptance_ratio = wp.exp(-2.0 * beta * wp.float32(nn_sum) * wp.float32(spin_ij))

    rng_state = wp.rand_init(rng_seed, i * num_sub_cols + j)
    random_value = wp.randf(rng_state, 0.0, 1.0)

    if random_value < acceptance_ratio:
        lattice[i, j] = -spin_ij

def lattice_gen():
    # Define lattice dimensions - using 256x256 for demonstration
    LATTICE_SIZE = 256

    # Allocate GPU memory for the spin lattice
    # wp.int8 stores values -1 and +1 efficiently (1 byte per spin)
    # wp.empty() allocates uninitialized memory on the default device (GPU)
    lattice = wp.empty((LATTICE_SIZE, LATTICE_SIZE), dtype=wp.int8)

    # Launch the Warp kernel to initialize the lattice array
    wp.launch(generate_lattice, lattice.shape, inputs=[lattice, 42])

    fig = plt.figure()
    plt.imshow(lattice.numpy(), cmap="viridis")
    plt.title(f"Lattice {LATTICE_SIZE}x{LATTICE_SIZE}")
    plt.savefig("lattice.png")

def run_simulation():
    # --- Simulation Parameters ---
    TEMPERATURE = (
        2.269  # Try other temperatures: T_low = 0.02 (ordered), T_high = 20.0 (disordered)
    )
    BETA = 1.0 / TEMPERATURE
    LATTICE_SIZE = 256

    lattice_b = wp.empty((LATTICE_SIZE, LATTICE_SIZE // 2), dtype=wp.int8)
    lattice_w = wp.empty_like(lattice_b)
    combined_lattice = wp.empty((LATTICE_SIZE, LATTICE_SIZE), dtype=wp.int8)

    print(f"Simulating {LATTICE_SIZE}×{LATTICE_SIZE} Ising model at T={TEMPERATURE}")
    print(
        f"Critical temperature T_c ≈ 2.269 (this run: {'below' if TEMPERATURE < 2.269 else 'above'} T_c)"
    )

    # Reset initial conditions
    wp.launch(generate_lattice, lattice_b.shape, inputs=[lattice_b, 17])
    wp.launch(generate_lattice, lattice_w.shape, inputs=[lattice_w, 42])

    # Get viridis colormap
    viridis = plt.cm.viridis
    norm = Normalize(vmin=-1, vmax=1)

    # Collect animation frames
    frames = []
    print("Running simulation and capturing frames...")

    start_time = time.time()
    for i in range(200):
        # The checkerboard method restores correct data dependencies by splitting the
        # update into two sequential phases. Each phase is still massively parallel.

        # Phase 1: Update all BLACK spins in parallel.
        # This kernel reads from the white lattice and writes to the black lattice.
        wp.launch(
            update_lattice,
            (LATTICE_SIZE, LATTICE_SIZE // 2),
            inputs=[BETA, i + 17, True, lattice_w, lattice_b],
        )

        # Phase 2: Update all WHITE spins in parallel.
        # This kernel launch waits for the black update to complete, ensuring it reads
        # the newly updated black values.
        wp.launch(
            update_lattice,
            (LATTICE_SIZE, LATTICE_SIZE // 2),
            inputs=[BETA, i + 42, False, lattice_b, lattice_w],
        )

        # --- Visualization Step ---
        # Merge the two sublattices into a single grid for display purposes.
        wp.launch(
            combine_lattices,
            dim=lattice_b.shape,
            inputs=[lattice_b, lattice_w, combined_lattice],
        )

        # Copy to CPU and apply colormap
        normalized_lattice = norm(combined_lattice.numpy())
        colored_frame = viridis(normalized_lattice)

        # Convert to RGB
        rgb_frame = (colored_frame[:, :, :3] * 255).astype(np.uint8)
        frames.append(rgb_frame)

        if (i + 1) % 50 == 0:
            print(f"  Step {i + 1}/200 completed")

    print(f"Total time taken: {time.time() - start_time} seconds")

    # Create animated GIF to visualize time evolution
    print("Creating animated GIF...")
    pil_images = [Image.fromarray(frame) for frame in frames]
    output_filename = (
        f"./images/ising-model/warp_checkerboard_{LATTICE_SIZE}x{LATTICE_SIZE}_{TEMPERATURE}.gif"
    )

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)

    # Save as animated GIF (100ms per frame = 10 FPS)
    pil_images[0].save(
        output_filename,
        save_all=True,
        append_images=pil_images[1:],
        duration=100,  # milliseconds per frame
        loop=0,  # infinite loop
    )

def main():
    if wp.get_cuda_device_count() > 0:
        print("GPU detected successfully")
        print("Current Device: ", wp.get_device())
        print("Kernel cache directory: ", wp.config.kernel_cache_dir)
    else:
        raise RuntimeError("No CUDA-capable GPU detected. This notebook assumes at least one NVIDIA GPU.")

    run_simulation()


if __name__ == "__main__":
    main()
