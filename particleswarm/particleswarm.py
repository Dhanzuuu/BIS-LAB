
import numpy as np

print("====================================================")
print("Application: PSO - CPU Process Scheduling")
print("====================================================")

# STEP 1: Define CPU Processes and Burst Times

processes = ["P1", "P2", "P3", "P4", "P5"]

burst_time = {
    "P1": 8,
    "P2": 3,
    "P3": 6,
    "P4": 2,
    "P5": 4
}

NUM_PROCESSES = len(processes)

# Calculate Average Waiting Time
def calculate_fitness(position):

    # Convert particle position into process order
    order = np.argsort(position)

    waiting_time = 0
    total_waiting_time = 0

    for i in order:
        total_waiting_time += waiting_time
        waiting_time += burst_time[processes[i]]

    avg_waiting_time = total_waiting_time / NUM_PROCESSES

    return avg_waiting_time


# Convert process sequence into particle position
def encode_order(sequence):

    position = np.zeros(NUM_PROCESSES)

    for rank, process in enumerate(sequence):
        index = processes.index(process)
        position[index] = rank

    return position


# STEP 2: Initialize PSO Parameters

NUM_PARTICLES = 3
MAX_ITER = 10

w_max = 0.9
w_min = 0.4

c1 = 1.5
c2 = 1.5

# Initial particles from observation notebook
initial_orders = [
    ["P1", "P2", "P3", "P4", "P5"],
    ["P4", "P2", "P5", "P3", "P1"],
    ["P3", "P1", "P5", "P2", "P4"]
]

# Initialize particle positions
positions = np.array([
    encode_order(order) for order in initial_orders
], dtype=float)

# Initialize velocities
np.random.seed(42)

velocities = np.random.uniform(
    -1, 1, (NUM_PARTICLES, NUM_PROCESSES)
)


# STEP 3: Evaluate Initial Particles

print("\n--- Initial Particle Evaluation ---")

for i in range(NUM_PARTICLES):

    order = [
        processes[j] for j in np.argsort(positions[i])
    ]

    fitness = calculate_fitness(positions[i])

    print(
        f"Particle {i+1}: {order} | "
        f"Average Waiting Time = {fitness:.2f} ms"
    )


# STEP 4: Initialize pbest and gbest

pbest = positions.copy()

pbest_fitness = np.array([
    calculate_fitness(p) for p in positions
])

best_index = np.argmin(pbest_fitness)

gbest = positions[best_index].copy()
gbest_fitness = pbest_fitness[best_index]

print("\nInitial Global Best:", gbest_fitness, "ms")


# STEP 5: Particle Swarm Optimization

for t in range(1, MAX_ITER + 1):

    # Calculate inertia weight
    w = w_max - (
        (w_max - w_min) * t / MAX_ITER
    )

    for i in range(NUM_PARTICLES):

        r1 = np.random.rand(NUM_PROCESSES)
        r2 = np.random.rand(NUM_PROCESSES)

        # Update velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest[i] - positions[i])
            + c2 * r2 * (gbest - positions[i])
        )

        # Update position
        positions[i] = positions[i] + velocities[i]

        # Evaluate fitness
        current_fitness = calculate_fitness(positions[i])

        # Update personal best
        if current_fitness < pbest_fitness[i]:

            pbest[i] = positions[i].copy()
            pbest_fitness[i] = current_fitness

            # Update global best
            if current_fitness < gbest_fitness:

                gbest = positions[i].copy()
                gbest_fitness = current_fitness

    print(
        f"Iteration {t}: "
        f"Best Average Waiting Time = "
        f"{gbest_fitness:.2f} ms"
    )


# STEP 6: Display Optimized Schedule

best_order = [
    processes[i] for i in np.argsort(gbest)
]

print("\n========== OPTIMIZED CPU SCHEDULE ==========")

print("Optimal Execution Sequence:", best_order)

waiting_time = 0
total_waiting_time = 0

print("\nProcess\tBurst Time\tWaiting Time")

for process in best_order:

    print(
        f"{process}\t"
        f"{burst_time[process]}\t\t"
        f"{waiting_time}"
    )

    total_waiting_time += waiting_time
    waiting_time += burst_time[process]

avg_waiting_time = total_waiting_time / NUM_PROCESSES

print("\nTotal Waiting Time:", total_waiting_time, "ms")
print("Minimum Average Waiting Time:",
      avg_waiting_time, "ms")

print("============================================")
