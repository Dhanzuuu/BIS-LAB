
import numpy as np
print("==============================================")
print("Parallel Cellular Automata - Load Balancing")
print("==============================================")
# STEP 1: Initialize 3x3 Cellular Structure
cells = ["N1","N2","N3","N4","C","N5","N6","N7","N8"]
loads = np.array([150,80,120,60,110,90,130,70,90],dtype=float)
N = len(cells)
IDEAL = np.mean(loads)
# Define neighbouring cells (3x3 grid)
neighbors = [
    (0,1),(1,2),(3,4),(4,5),(6,7),(7,8),
    (0,3),(1,4),(2,5),(3,6),(4,7),(5,8)
]
# STEP 2: Fitness Function
def fitness(loads):
    return np.sum((loads-IDEAL)**2)/N
# STEP 3: Display Initial Loads
print("\nInitial Server Loads:")
for i in range(N):
    print(cells[i],":",loads[i])
print("Ideal Load:",IDEAL)
print("Initial Fitness:",round(fitness(loads),2))
# STEP 4: Cellular Automata Load Balancing
MAX_ITER = 100
history = [fitness(loads)]
print("\n--- Load Redistribution ---")
for iteration in range(1,MAX_ITER+1):
    for i,j in neighbors:
        if loads[i] > loads[j]:
            transfer = (loads[i]-loads[j])/2
            loads[i] -= transfer
            loads[j] += transfer
        elif loads[j] > loads[i]:
            transfer = (loads[j]-loads[i])/2
            loads[j] -= transfer
            loads[i] += transfer
    current_fitness = fitness(loads)
    history.append(current_fitness)
    print("Iteration",iteration,"Fitness:",round(current_fitness,4))
    if current_fitness < 0.000001:
        break
# STEP 5: Final Balanced Loads
print("\n========== FINAL RESULT ==========")
print("Final Server Loads:")
for i in range(N):
    print(cells[i],":",round(loads[i],2))
print("Ideal Load:",IDEAL)
print("Final Fitness:",round(fitness(loads),8))
print("Total Iterations:",iteration)
if fitness(loads) < 0.000001:
    print("Network Load Successfully Balanced!")
else:
    print("Load Balancing Incomplete")
print("==================================")
