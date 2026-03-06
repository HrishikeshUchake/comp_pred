#!/bin/bash
export PATH=/home/morais/Documents/SCOREP-LLVM-V1/_build/install/bin/:$PATH
export OMPI_CC=clang OMPI_CXX=clang++
export SCOREP_TIMER=logical_llvm

# Input array 
x=(10 20 30 40 50 60 70 80 90 100)
p=(2 3 4 5 6)

# Execution loop
for nx in "${x[@]}"; do
    for np in "${p[@]}"; do
        export SCOREP_EXPERIMENT_DIRECTORY="DATA/CODE_1/BB.p$np.n$nx"
        # Compute new nx = nx * np (weak scaling)
        nx_eff=$((nx * np))
        mpirun -np "$np" ./bg_code_1 -n "$nx_eff"
    done
done

# Input array 
x=(10 20 30 40 50 60 70 80 90 100)
p=(2 3 4 5 6)

# Execution loop
for nx in "${x[@]}"; do
    for np in "${p[@]}"; do
        export SCOREP_EXPERIMENT_DIRECTORY="DATA/CODE_2/BB.p$np.n$nx"
        # Compute new nx = nx * np (weak scaling)
        nx_eff=$((nx * np))
        mpirun -np "$np" ./bg_code_2 -n "$nx_eff"
    done
done
