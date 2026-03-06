#!/bin/bash
export PATH=/home/morais/Documents/SCOREP-LLVM-V1/_build/install/bin/:$PATH
export OMPI_CC=clang OMPI_CXX=clang++
export SCOREP_TIMER=logical_llvm

scorep \
--compiler-plugin-arg=exception-handling=0 \
--compiler-plugin-arg=logical_timer_increment=basic_blocks \
mpicxx -g -O0 -o bg_code_1 code_1.cpp

scorep \
--compiler-plugin-arg=exception-handling=0 \
--compiler-plugin-arg=logical_timer_increment=basic_blocks \
mpicxx -g -O0 -o bg_code_2 code_2.cpp
