from __future__ import annotations
import sys
import os
import copy
from abc import ABC, abstractmethod
import logging
from typing import Sequence, Collection
import warnings
import numpy
import random
import copy
import re
from fractions import Fraction
import subprocess

# Add the path to folder extrap to the system path
sys.path.insert(0,'/home/morais/Desktop/P1_2_DENOISE/1_EVALUATION/ExtraP')


from scipy.optimize import lsq_linear
from scipy.optimize import nnls
from typing import Tuple, List, Union, Mapping

from extrap.entities.callpath import Callpath
from extrap.entities.functions import SingleParameterFunction, Function
from extrap.entities.hypotheses import SingleParameterHypothesis, ConstantHypothesis, Hypothesis
from extrap.entities.measurement import Measurement
from extrap.entities.metric import Metric
from extrap.entities.model import Model
from extrap.entities.terms import Term
from extrap.modelers.abstract_modeler import AbstractModeler
from extrap.modelers.single_parameter.abstract_base import AbstractSingleParameterModeler
from extrap.modelers.single_parameter.basic import SingleParameterModeler
from extrap.util.exceptions import RecoverableError
from extrap.util.progress_bar import DUMMY_PROGRESS
from extrap.modelers.modeler_options import modeler_options
''' ---- '''
from extrap.entities.calltree import CallTree, Node
from extrap.entities.coordinate import Coordinate
from extrap.entities.metric import Metric
from extrap.entities.parameter import Parameter
from extrap.util.exceptions import FileFormatError
from extrap.modelers.multi_parameter.multi_parameter_modeler import MultiParameterModeler
from math import log2

from extrap.fileio.text_file_reader import read_text_file
#from extrap.fileio.cube_file_reader2 import read_cube_file

''' ---- '''
from extrap.entities.terms import SimpleTerm
from extrap.entities.terms import CompoundTerm
from extrap.entities.terms import SingleParameterTerm
from extrap.entities.terms import MultiParameterTerm

#extrap.fileio.cube_file_reader2 read_cube_file 
from extrap.fileio.file_reader.cube_file_reader2 import CubeFileReader2
from extrap.fileio.file_reader.text_file_reader  import TextFileReader
#from extrap.entities.functions import Function # Modified 
#from extrap.entities.hypotheses import Hypothesis
from pathlib import PosixPath


# ------------------------------------------
# Performance metrics
# ------------------------------------------
# Function to take the function and return only the complexity 
def return_complexity(eq: str) -> str:
    terms = re.split(r'\s*\+\s*', eq) #Split terms by + or -
    cleaned_terms = []
    for term in terms:
        term = term.strip()
        # Skip constants
        if re.fullmatch(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', term):
            continue
        # Remove coefficient (number * ...)
        term = re.sub(
            r'^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s*\*\s*',
            '',
            term
        )
        cleaned_terms.append(term)
    # Rejoin terms
    result = " + ".join(cleaned_terms)
    #Replace 1 by n (temporary solution)
    result = re.sub(r'\bq\b', 'n', result)
    return result

def measurement_data(model: Function, measurements: Sequence[Measurement]):  
    data = []
    measured_values = numpy.fromiter(Measurement.select_measure(measurements, model._use_measure), float, len(measurements))
    #points_1 = numpy.fromiter((m.coordinate[0] for m in measurements), float, len(measurements)) 
    #points_2 = numpy.fromiter((m.coordinate[1] for m in measurements), float, len(measurements)) 
    data = numpy.array(measured_values)
    return data 

def extract_performance_model(is_mpi, i, experiment):
    # Models in bytes 
    if(is_mpi == True):
        measurements_BYTES = []
        try:
            measurements_BYTES = experiment.measurements[(Callpath(str(experiment.callpaths[i])), Metric('bytes_sent'))]
        except KeyError:
            try:
                measurements_BYTES = experiment.measurements[(Callpath(str(experiment.callpaths[i])), Metric('bytes_received'))]
            except KeyError:
                #print("No bytes")   
                measurements_BYTES = experiment.measurements[(Callpath(str(experiment.callpaths[i])), Metric('time'))]   
        models_BYTES = modeler.model([measurements_BYTES]) 
        print(models_BYTES[0].hypothesis.function)
        return models_BYTES[0].hypothesis.function
    # Computation
    else: 
        measurements_bb_f1 = []
        measurements_bb_f1 = experiment.measurements[(Callpath(str(experiment.callpaths[i])), Metric('time'))]              
        for loop_k in range(len(measurements_bb_f1)):  
            measurements_bb_f1[loop_k].mean = measurements_bb_f1[loop_k].median            
        models_BB = modeler.model([measurements_bb_f1])  
        print(models_BB[0].hypothesis.function) 
        return models_BB[0].hypothesis.function 

def extract_execution_model(i, experiment):  
    # Number of executions
    measurements_bb_f1 = []
    measurements_bb_f1 = experiment.measurements[(Callpath(str(experiment.callpaths[i])), Metric('visits'))]     
    models_BB = modeler.model([measurements_bb_f1])  
    print(models_BB[0].hypothesis.function)
    return models_BB[0].hypothesis.function
   

if __name__ == "__main__":    

    # --------------------------------
    # Save data
    # --------------------------------    
    my_tag = "CODE_2"
    
    # --------------------------------
    # Initialization
    # --------------------------------
    modeler     = MultiParameterModeler()
    cube_input  = CubeFileReader2()
    FOLDER_DATA = [f'/home/morais/Desktop/P1_3_DENOISE/LLM/2_datasets/benchmamrk_llm/case_3/experiment_1/DATA/{my_tag}/'] 
    sim = 0 
    experiment = cube_input.read_cube_file(FOLDER_DATA[sim], 'weak')

    # --------------------------------
    # All MPI code
    # --------------------------------
    for i in range(0,len(experiment.callpaths)):        
        input_str = str(experiment.callpaths[i]) 
        if 'MPI' in input_str:
            print(input_str)

    # --------------------------------
    # MPI with byte models
    # --------------------------------
    for i in range(0,len(experiment.callpaths)):        
        input_str = str(experiment.callpaths[i]) 
        if 'MPI' in input_str:
            print(input_str)
            is_mpi = True
            model = extract_performance_model(is_mpi, i, experiment)   
            print(str(model)) 

    # --------------------------------
    # Extract call path
    # --------------------------------
    ALL_TYPE = []
    RESERVED = ['main','MPI_Init', 'MPI_Comm_rank', 'MPI_Comm_size', 'MPI_Finalize', 'MPI_Dims_create', 'MPI_Cart_create', 'MPI_Cart_shift', 'MPI_Neighbor_alltoall', 'MPI_Comm_free']      
      
    print('\nEND OF EVALUATION')

