from amstools import *
import tensorflow as tf
from tensorpotential.calculator import TPCalculator
import os
import pandas as pd
import re
from ase.build import graphene
from ase import Atom, Atoms
from ase.build import bulk
import numpy as np
from ase.calculators.lammpslib import LAMMPSlib
from lammps import lammps
from ase.calculators.mixing import SumCalculator
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def calc_elastic_constants(loc,pot,Refs,d2_location):
    if not os.path.isdir(loc + '2_Elas'):
        os.mkdir( loc + '2_Elas' )    

    if not os.path.isfile(loc + f'2_Elas/Elas.pckl.gzip'):
        strucs = make_C_strucs()
        raw = calc_elastic( strucs, pot, d2_location )
        result = extract_constants( raw )
        row = {'source': 'Eval', 'Graphite': result[0], 'Diamond': result[1], 'Graphene': result[2]}
        rows = []
        rows.append(row)
        df = pd.DataFrame(rows)
        df_Ref = calc_ref( Refs[0], 'OMAT1L', Refs[1], 'OMAT1L-FullFT', d2_location )
        df = pd.concat([df,df_Ref], ignore_index=True)
        df.to_pickle(loc + f'2_Elas/Elas.pckl.gzip', compression='gzip')
    else:
        df = pd.read_pickle(loc + f'2_Elas/Elas.pckl.gzip', compression='gzip')
        
    plot_elastic_constants( df, loc + '2_Elas/' )

def make_C_strucs():
    
    graphe = graphene(formula='C2', a=2.460, size=(1, 1, 1), vacuum=10.0)
    graphe.set_pbc(True)
    
    diamond = bulk('C', crystalstructure='diamond', a=3.567, cubic=True)
    diamond.set_pbc(True)
    
    graphite = make_graphite( graphe )
    graphite.set_pbc(True)
    
    return graphite, diamond, graphe

def make_graphite( graphe ):
    ex_atoms = Atoms('C2', [ [graphe.get_positions()[0][0],graphe.get_positions()[0][1]+(graphe.get_cell()[1][1]+graphe.get_positions()[1][1])/2,graphe.get_positions()[0][2]+3.35] , [graphe.get_positions()[1][0],graphe.get_positions()[1][1]+(graphe.get_cell()[1][1]+graphe.get_positions()[1][1])/2,graphe.get_positions()[1][2]+3.35] ] )
    graphite = graphe + ex_atoms

    graphite.cell[2] = [0.0,0.0,6.7]
    for i in range(2):
        graphite.positions[i] = [ graphite.get_positions()[i][0], graphite.get_positions()[i][1], 0.0 ]
    for i in range(2,4):
        graphite.positions[i] = [ graphite.get_positions()[i][0], graphite.get_positions()[i][1], 3.35 ]
        
    return graphite


def _get_directory(self):
    if getattr(self, "calcs", None):
        return getattr(self.calcs[0], "directory", ".")
    return "."

def _set_directory(self, directory):
    directory = str(Path(directory))
    for subcalc in getattr(self, "calcs", []):
        if hasattr(subcalc, "directory"):
            subcalc.directory = directory

def calc_elastic( struc, pot, d2_table ):
    tf.config.set_visible_devices([], 'GPU')
    calc = TPCalculator( pot )
    
    if True:
        cmds = [
            "pair_style table linear 20000",
            "pair_coeff * * %s D2 9.0" % d2_table
        ]

        calc_d2 = LAMMPSlib(lmpcmds=cmds)

        SumCalculator.directory = property(_get_directory, _set_directory)
    
        calc = SumCalculator([calc,calc_d2])
    
    result = []
    for i in range(len(struc)):
        struc[i].calc = calc

        elmat = ElasticMatrixCalculator(struc[i])
        elmat.calculate()

        result.append( elmat.value['C'])
        
    return result

def extract_constants( matrixs ):
    res = []
    for i in range(len(matrixs)):
        res.append([])
        if i == 0:
            res[i].append( matrixs[i][0][0])
            res[i].append( matrixs[i][0][1])
            res[i].append( matrixs[i][0][2])
            res[i].append( matrixs[i][2][2])
            res[i].append( matrixs[i][3][3])
            res[i].append( matrixs[i][5][5])
        if i == 1:
            res[i].append( matrixs[i][0][0])
            res[i].append( matrixs[i][0][1])
            res[i].append( matrixs[i][3][3])
        if i == 2:
            res[i].append( matrixs[i][0][0])
            res[i].append( matrixs[i][0][1])
            res[i].append( matrixs[i][5][5])
    
    return res

def calc_ref( potS, Sname, potE, Ename, d2_location ):
    
    rows = []
    row = {'source': 'DFT+D2', 'Graphite': [1095,179,-5,58,1,457], 'Diamond': [1042,131,556], 'Graphene': [238,39,96] }
    rows.append(row)

    row = {'source': 'DFT+D2 Errors', 'Graphite': [25,51,25,10,5,36], 'Diamond': [8,6,23], 'Graphene': [12,25,18] }
    rows.append(row)
    
    row = {'source': 'ACE(Paper)', 'Graphite': [1045,182,13,27,9,431], 'Diamond': [1004,141,537], 'Graphene': [275,44,115] }
    rows.append(row)    

    strucs = make_C_strucs()
    raw = calc_elastic( strucs, potS, d2_location )
    result = extract_constants( raw )
    row = {'source': Sname, 'Graphite': result[0], 'Diamond': result[1], 'Graphene': result[2] }
    rows.append(row)    

    raw = calc_elastic( strucs, potE, d2_location )
    result = extract_constants( raw )
    row = {'source': Ename, 'Graphite': result[0], 'Diamond': result[1], 'Graphene': result[2] }
    rows.append(row) 

    df = pd.DataFrame(rows)
    
    return df


def plot_column_with_err_bars(col_data, group_labels, names, ylimit, loc, nam):
    n_groups = len(col_data[0])
    n_bars = len(col_data)-1
    labels = list( group_labels )
    labels.pop(2)
    
    fig, axs = plt.subplots(1,n_groups, figsize=(15*n_groups/6, 4))
    ax = axs.flatten()
    bar_width = 0.15
    indices =np.arange(n_bars)
    opacity = 0.8

    for i in range(n_groups):
        heights = []
        for j in range(n_bars+1):
            if j != 2:
                heights.append(col_data[j][i])
            else:
                error = col_data[j][i]

        bars = []
        for j in range(n_bars):
            if j != 1:
                cont = ax[i].bar(indices[j] * bar_width, heights[j], bar_width,
                       alpha=opacity, label=f'{labels[j]}', capsize=5)
            else:
                cont = ax[i].bar(indices[j] * bar_width, heights[j], bar_width,
                       alpha=opacity, label=f'{labels[j]}', yerr=error, capsize=5)
            bars.append( cont )
                
#        for j, cont in enumerate(bars):
#            for rect in cont:
#                x_loc = rect.get_x() + rect.get_width() / 2
#                ax[i].text(x_loc, offset, f'{labels[j]}', ha='center', va='top', rotation=60, fontsize=10, transform=ax[i].transAxes)
        ax[i].set_xticks([])
        ax[i].set_ylabel('GPa')
        ax[i].set_ylim([ylimit[i][0],ylimit[i][1]])
        ax[i].set_title(names[i])
        ax[i].legend()
        plt.tight_layout()
        
    plt.savefig(loc + f'Elastic_{nam}.png')
    plt.close()

def plot_elastic_constants( df, loc ):
    names = [['C11','C12','C13','C33','C44','C66'],['C11','C12','C33'],['C11','C12','C55']]
    ylimit = [[950,1300],[110,300],[-40,45],[40,90],[-10,15],[350,600]]
    plot_column_with_err_bars(df['Graphite'], df['source'], names[0], ylimit, loc, 'Graphite')
    ylimit = [[850,1250],[100,200],[450,700]]
    plot_column_with_err_bars(df['Diamond'], df['source'], names[1], ylimit, loc, 'Diamond')
    ylimit = [[190,310],[10,80],[75,140]]
    plot_column_with_err_bars(df['Graphene'], df['source'], names[2], ylimit, loc, 'Graphene')
