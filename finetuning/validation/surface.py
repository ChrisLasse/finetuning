from amstools import *
import tensorflow as tf
from tensorpotential.calculator import TPCalculator
import os
import pandas as pd
import re
from ase.build import graphene
from ase import Atom, Atoms
from ase.build import bulk, surface
import numpy as np
from ase.calculators.lammpslib import LAMMPSlib
from lammps import lammps
from ase.calculators.mixing import SumCalculator
import matplotlib.pyplot as plt

def calc_surface_energy(loc,pot,Refs,d2_location):
    if not os.path.isdir(loc + '4_Surf'):
        os.mkdir( loc + '4_Surf' )    

    if True: #not os.path.isfile(loc + f'4_Surf/Surf.pckl.gzip'):
        strucs = make_C_dia_surfs()
        diamond = make_C_dia()
        result = calc_surfE( strucs, diamond, pot, d2_location )
        row = {'source': 'Eval', '100': result[0], '3db-111': result[1], '1db-111': result[2], '110': result[3]}
        rows = []
        rows.append(row)
        df = pd.DataFrame(rows)
        df_Ref = calc_surfE_ref( Refs[0], 'OMAT1L', Refs[1], 'OMAT1L-FullFT', d2_location )
        df = pd.concat([df,df_Ref], ignore_index=True)
        df.to_pickle(loc + f'4_Surf/Surf.pckl.gzip', compression='gzip')
    else:
        df = pd.read_pickle(loc + f'4_Surf/Surf.pckl.gzip', compression='gzip')
        
    plot_surface_energies( df, loc + '4_Surf/' )

def make_C_dia_surfs():
    
    diamond = bulk('C','diamond', a=3.567, cubic=True)
    diamond.set_pbc(True)
    
    dia_111_3 = surface(diamond, (1,1,1), layers=8, vacuum=10)
    
    dia_111_1 = surface(diamond, (1,1,1), layers=9, vacuum=10)
    for i in range(len(dia_111_1.get_positions())):
        if i == 0:
            zmax = dia_111_1.get_positions()[i][2]
            zmin = dia_111_1.get_positions()[i][2]
        else:
            zmax = max(dia_111_1.get_positions()[i][2], zmax)
            zmin = min(dia_111_1.get_positions()[i][2], zmin)
    ind = []
    for i in range(len(dia_111_1.get_positions())):
        if abs(dia_111_1.get_positions()[i][2] - zmax) < 0.000001 or abs(dia_111_1.get_positions()[i][2] - zmin) < 0.000001:
            ind.append( i )
    del dia_111_1[ind]
    
    dia_100 = surface(diamond, (1,0,0), layers=4, vacuum=10)

    dia_110 = surface(diamond, (1,1,0), layers=6, vacuum=10)
    
    return dia_100, dia_111_3, dia_111_1, dia_110

def make_C_dia():
    diamond = bulk('C','diamond', a=3.567, cubic=True)
    diamond.set_pbc(True)

    return diamond

def calc_surfE( struc, ref, pot, d2_table ):
    tf.config.set_visible_devices([], 'GPU')
    calc = TPCalculator( pot )
    
    if True:
        cmds = [
            "pair_style table linear 20000",
            "pair_coeff * * %s D2 9.0" % d2_table
        ]

        calc_d2 = LAMMPSlib(lmpcmds=cmds)
    
        calc = SumCalculator([calc,calc_d2])
    
    ref.calc = calc
    E_Ref = ref.get_potential_energy()
    
    result = []
    A = []
    for i in range(len(struc)):
        result.append([])
        A = np.linalg.norm(np.cross(struc[i].cell[0], struc[i].cell[1]))
        
        struc[i].calc = calc
        E_Ideal = struc[i].get_potential_energy()
        
        optimizer = SpecialOptimizer(struc[i], optimize_atoms_only=True)
        optimized_struc = optimizer.run()
        E_Relaxed = optimized_struc.get_potential_energy()

        result_E = [E_Ideal,E_Relaxed]

        for j in range(len(result_E)):
            result[i].append( round( ((result_E[j] - ( len(struc[i]) * E_Ref / len(ref) )) / (2 * A)) * 16.02176566 , 2 ) )
        
    return result

def calc_surfE_ref( Spot, Sname, Epot, Ename, d2_location ):
    
    rows = []
    row = {'source': 'DFT+D2', '100': [9.33,9.04], '3db-111': [13.01,12.93], '1db-111': [7.25,5.72], '110': [6.77,5.76]}
    rows.append(row)

    row = {'source': 'B3LYP', '100': [9.33,9.08], '3db-111': [13.02,12.98], '1db-111': [8.10,6.46], '110': [7.46,6.50]}
    rows.append(row)
    
    row = {'source': 'ACE(Paper)', '100': [9.10,8.78], '3db-111': [12.72,12.71], '1db-111': [6.72,5.28], '110': [7.13,5.73]}
    rows.append(row)    

    struc = make_C_dia_surfs()
    diamond = make_C_dia()
    res = calc_surfE( struc, diamond, Spot, d2_location )
    row = {'source': Sname, '100': res[0], '3db-111': res[1], '1db-111': res[2], '110': res[3]}
    rows.append(row)    

    struc = make_C_dia_surfs()
    diamond = make_C_dia()
    res = calc_surfE( struc, diamond, Epot, d2_location )
    row = {'source': Ename, '100': res[0], '3db-111': res[1], '1db-111': res[2], '110': res[3]}
    rows.append(row)   
    
    df = pd.DataFrame(rows)
    
    return df

def plot_surface_energies( df, loc ):
    ylimit = [8.25,9.75]
    plot_column_surf(df['100'], df['source'], ylimit, loc, '100')
    ylimit = [12.5,13.75]
    plot_column_surf(df['3db-111'], df['source'], ylimit, loc, '3db-111')
    ylimit = [3.25,8.5]
    plot_column_surf(df['1db-111'], df['source'], ylimit, loc, '1db-111')
    ylimit = [4,8.5]
    plot_column_surf(df['110'], df['source'], ylimit, loc, '110')

def plot_column_surf(col_data, labels, ylimit, loc, nam):
    n_groups = len(col_data[0])
    n_bars = len(col_data)
    colors = ['blue','orange','green','red','purple','brown']
    
    fig, ax = plt.subplots(figsize=(10, 4))
    bar_width = 0.15
    indices =np.arange(n_bars)
    opacity = 0.8

    for i in range(n_groups):
        heights = []
        for j in range(n_bars):
                heights.append(col_data[j][i])
        for j in range(n_bars):
            xlocs = indices[j] * bar_width + i
            if i == 0:
                cont = ax.bar(xlocs, heights[j], bar_width,
                       alpha=opacity, label=f'{labels[j]}', capsize=5, color = colors[j])
                ax.bar_label(cont)
                
            else:
                cont = ax.bar(xlocs, heights[j], bar_width,
                       alpha=opacity, capsize=5, color = colors[j])
                ax.bar_label(cont)
                
        ax.set_xticks([0.375,1.375])
        ax.set_xticklabels(['Ideal Surface','Relaxed Surface'])
        ax.set_ylabel(r'Surface Energy / J/$\AA^2$')
        ax.set_ylim([ylimit[0],ylimit[1]])
        ax.set_title(nam)
        ax.legend()
        plt.tight_layout()
        
    plt.savefig(loc + f'Surf_{nam}.png')
    plt.close()
