import pandas as pd
import os
from ase import Atoms
import numpy as np
import matplotlib.pyplot as plt
import math
import matplotlib.image as mpimg
from ase.calculators.lammpslib import LAMMPSlib
from lammps import lammps
from ase.calculators.mixing import SumCalculator

def calc_interlayer( loc, pot, Ref_loc, d2_location, img_location ):

    df_Ref = pd.read_pickle( Ref_loc, compression='gzip' )
    
    if not os.path.isdir(loc + '3_Inter'):
        os.mkdir( loc + '3_Inter' )

    if not os.path.isfile(loc + f'3_Inter/Inter.pckl.gzip'):
        df = apply_pot_Inter( pot, df_Ref, d2_location )
        df.to_pickle(loc + f'3_Inter/Inter.pckl.gzip', compression='gzip')
    else:
        df = pd.read_pickle(loc + f'3_Inter/Inter.pckl.gzip', compression='gzip')
        
    if not os.path.isfile(loc + f'3_Inter/Error'):
        MAE = calc_MAE_Inter( df_Ref, df )
        RMSE = calc_RMSE_Inter( df_Ref, df )
        with open(loc + f'3_Inter/Error', 'w') as f:
            f.write(f"Interlayer MAE:  {round(MAE,2) }\n")
            f.write(f'Interlayer RMSE: {round(RMSE,2)}')
    else:
        with open(loc + f'3_Inter/Error', 'r') as f:
            lines = f.readlines()
        MAE  = float(lines[0].split()[2])
        RMSE = float(lines[1].split()[2])

    if not os.path.isfile(loc + f'3_Inter/Interlayer.png'):
        generate_plots_Inter( df_Ref, df, RMSE, MAE, loc + '3_Inter/', img_location )

def apply_pot_Inter( pot, df, d2_table ):
    import tensorflow as tf
    from tensorpotential.calculator import TPCalculator
    
    tf.config.set_visible_devices([], 'GPU')
    #print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
    calc = TPCalculator( pot )

    
    if False:
        cmds = [
            "pair_style table linear 20000",
            "pair_coeff * * %s D2 9.0" % d2_table
        ]

        calc_d2 = LAMMPSlib(lmpcmds=cmds)
    
        calc = SumCalculator([calc,calc_d2])
    
    rows = []
    for i in range(len(df)):
        df["ase_atoms"].iloc[i].calc = calc
        
        energy = df["ase_atoms"].iloc[i].get_potential_energy()
        forces = df["ase_atoms"].iloc[i].get_forces()
        
        row = {'energy_corrected': energy, 'forces': forces} 
        rows.append(row)

    df_out = pd.DataFrame(rows)  
    
    df_out['energy_corrected_per_atom'] = np.nan
    for i in range(len(df_out)):
        df_out.at[i,'energy_corrected_per_atom'] = df_out['energy_corrected'].iloc[i] / len(df['ase_atoms'].iloc[i])
    df_out['cor'] = np.nan
    for j in range(len(df_out)):
        df_out.iat[j,3] = (df_out['energy_corrected_per_atom'][j] - df_out['energy_corrected_per_atom'][len(df_out)-1] )*1000
    
    return df_out

def calc_MAE_Inter( df_Ref, df ):
    add = 0.0
    num = 0
    for i in range(len(df)):
        if (df_Ref['z'].iloc[i] >= 2.685) & (df_Ref['z'].iloc[i] <= 5.605):
            num = num + 1
            add = add +  abs( df_Ref['energy_diff_noD2'].iloc[i] - df['cor'].iloc[i])
    MAE = add/num

    return MAE

def calc_RMSE_Inter( df_Ref, df ):
    add = 0.0
    num = 0
    for i in range(len(df)):
        if (df_Ref['z'].iloc[i] >= 2.685) & (df_Ref['z'].iloc[i] <= 5.605):
            num = num + 1
            add = add +  ( df_Ref['energy_diff_noD2'].iloc[i] - df['cor'].iloc[i])**2
    RMSE = math.sqrt(add/num)

    return RMSE

def generate_plots_Inter( df_Ref, df, RMSE, MAE, loc, img_loc ): 
    fig, axs = plt.subplots(1,3, figsize=(20,5))
    ax = axs.flatten()
    x = [-5,160]
    y = [-5,160]
    
    df_Ref = df_Ref.reset_index(drop=True)
    
    graph = mpimg.imread(img_loc)
    xlow = 2.45
    xhigh = 5.605
    ylow = -100
    yhigh = 159
    ax[0].set_xlim([xlow,xhigh])
    ax[0].set_ylim([ylow,yhigh])
    ax[0].imshow(graph, extent=[xlow, xhigh, ylow, yhigh], aspect='auto',alpha=0.5)
    ax[0].plot( df_Ref[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['z'], df[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['cor'],'-', linewidth = 4, label='Model' )
    ax[0].plot( df_Ref[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['z'], df_Ref[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['energy_diff_noD2'],'-', linewidth = 4, label='DFT' )
    ax[0].plot([],[],' ', label=f'RMSE = {round(RMSE,2)} meV/at')
    ax[0].plot([],[],' ', label=f'MAE  = {round(MAE,2)} meV/at')
    ax[0].set_xlabel(r'Interlayer separation / $\AA$')
    ax[0].set_ylabel('Energy / meV/atom')
    ax[0].legend(loc='lower right')      
    

    ax[1].plot( df_Ref[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['z'], df_Ref[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['energy_diff_noD2'] - df[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['cor'], '-', linewidth = 1 )
    ax[1].plot([],[],' ', label=f'RMSE = {round(RMSE,2)} meV/at')
    ax[1].plot([],[],' ', label=f'MAE  = {round(MAE,2)} meV/at')
    ax[1].set_xlabel(r'Interlayer separation / $\AA$')
    ax[1].set_ylabel('Energy difference / meV/atom')
    ax[1].legend()    
    
    ax[2].plot( df_Ref[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['energy_diff_noD2'],  df[ (df_Ref['z'] >= 2.685) & (df_Ref['z'] <= 5.605) ]['cor'], '-', linewidth = 1 )
    ax[2].plot([],[],' ', label=f'RMSE = {round(RMSE,2)} meV/at')
    ax[2].plot([],[],' ', label=f'MAE  = {round(MAE,2)} meV/at')
    x_limits = ax[2].get_xlim()
    y_limits = ax[2].get_ylim()
    ax[2].plot(x, y, color='black' )    
    ax[2].set_xlim(x_limits)
    ax[2].set_ylim(y_limits)
    ax[2].set_xlabel('DFT energy difference per atom / meV')
    ax[2].set_ylabel('Model energy difference per atom / meV')
    ax[2].legend()   
    
    plt.savefig(loc + f'Interlayer.png')
    plt.close()
    
    return
