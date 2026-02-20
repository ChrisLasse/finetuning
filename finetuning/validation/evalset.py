import pandas as pd
import os
import tensorflow as tf
from tensorpotential.calculator import TPCalculator
import numpy as np
import matplotlib.pyplot as plt
import math

def calc_eval_set( loc, pot, Ref_loc ):

    df_Ref = pd.read_pickle(Ref_loc, compression='gzip')
    
    if not os.path.isdir(loc + '1_Eval'):
        os.mkdir( loc + '1_Eval' )

    if not os.path.isfile(loc + '1_Eval/Eval.pckl.gzip'):
        df = apply_pot( pot, df_Ref )
        df.to_pickle(loc + f'1_Eval/Eval.pckl.gzip', compression='gzip')        
    else:
        df = pd.read_pickle(loc + '1_Eval/Eval.pckl.gzip', compression='gzip')
        
    if not os.path.isfile(loc + '1_Eval/Error'):
        MAE = calc_MAE( df )
        RMSE = calc_RMSE( df )
        with open(loc + '1_Eval/Error', 'w') as f:
            f.write(f"Energy MAE:  {round(MAE[0],2) } meV/at | Forces MAE:  {round(MAE[1],2) } meV/Å \n")
            f.write(f'Energy RMSE: {round(RMSE[0],2)} meV/at | Forces RMSE: {round(RMSE[1],2)} meV/Å')
    else:
        with open(loc + f'1_Eval/Error', 'r') as f:
            lines = f.readlines()
        MAE  = [lines[0].split()[2],lines[0].split()[7]]
        RMSE = [lines[1].split()[2],lines[1].split()[7]]

    if not os.path.isfile(loc + '1_Eval/Eval.png'):
        generate_plots( df_Ref, df, RMSE, MAE, loc + '1_Eval/')
        
    if not os.path.isfile(loc + '1_Eval/Error_sp2sp3'):
        df_Ref = df_Ref.reset_index(drop=True)
        MAE = calc_MAE( df[ (df_Ref['category'] == 'sp2 bonded') | (df_Ref['category'] == 'sp3 bonded') ] )
        RMSE = calc_RMSE( df[ (df_Ref['category'] == 'sp2 bonded') | (df_Ref['category'] == 'sp3 bonded') ] )
        with open(loc + '1_Eval/Error_sp2sp3', 'w') as f:
            f.write(f"Energy MAE:  {round(MAE[0],2) } meV/at | Forces MAE:  {round(MAE[1],2) } meV/Å \n")
            f.write(f'Energy RMSE: {round(RMSE[0],2)} meV/at | Forces RMSE: {round(RMSE[1],2)} meV/Å')
    else:
        with open(loc + f'1_Eval/Error_sp2sp3', 'r') as f:
            lines = f.readlines()
        MAE  = [float(lines[0].split()[2]),float(lines[0].split()[7])]
        RMSE = [float(lines[1].split()[2]),float(lines[1].split()[7])]

    if not os.path.isfile(loc + '1_Eval/Eval_sp2sp3.png'):
        df_Ref = df_Ref.reset_index(drop=True)
        generate_plots_sp2sp3( df_Ref[ (df_Ref['category'] == 'sp2 bonded') | (df_Ref['category'] == 'sp3 bonded') ], df[ (df_Ref['category'] == 'sp2 bonded') | (df_Ref['category'] == 'sp3 bonded') ], RMSE, MAE, loc + '1_Eval/')

    return 

def apply_pot( pot, df ):
    tf.config.set_visible_devices([], 'GPU')
    #print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
    calc = TPCalculator( pot )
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
    
    df_out['energy_corrected_per_atom_diff'] = np.nan
    for i in range(len(df_out)):
        df_out.at[i,'energy_corrected_per_atom_diff'] = df['energy_corrected_per_atom'].iloc[i] - df_out['energy_corrected_per_atom'].iloc[i]
        
    df_out['forces_diff'] = None
    for i in range(len(df)):
        forces = []
        for j in range(len( df['forces'].iloc[i] )):
            forces.append([])
            for k in range(3):
                forces[j].append( df['forces'].iloc[i][j,k] - df_out['forces'].iloc[i][j,k] )
        df_out.at[i,'forces_diff'] = forces
    
    return df_out

def calc_MAE( df ):
    add = 0.0
    num = 0
    for i in range(len(df)):
        num = num + 1
        add = add + abs(df['energy_corrected_per_atom_diff'].iloc[i])
    MAE_E = (add/num) * 1000

    add = 0.0
    for i in range(len(df)):
        for j in range(len( df['forces_diff'].iloc[i] )):
            for k in range(3):
                add = add + abs(df['forces_diff'].iloc[i][j][k])
    MAE_F = (add/( len(df) * len( df['forces_diff'].iloc[i] ) * 3 )) * 1000
    
    MAE = [MAE_E, MAE_F]
    
    return MAE

def calc_RMSE( df ):
    add = 0.0
    num = 0
    for i in range(len(df)):
        num = num + 1
        add = add + (df['energy_corrected_per_atom_diff'].iloc[i])**2
    RMSE_E = math.sqrt(add/num) * 1000

    add = 0.0
    for i in range(len(df)):
        for j in range(len( df['forces_diff'].iloc[i] )):
            for k in range(3):
                add = add + (df['forces_diff'].iloc[i][j][k])**2
    RMSE_F = math.sqrt(add/( len(df) * len( df['forces_diff'].iloc[i] ) * 3 )) * 1000
    
    RMSE = [RMSE_E, RMSE_F]
    
    return RMSE

def generate_plots( df_Ref, df, RMSE, MAE, loc ): 
    fig, axs = plt.subplots(1,2, figsize=(20,5))
    ax = axs.flatten()
    df_Ref = df_Ref.reset_index(drop=True)
    types  = ['sp2 bonded','sp3 bonded','amorphous/liquid','general bulk','general clusters']
    colors = ['indianred','mediumpurple','darkgoldenrod','deepskyblue','seagreen']
    
    for i in range(5):
        if len(df_Ref[df_Ref['category'] == types[i]]) == 0:
            continue
        ax[0].plot( df_Ref[ (df_Ref['category'] == types[i]) ]['energy_corrected_per_atom'], 
                 df[ (df_Ref['category'] == types[i]) ]['energy_corrected_per_atom'],  
                 'o', color=colors[i], label=types[i] )
    ax[0].plot([],[],' ', label=f'RMSE = {round(RMSE[0],2)} meV/at')
    ax[0].plot([],[],' ', label=f'MAE  = {round(MAE[0],2)} meV/at')
    ax[0].plot([-10,1], [-10,1], color='black' )    
    ax[0].set_xlim([-10,1])
    ax[0].set_ylim([-10,1])
    ax[0].set_xlabel('DFT energy per atom / eV')
    ax[0].set_ylabel('Model energy per atom / eV')
    ax[0].set_title('Energy')
    ax[0].legend()    

    for i in range(5):
        if len(df_Ref[df_Ref['category'] == types[i]]) == 0:
            continue
        ax[1].plot( np.concatenate(df_Ref[df_Ref['category'] == types[i]]['forces'].apply(lambda x: x.flatten()).to_numpy()), 
                 np.concatenate(df[df_Ref['category'] == types[i]]['forces'].apply(lambda x: x.flatten()).to_numpy()), 
                 'o', color=colors[i], label=types[i] )
    ax[1].plot([],[],' ', label=fr'RMSE = {round(RMSE[1],2)} meV/$\AA$' )
    ax[1].plot([],[],' ', label=fr'MAE  = {round(MAE[1],2)} meV/$\AA$' )
    ax[1].plot([-100,100], [-100,100], color='black' )    
    ax[1].set_xlim([-100,100])
    ax[1].set_ylim([-100,100])
    ax[1].set_xlabel('DFT forces / eV')
    ax[1].set_ylabel('Model forces / eV')
    ax[1].set_title('Forces')
    ax[1].legend()
    
    plt.savefig(loc + f'Eval.png')
#    plt.show()
    plt.close()
    
    return

def generate_plots_sp2sp3( df_Ref, df, RMSE, MAE, loc ): 
    fig, axs = plt.subplots(1,2, figsize=(20,5))
    ax = axs.flatten()
    df_Ref = df_Ref.reset_index(drop=True)
    types  = ['sp2 bonded','sp3 bonded']
    colors = ['indianred','mediumpurple']
    
    for i in range(2):
        if len(df_Ref[df_Ref['category'] == types[i]]) == 0:
            continue
        ax[0].plot( df_Ref[ (df_Ref['category'] == types[i]) ]['energy_corrected_per_atom'], 
                 df[ (df_Ref['category'] == types[i]) ]['energy_corrected_per_atom'],  
                 'o', color=colors[i], label=types[i] )
    ax[0].plot([],[],' ', label=f'RMSE = {round(RMSE[0],2)} meV/at')
    ax[0].plot([],[],' ', label=f'MAE  = {round(MAE[0],2)} meV/at')
    ax[0].plot([-10,1], [-10,1], color='black' )    
    ax[0].set_xlim([-10,1])
    ax[0].set_ylim([-10,1])
    ax[0].set_xlabel('DFT energy per atom / eV')
    ax[0].set_ylabel('Model energy per atom / eV')
    ax[0].set_title('Energy')
    ax[0].legend()    

    for i in range(2):
        if len(df_Ref[df_Ref['category'] == types[i]]) == 0:
            continue
        ax[1].plot( np.concatenate(df_Ref[df_Ref['category'] == types[i]]['forces'].apply(lambda x: x.flatten()).to_numpy()), 
                 np.concatenate(df[df_Ref['category'] == types[i]]['forces'].apply(lambda x: x.flatten()).to_numpy()), 
                 'o', color=colors[i], label=types[i] )
    ax[1].plot([],[],' ', label=fr'RMSE = {round(RMSE[1],2)} meV/$\AA$' )
    ax[1].plot([],[],' ', label=fr'MAE  = {round(MAE[1],2)} meV/$\AA$' )
    ax[1].plot([-100,100], [-100,100], color='black' )    
    ax[1].set_xlim([-100,100])
    ax[1].set_ylim([-100,100])
    ax[1].set_xlabel('DFT forces / eV')
    ax[1].set_ylabel('Model forces / eV')
    ax[1].set_title('Forces')
    ax[1].legend()
    
    plt.savefig(loc + f'Eval_sp2sp3.png')
#    plt.show()
    plt.close()
    
    return
