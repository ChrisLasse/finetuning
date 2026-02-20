import tensorflow as tf
from tensorpotential.calculator import TPCalculator
import pandas as pd
import numpy as np


def apply_pot( pot, df ):
    tf.config.set_visible_devices([], 'GPU')
    #print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
    calc = TPCalculator( pot )
    rows = []
    df = df.reset_index()
    for i in range(len(df)):
        struc = df["ase_atoms"].iloc[i].copy()
        struc.calc = calc

        energy = struc.get_potential_energy()
        forces = struc.get_forces()

        row = {'energy_corrected': energy, 'forces': forces} 
        rows.append(row)

    df_out = pd.DataFrame(rows)  

    df_out['energy_corrected_per_atom'] = np.nan
    for i in range(len(df_out)):
        df_out.at[i,'energy_corrected_per_atom'] = df_out['energy_corrected'].iloc[i] / len(df['ase_atoms'].iloc[i])

    df = pd.concat([df, df_out], axis=1)

    return df
