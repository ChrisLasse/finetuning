import pandas as pd
import numpy as np
import re

def get_uncertainty( df, mixing ):
    #Forces Uncertainty
    F = []
    for i in range(len(df[0])):
        struc = []
        for j in range(len(df[0]['forces'].iloc[i])):
            vector = []
            for k in range(3):
                samples = []
                for l in range(len(df)):
                    samples.append( df[l]['forces'].iloc[i][j][k] )
                vector.append( np.std(samples,ddof=1) )
            struc.append( np.linalg.norm( vector, ord=1 ) )
        F.append( max(struc) )

    #Energy Uncertainty
    E = []
    for i in range(len(df[0])):
        V = []
        for j in range(len(df)):
            V.append( df[j]['energy_corrected_per_atom'].iloc[i] )
        V = np.array(V)
        E.append( np.std(V,ddof=1) )

    #Normalize
    F = F / max(F)
    E = E / max(E)

    #Writing and Weighting
    G = []
    for i in range(len(df[0])):
        G.append( E[i] * mixing[0] + F[i] * mixing[1] )

    return G, max(E), max(F)

def min_pair_distance(atoms, mic=True):
    #Calculate the minimum NN-distance in a structure
    dmat = atoms.get_all_distances(mic=mic)
    np.fill_diagonal(dmat, np.inf)
    return np.min(dmat)

def get_selection_criteria( df_all, mixing ):
    V, Emax, Fmax = get_uncertainty( df_all, mixing )

    #Sort index by highest Uncertainty
    BV = []
    BV_idx = []
    for i in range(len(V)):
#        if V[i] > np.mean(V):
        BV.append( float(V[i]) )
        BV_idx.append( i )
    Pair = list(zip(BV,BV_idx))

    Pair_sorted = sorted(Pair, key=lambda x: x[0], reverse=True)

    #Get structure of high Uncertainty indices
    rows = []
    for i in range(len(Pair_sorted)):
        rows.append( df_all[0].iloc[Pair_sorted[i][1]] )

    #Trasnlate Protoype_Name into a Reduced_Name
    df = pd.DataFrame(rows)
    df['Red_Name'] = None
    for i in range(len(df)):
        df.iat[i,7] = '_'.join([p for p in re.sub(r'[_.\-]',' ', df['PROTOTYPE_NAME'].iloc[i]).split() if not p.isdigit()])

    #Enter Uncertainty into Dataframe
    df['Uncertainty'] = None
    for i in range(len(df)):
        df.at[Pair_sorted[i][1],'Uncertainty'] = Pair_sorted[i][0]

    #Enter NN-distance into Dataframe
    df['NN_dist'] = None
    for i in range(len(df)):
        df.at[Pair_sorted[i][1],'NN_dist'] = min_pair_distance( df['ase_atoms'].loc[Pair_sorted[i][1]] )

    return df, Fmax, Emax

def distance_selection( df, x ):
    #Chooses the structures with highest uncertainty in a NN-distance range
    rows = []
    dists = []
    for i in range(len(df)):
        cond = False
        for j in range(len(dists)):
            if abs(df['NN_dist'].iloc[i] - dists[j]) < x:
                cond = True
                break
        if cond:
            continue
        dists.append( df['NN_dist'].iloc[i] )
        rows.append( df.iloc[i] )
    return rows

def feature_selected_rows( df, NNdist ):
    #1. Selection: Differnet Prototype Name
    #2. Selection: minimal NN-Distance different from other chosen structures
    rows = []
    for i in set(df['Red_Name']):
        raw = distance_selection( df[df['Red_Name'] == i], NNdist )
        for j in range(len(raw)):
            rows.append( raw[j] )
    df_sel = pd.DataFrame( rows )

    return df_sel

def get_training_data( df, step, df_Ref, df_past=None ):

    #Exclude structures already present in training set
    if df_past is not None:
#        df_past_recent = df_past[df_past['Step'] >= step-3].copy()
        df = df[~df['index'].isin(df_past['index'])].copy()

    #Uncertainty selection
    rows = []
    for i in range(len(df)):
        if df['Uncertainty'].iloc[i] > np.mean(df['Uncertainty']):
            rows.append( df.iloc[i] )
    df_presel = pd.DataFrame( rows )

    #Feature selection
    NNdist = 0.04
    df_sel = feature_selected_rows( df_presel, NNdist )

    #Relax/Tighten constraints until target amount of new structures is reached
    if len(df_sel) < 50 or len(df_sel) > 150:
        if len(df_sel) < 50: 
            fac = 0.05
        if len(df_sel) > 150: 
            fac = -0.05
        for i in range(10):
            if len(df_sel) < 50: 
                print( f'Step {step}: Too few training structures ({len(df_sel)}) -> Increasing ranges...' )
            if len(df_sel) > 150: 
                print( f'Step {step}: Too many training structures ({len(df_sel)}) -> Decreasing ranges...' )
            presel_rows = len(df_presel)
            df_presel = df.iloc[:int(presel_rows*(1+fac))]

            NNdist = NNdist * (1-fac)
            df_sel = feature_selected_rows( df_presel, NNdist )

            if len(df_sel) >= 50 and len(df_sel) <= 150:
                break

    #Collect the DFT data of the selected rows
    rows = []
    for i in range(len(df_sel)):
        rows.append( df_Ref.loc[df_sel['index'].iloc[i]] )

    df_Train = pd.DataFrame(rows)

    return df_Train, df_sel

