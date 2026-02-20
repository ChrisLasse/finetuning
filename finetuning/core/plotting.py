import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import subprocess
from multiprocessing import Process
from pathlib import Path
import time
import json
import re

def plot_all( baseloc, step, models, df_all, df_sel, df_crit, df_train, df_ref, Fmax, Emax, goalref, df_pastall=None ):
    loc = baseloc + f'Step_{step}/'

    plot_uncertainty_per_step_analysis( loc, df_sel, df_crit, df_train, df_ref, Fmax, Emax )
    for i in range(len(models)):
        plot_ModelvsDFT_analysis( loc + f'{models[i]}/', df_sel, df_train, df_ref, df_all[i] )
    if step > 0:
        plot_past_uncertainty_analysis( loc, df_sel, df_crit, df_pastall )
        for i in range(len(models)):
            plot_past_ModelvsDFT_analysis( loc + f'{models[i]}/', df_sel, df_train, df_ref, df_all[i], df_pastall )
            plot_gracemaker_loss_history( baseloc, models[i], step, goalref )
    for i in range(len(models)):
        start_metric_plotting(baseloc, models[i], step)

def plot_uncertainty_per_step_analysis( loc, df_sel, df_crit, df_train, df_ref, Fmax, Emax ):
    
    #Plot 1
    
    plt.rcParams.update({'font.size': 14})
    plt.rcParams.update({'legend.fontsize': 8})

    categories = df_sel['Red_Name'].unique()
    many = len(categories)
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, 20))  # 20 base colors
    color_map = {cat: colors[i % 20] for i, cat in enumerate(categories)}

    fig, ax = plt.subplots( figsize=[12,6])
    ax.plot([],[],' ', label=f"Uncertainty Max:  {round(max(df_crit['Uncertainty']),3)}")
    ax.axhline(y=np.mean(df_crit['Uncertainty']),color='black', label=f"Uncertainty Mean: {round(np.mean(df_crit['Uncertainty']),3)}")


    for cat in categories:
        sub = df_crit[df_crit['Red_Name'] == cat]
        ax.scatter(
            sub['NN_dist'],
            sub['Uncertainty'],
            #label=cat,
            color=color_map[cat],
            alpha=0.3,
            edgecolors='none'
        )
        sub = df_sel[df_sel['Red_Name'] == cat]
        ax.scatter(
            sub['NN_dist'],
            sub['Uncertainty'],
            label=cat,
            color=color_map[cat],
            alpha=1,
            marker='d',
            s=100,
            edgecolors='none'
        )

    ax.set_xlabel('Minimum atom-atom distance / Å')
    ax.set_ylabel('Uncertainty / a.u.')
    ax.set_xlim([0.6,2])
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    
    plt.savefig( loc + f'Uncertainty-vs-NNdist.png')
    plt.close()

    #Plot 2
    
    df_merged = df_ref.merge(df_crit[['index', 'Red_Name', 'Uncertainty', 'NN_dist']], left_index=True, right_on='index', how='left')

    df_merged2 = df_train.merge(df_sel[['index', 'Red_Name', 'Uncertainty', 'NN_dist']], left_index=True, right_on='index', how='left')
    
    plt.rcParams.update({'font.size': 16})
    plt.rcParams.update({'legend.fontsize': 14})

    fig, ax = plt.subplots( figsize=[12,6])

    ax.plot(df_merged['energy_corrected_per_atom'], df_merged['Uncertainty'], 'o', label='Complete Trial Data', alpha = 0.3 )
    ax.plot(df_merged2['energy_corrected_per_atom'], df_merged2['Uncertainty'], 'd', label='Selected Training Data')

    ax.plot([],[],' ', label=f"Uncertainty Max:  {round(max(df_merged['Uncertainty']),3)}")
    ax.axhline(y=np.mean(df_merged['Uncertainty']),color='black', label=f"Uncertainty Mean: {round(np.mean(df_merged['Uncertainty']),3)}")

    if Fmax != None:
        ax.plot([],[],' ', label=f"Forces Uncertainty Max:  {round(Fmax,3)}")
        ax.plot([],[],' ', label=f"Energy Uncertainty Max:  {round(Emax,3)}")
    
    
    ax.set_xlabel(' DFT energy per atom / eV')
    ax.set_ylabel('Uncertainty / a.u.')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    
    plt.savefig( loc + f'Uncertainty-vs-DFTenergy.png')
    plt.close()
    
    return

def plot_ModelvsDFT_analysis( loc, df_sel, df_train, df_ref, df_model ):
    plt.rcParams.update({'font.size': 16})
    plt.rcParams.update({'legend.fontsize': 14})

    #Plot 1

    rows = []
    for i in range(len(df_sel)):
        row = { 'DFT': df_train['energy_corrected_per_atom'].loc[df_sel['index'].iloc[i]], 'Model': df_model[df_model['index'] == df_sel['index'].iloc[i]]['energy_corrected_per_atom'].iloc[0] }
        rows.append(row)

    df_plot = pd.DataFrame(rows)

    fig, axs = plt.subplots(1,2, figsize=[20,6])

    ax = axs.ravel()

    for i in range(2):
        ax[i].plot(df_ref['energy_corrected_per_atom'], df_model['energy_corrected_per_atom'], 'o', label='Complete Trial Data', alpha=0.3)
        ax[i].plot(df_plot['DFT'], df_plot['Model'], 'd', label='Selected Training Data')
        if i == 1:
            ax[i].plot([-9.5,0.2],[-9.5,0.2],color='black')
            ax[i].set_xlim([-9.5,0.2])
            ax[i].set_ylim([-12.5,2.2])
        else:
            ax[i].plot([-9.5,80],[-9.5,80],color='black')

        ax[i].set_xlabel('DFT energy per atom / eV')
        ax[i].set_ylabel('Model energy per atom / eV')
        ax[i].legend()
        ax[i].grid(True)
    plt.tight_layout()

    plt.savefig( loc + f'ModelvsDFT-energy.png')
    plt.close()


    #Plot 2

    rows = []
    for i in range(len(df_sel)):
        row = { 'DFT': df_train['forces'].loc[df_sel['index'].iloc[i]], 'Model': df_model[df_model['index'] == df_sel['index'].iloc[i]]['forces'].iloc[0] }
        rows.append(row)

    df_plot = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=[10,6])

    ax.plot(np.concatenate(df_ref['forces'].apply(lambda x: x.flatten()).to_numpy()),
               np.concatenate(df_model['forces'].apply(lambda x: x.flatten()).to_numpy()),
               'o', label='Complete Trial Data', alpha=0.3)
    ax.plot(np.concatenate(df_plot['DFT'].apply(lambda x: x.flatten()).to_numpy()),
               np.concatenate(df_plot['Model'].apply(lambda x: x.flatten()).to_numpy()),
               'd', label='Selected Training Data' )
    ax.plot([-80,80],[-80,80],color='black')

    ax.set_xlabel('DFT forces / eV/Å')
    ax.set_ylabel('Model forces / eV/Å')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()

    plt.savefig( loc + f'ModelvsDFT-forces.png')
    plt.close()

    return

def plot_past_uncertainty_analysis( loc, df_sel, df_crit, df_past ):
    
    df_trainpast = df_crit[df_crit['index'].isin(df_past['index'])].copy()
    df_trainpast['Step'] = None
    df_trainpast = df_trainpast.reset_index(drop=True)
    for i in range(len(df_trainpast)):
        df_trainpast.at[i,'Step'] = df_past[df_past['index'] == df_trainpast['index'].iloc[i]]['Step'].iloc[len(df_past[df_past['index'] == df_trainpast['index'].iloc[i]]['Step'])-1]
    
    plt.rcParams.update({'font.size': 14})
    plt.rcParams.update({'legend.fontsize': 8})

    categories = df_sel['Red_Name'].unique()
    
    steps = sorted(df_trainpast['Step'].unique())
    many = len(steps)
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, 20))  # 20 base colors
    color_map = {cat: colors[i % 20] for i, cat in enumerate(steps)}

    fig, ax = plt.subplots( figsize=[12,6])
    ax.plot([],[],' ', label=f"Uncertainty Max:  {round(max(df_crit['Uncertainty']),3)}")
    ax.axhline(y=np.mean(df_crit['Uncertainty']),color='black', label=f"Uncertainty Mean: {round(np.mean(df_crit['Uncertainty']),3)}")


    for cat in categories:
        sub = df_crit[df_crit['Red_Name'] == cat]
        ax.scatter(
            sub['NN_dist'],
            sub['Uncertainty'],
            #label=cat,
            color='brown',
            alpha=0.3,
            edgecolors='none'
        )
        sub = df_sel[df_sel['Red_Name'] == cat]
        ax.scatter(
            sub['NN_dist'],
            sub['Uncertainty'],
            #label=cat,
            color='brown',
            alpha=0.7,
            marker='d',
            s=100,
            edgecolors='none'
        )
    for st in steps:
        sub = df_trainpast[df_trainpast['Step'] == st]
        ax.scatter(
            sub['NN_dist'],
            sub['Uncertainty'],
            label=f'Step {st} training data',
            color=color_map[st],
            alpha=1,
            marker='s',
            s=50,
            edgecolors='none'
        )

    ax.set_xlabel('Minimum atom-atom distance / Å')
    ax.set_ylabel('Uncertainty / a.u.')
    ax.set_xlim([0.6,2])
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    
    plt.savefig( loc + f'Past-UncertaintyvsNNdist.png')
    plt.close()

    return

def plot_past_ModelvsDFT_analysis( loc, df_sel, df_train, df_ref, df_model, df_past ):
    plt.rcParams.update({'font.size': 16})
    plt.rcParams.update({'legend.fontsize': 14})

    rows = []
    for i in range(len(df_sel)):
        row = { 'index': df_sel['index'].iloc[i],'DFT': df_train['energy_corrected_per_atom'].loc[df_sel['index'].iloc[i]], 'Model': df_model[df_model['index'] == df_sel['index'].iloc[i]]['energy_corrected_per_atom'].iloc[0] }
        rows.append(row)
    df_plot = pd.DataFrame(rows)

    rows = []
    for i in range(len(df_past)):
        row = { 'index': df_past['index'].iloc[i],'DFT': df_ref['energy_corrected_per_atom'].loc[df_past['index'].iloc[i]], 'Model': df_model[df_model['index'] == df_past['index'].iloc[i]]['energy_corrected_per_atom'].iloc[0]
               , 'Step': df_past['Step'].iloc[i] }
        rows.append(row)
    df_trainpast = pd.DataFrame(rows)

    steps = sorted(df_trainpast['Step'].unique())
    many = len(steps)
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, 20))  # 20 base colors
    color_map = {cat: colors[i % 20] for i, cat in enumerate(steps)}

    fig, axs = plt.subplots(1,2, figsize=[20,6])

    ax = axs.ravel()

    for i in range(2):
        ax[i].plot(df_ref['energy_corrected_per_atom'], df_model['energy_corrected_per_atom'], 'o', color='brown', label='Complete Trial Data', alpha=0.2)
        ax[i].plot(df_plot['DFT'], df_plot['Model'], 'd', color='brown', label='Selected Training Data', alpha=0.4)
        for st in steps:
            sub = df_trainpast[df_trainpast['Step'] == st]
            ax[i].plot(sub['DFT'], sub['Model'], 's', color=color_map[st], label=f'Step {st} training data' )
        if i == 1:
            ax[i].plot([-9.5,0.2],[-9.5,0.2],color='black')
            ax[i].set_xlim([-9.5,0.2])
            ax[i].set_ylim([-12.5,2.2])
        else:
            ax[i].plot([-9.5,80],[-9.5,80],color='black')

        ax[i].set_xlabel('DFT energy per atom / eV')
        ax[i].set_ylabel('Model energy per atom / eV')
        ax[i].legend()
        ax[i].grid(True)
    plt.tight_layout()

    plt.savefig( loc + f'Past-ModelvsDFT-energy.png')
    plt.close()

    return

def plot_gracemaker_loss( loc ):
    plt.rcParams.update({'font.size': 16})
    plt.rcParams.update({'legend.fontsize': 14})

    df_train = read_json_to_df(loc + 'training/seed/1/train_metrics.yaml' )
    df_test  = read_json_to_df(loc + 'training/seed/1/test_metrics.yaml'  )

    fig, ax = plt.subplots( figsize=[12,6])

    ax.plot( df_train['epoch'], df_train['total_loss/train'], label='Training set' )
    ax.plot( df_test['epoch'], df_test['total_loss/test'], label='Test set' )
    ax.legend()
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total loss / a.u.')
    ax.grid(True)
    plt.tight_layout()

    plt.savefig( loc + f'Total_loss.png')
    plt.close()

    return

def plot_gracemaker_loss_history( loc, model, step, goalref ):
    plt.rcParams.update({'font.size': 16})
    plt.rcParams.update({'legend.fontsize': 14})

    dataloc = []
    for i in range(step):
        dataloc.append( loc + f'Step_{i+1}/' + model + '/training/seed/1/' )

    df_ref = read_json_to_df( goalref )

    df_train = []
    df_test = []
    lengths = []
    strucs = []
    for i in range(step):
        df_train.append( read_json_to_df( dataloc[i] + 'train_metrics.yaml' ) )
        df_test.append( read_json_to_df( dataloc[i] + 'test_metrics.yaml' ) )
        lengths.append( len(df_train[i]) )
        with open( dataloc[i] + 'log.txt', 'r' ) as file:
            lines = file.readlines()
            for i in lines:
                if re.search('structures found', i ):
                    strucs.append( i.split()[4] )
                    break

    total_length = sum( lengths )
    bounds = np.linspace(0,1,step+1)

    fig, ax = plt.subplots( figsize=[20,8])

    for i in range(step):
        x = np.linspace(bounds[i],bounds[i+1],lengths[i])
        if i > 0:
            ax.axvline( bounds[i], linestyle='--', color='black' )
            ax.plot( x, df_train[i]['total_loss/train'], color='#1f77b4' )
            ax.plot( x, df_test[i]['total_loss/test'], color='#ff7f0e' )
        else:
            ax.plot( x, df_train[i]['total_loss/train'], label='Training set', color='#1f77b4' )
            ax.plot( x, df_test[i]['total_loss/test'], label='Test set', color='#ff7f0e' )
    ax.axhline( [df_ref['total_loss/test'].iloc[-1]], linestyle='--', color='red' )


    ax.legend()
    ax.tick_params(axis='y',
                   which='both',
                   left=True, right=True,
                   labelleft=True, labelright=True)
    ax.set_yscale('log')
    ax.set_xticks(bounds[1:]-(1/(2*step)))
#    ax.set_xticklabels([f'{lengths[i]} | {strucs[i]}' for i in range(len(lengths))])
    ax.set_xticklabels([f'{strucs[i]}' for i in range(len(lengths))])
    ax.set_ylabel('Total loss / a.u.')
#    ax.set_xlabel('# of epochs | # of training structures')
    ax.set_xlabel('# of training structures')
    ax.set_xlim([-0.01,1.01])
    plt.grid(axis='y', which='both')
    plt.tight_layout()

    plt.savefig( loc + f'Step_{step}/' + model + f'/Total_loss.png')
    plt.close()

    return

def plot_metric_history_overview( loc, model, step ):
    plt.rcParams.update({'font.size': 14})
    plt.rcParams.update({'legend.fontsize': 14})
    
    dataloc = []
    logloc = []
    for i in range(step+1):
        dataloc.append( loc + f'Step_{i}/' + model + '/Validation/1_Eval/' )
        logloc.append( loc + f'Step_{i}/' + model + '/training/seed/1/' )
    
    metrics = []
    for i in range(2):
        metrics.append([])
        for j in range(4):
            metrics[i].append([])

    strucs = []
    for j in range(2):
        if j == 0: e = 'Error'
        if j == 1: e = 'Error_sp2sp3'
        for i in range(step+1):
            with open(dataloc[i] + e, 'r') as f:
                lines = f.readlines()
            metrics[j][0].append(  float(lines[0].split()[2]) )
            metrics[j][1].append(  float(lines[0].split()[7]) )
            metrics[j][2].append( float(lines[1].split()[2]) )
            metrics[j][3].append( float(lines[1].split()[7]) )
        
            if j == 0:
                if i == 0:
                    strucs.append(0)
                else:
                    with open( logloc[i] + 'log.txt', 'r' ) as file:
                        lines = file.readlines()
                        for i in lines:
                            if re.search('structures found', i ):
                                strucs.append( int(i.split()[4]) )
                                break
        
    fig, axs = plt.subplots(2,2, figsize=[20,10])
    ax = axs.flatten()
    
    
    for i in range(2):
        for j in range(2):
            comb = i + j*2

            ax[comb].plot( strucs, metrics[i][0+j], 'o-', label='MAE' )
            ax[comb].plot( strucs, metrics[i][2+j], 'o-', label='RMSE' )


            ax[comb].legend()
            ax[comb].tick_params(axis='y',
                           which='both',
                           left=True, right=True,
                           labelleft=True, labelright=True)
            ax[comb].set_yscale('log')
#            ax[comb].set_xticks(np.arange(len(metrics[i][0])))
#            ax[comb].set_xticklabels([f'{strucs[i]}' for i in range(step+1)], fontsize=9)
#            ax[comb].set_xticks(strucs)
#            ax[comb].set_xticklabels([f'{strucs[i]}' for i in range(step+1)], fontsize=9)
            ax[comb].set_xticks([0,200,500,1000,1500,1800])
            ax[comb].set_xticklabels([0,200,500,1000,1500,1800])
            if j == 0:
                ax[comb].set_ylabel('Energy error / meV/at')
            else:
                ax[comb].set_ylabel('Force error / meV/A')
            ax[comb].set_xlabel('Fine-tuning dataset size')
#            ax[comb].grid(axis='y', which='both')
            ax[comb].grid(which='both')
            if i == 0 and j == 0:
                ax[comb].set_title('Complete evaluation set')
            elif i == 1 and j == 0:
                ax[comb].set_title('Only sp2sp3 part of evaluation set')
    plt.tight_layout()    
    
    plt.savefig( loc + f'Step_{step}/' + model + f'/Evaluation_metrics_history_overview.png')
    plt.close()
   
    return

def plot_metric_history_specific( loc, model, step ):
    plt.rcParams.update({'font.size': 14})
    plt.rcParams.update({'legend.fontsize': 14})

    plt.rc('text', usetex=False)

    dataloc = []
    logloc = []
    for i in range(step+1):
        dataloc.append( loc + f'Step_{i}/' + model + '/Validation/1_Eval/' )
        logloc.append( loc + f'Step_{i}/' + model + '/training/seed/1/' )

    metrics = []
    for i in range(2):
        metrics.append([])
        for j in range(4):
            metrics[i].append([])

    strucs = []
    for j in range(2):
        if j == 0: e = 'Error'
        if j == 1: e = 'Error_sp2sp3'
        for i in range(step+1):
            with open(dataloc[i] + e, 'r') as f:
                lines = f.readlines()
            metrics[j][0].append(  float(lines[0].split()[2]) )
            metrics[j][1].append(  float(lines[0].split()[7]) )
            metrics[j][2].append( float(lines[1].split()[2]) )
            metrics[j][3].append( float(lines[1].split()[7]) )

            if j == 0:
                if i == 0:
                    strucs.append(0)
                else:
                    with open( logloc[i] + 'log.txt', 'r' ) as file:
                        lines = file.readlines()
                        for i in lines:
                            if re.search('structures found', i ):
                                strucs.append( int(i.split()[4]) )
                                break

    fig, ax = plt.subplots(figsize=[10,5])
    #ax = axs.flatten()


    for i in range(1):
        for j in range(1):
            comb = i + j*2
            ax.plot( strucs, metrics[1][0], 'o-', label='Energy / meV/at' )
            ax.plot( strucs, metrics[1][1], 'o-', label='Forces / meV/Å' )


            ax.legend()
            ax.tick_params(axis='y',
                           which='both',
                           left=True, right=True,
                           labelleft=True, labelright=True)
            ax.set_yscale('log')
            ax.set_xticks([0,200,500,1000,1500,1800])
            ax.set_xticklabels([0,200,500,1000,1500,1800])
            ax.set_yticks([6e2,2e2,1e2,5e1,2e1])
            ax.set_yticklabels([r'$6\times10^{2}$',r'$2\times10^{2}$',r'$10^{2}$',r'$5\times10^{1}$',r'$2\times10^{1}$'])
            ax.set_ylabel('MAE / a.u.')
            ax.set_xlabel('Fine-tuning data size')
            ax.grid(which='both')

    plt.savefig( loc + f'Step_{step}/' + model + f'/Evaluation_metrics_history_spicific.png')
    plt.close()

    return

def read_json_to_df(data):
    rows = []
    with open(data, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('-'):
                line = line[1:]
            if line:
                row = json.loads(line)
                rows.append(row)

    df = pd.DataFrame(rows)

    return df

def start_metric_plotting(loc,model,step):
    subp = Process(target=wait_plot_metrics, args=(loc,model,step,))
    subp.daemon = True
    subp.start()
    
def wait_for_file(filepath):
    file = Path(filepath)
    while not file.exists():
        time.sleep(10)
    time.sleep(1)
    return
    loc + f'Step_{i+1}/' + model + '/training/seed/1/' 
def wait_plot_metrics(baseloc,model,step):
    wait_for_file(baseloc+f'Step_{step}/{model}/Validation/1_Eval/Error')
    wait_for_file(baseloc+f'Step_{step}/{model}/Validation/1_Eval/Error_sp2sp3')
    plot_metric_history_overview(baseloc,model,step)
    plot_metric_history_specific(baseloc,model,step)
