"""
WandB Sweep Configuration and Runner for TCN Dendritic Learning
================================================================
4-Phase Sweep Strategy for Fair Comparison:
1. baseline       -> Sweep training params (lr, batch, etc.)
2. baseline_pai    -> Fix training params (from Ph1), sweep PAI params
3. compressed     -> Fix training params (from Ph1), sweep width
4. compressed_pai -> Fix training params & width (from Ph3), sweep PAI params

Usage:
    # Initialize and run a specific phase
    python wandb_sweep.py --strategy baseline --count 20
    
    # Save best params after a phase (manual step or via dashboard)
    # Then run next phase:
    python wandb_sweep.py --strategy baseline_pai --count 20
"""

import os
import sys
import json
import wandb
import yaml
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from main import ETTm2Dataset, run_baseline_experiment, run_pai_experiment

# Hardcoded PAI Credentials
os.environ['PAIEMAIL'] = 'hacker@perforatedai.com'
os.environ['PAITOKEN'] = 'InJ9BjZSB+B+l30bmSzhqOwsXxOx0NRKAe8dtdAqdQcT/pKjmme1fqB1zrnCd5CWNrhJm40PVjaDbIrjR5xU+q2uhcUWX8gk2Kb2lHjafkUnizPXyP+yckbv+UxlU25ZlrvC3XlLu/AZdVKJE7Eov9+4c76sKe2hbRnH1fny2xIPYmy2/m/sY1gxXbhPtTa1mtxk2EgLeo5pRu/eL/7pSXWmEoRmvVorgQEJzt1VYOZyp0vP4bLxF72tOgSjXGBO8SHHcN16CbOVJuIEm3jmEc/AfPyyB+G4TEqhH7UZ0W2R/bnXtNberKqF2bQTuyT26etQw6NEMoXwuugDcrBXEw=='

# File to store best parameters between phases
RESULTS_FILE = 'results/sweep_best_params.json'

# =============================================================================
# Sweep Configuration Strategies
# =============================================================================

SWEEP_STRATEGIES = {
    # PHASE 1: Baseline Training Parameters
    'baseline': {
        'name': 'Phase 1: Baseline Optimization',
        'description': 'Sweep optimal training hyperparameters for full model',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'val/mae', 'goal': 'minimize'},
            'parameters': {
                # Sweep these
                'lr': {'values': [0.0001, 0.0005, 0.001, 0.002]},
                'batch_size': {'values': [16, 32, 64]},
                'hidden_size': {'values': [48, 64, 96, 128]},
                'patience': {'values': [10, 15, 20]},
                
                # Fixed
                'epochs': {'value': 200},
                'num_channels': {'value': [32, 64, 64]}, # passed as specific arg logic later
                'width_multiplier': {'value': 1.0},
                'experiment_type': {'value': 'baseline'}
            }
        }
    },
    
    # PHASE 2: Baseline + PAI
    'baseline_pai': {
        'name': 'Phase 2: Baseline PAI Optimization',
        'description': 'Sweep PAI params using BEST training params from Phase 1',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'val/mae', 'goal': 'minimize'},
            'parameters': {
                # PAI Sweep
                'max_dendrites': {'values': [1, 2, 3, 4]},
                'patience_dendrite': {'values': [6, 8, 10, 12]},
                'n_epochs_to_switch': {'values': [8, 10, 12, 14]},
                'p_epochs_to_switch': {'values': [6, 8, 10]},
                'improvement_threshold': {'values': [0.0005, 0.001, 0.002, 0.005]},
                'initial_history_after_switches': {'values': [1, 2, 3]},
                'initial_correlation_batches': {'values': [30, 40, 50]},
                
                # Fixed
                'experiment_type': {'value': 'baseline_pai'}
                # Note: Training params (lr, etc.) will be loaded from JSON
            }
        }
    },
    
    # PHASE 3: Compressed
    'compressed': {
        'name': 'Phase 3: Compressed Optimization',
        'description': 'Sweep compression width using BEST training params from Phase 1',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'val/mae', 'goal': 'minimize'},
            'parameters': {
                # Sweep Width Only
                'compressed_width': {'values': [0.4, 0.5, 0.6, 0.7]},
                
                # Fixed
                'experiment_type': {'value': 'compressed'}
                # Note: Training params (lr, etc.) will be loaded from JSON (Phase 1)
            }
        }
    },
    
    # PHASE 4: Compressed + PAI
    'compressed_pai': {
        'name': 'Phase 4: Compressed PAI Optimization',
        'description': 'Sweep PAI params using BEST training/width from Phase 3',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'val/mae', 'goal': 'minimize'},
            'parameters': {
                # PAI Sweep (Same as Phase 2)
                'max_dendrites': {'values': [1, 2, 3, 4]},
                'patience_dendrite': {'values': [6, 8, 10, 12]},
                'n_epochs_to_switch': {'values': [8, 10, 12, 14]},
                'p_epochs_to_switch': {'values': [6, 8, 10]},
                'improvement_threshold': {'values': [0.0005, 0.001, 0.002, 0.005]},
                'initial_history_after_switches': {'values': [1, 2, 3]},
                'initial_correlation_batches': {'values': [30, 40, 50]},
                
                # Fixed
                'experiment_type': {'value': 'compressed_pai'}
                # Note: Training params & width will be loaded from JSON (Phase 3)
            }
        }
    }
}

def load_best_params():
    """Load best parameters from previous phases."""
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, 'r') as f:
            return json.load(f)
    return {}

def get_params_for_run(config, experiment_type):
    """
    Combine sweep config params with inherited inherited best params.
    Prioritizes: 1. Current Sweep Config, 2. Inherited JSON, 3. Defaults
    """
    saved_params = load_best_params()
    
    # Defaults
    final_params = {
        'lr': 0.001, 'batch_size': 32, 'hidden_size': 64, 'patience': 15,
        'epochs': 200, 'num_channels': [32, 64, 64], 'compressed_width': 0.5,
        'max_dendrites': 2, 'patience_dendrite': 10, 'seed': 42,
        'n_epochs_to_switch': 10, 'p_epochs_to_switch': 8,
        'improvement_threshold': 0.001, 'initial_history_after_switches': 2,
        'initial_correlation_batches': 40
    }
    
    # PHASE inheritance logic
    if experiment_type == 'baseline':
        # Pure sweep, just defaults + config
        pass
        
    elif experiment_type == 'baseline_pai':
        # Inherit training params from Phase 1
        if 'baseline' in saved_params:
            print(f"Loading Phase 1 params: {saved_params['baseline']}")
            final_params.update(saved_params['baseline'])
            
    elif experiment_type == 'compressed':
        # Inherit training params from Phase 1
        if 'baseline' in saved_params:
            print(f"Loading Phase 1 params for Compressed: {saved_params['baseline']}")
            final_params.update(saved_params['baseline'])
            
    elif experiment_type == 'compressed_pai':
        # Inherit training params AND width from Phase 3
        if 'compressed' in saved_params:
            print(f"Loading Phase 3 params: {saved_params['compressed']}")
            final_params.update(saved_params['compressed'])
        elif 'baseline' in saved_params:
             # Fallback if phase 3 not run, but phase 1 was
            print("Warning: Phase 3 params not found, using Phase 1 defaults")
            final_params.update(saved_params['baseline'])

    # Override with current sweep config
    for key, value in config.items():
        if not key.startswith('_'): # Skip wandb internal keys
            final_params[key] = value
            
    return final_params

def train_with_sweep():
    """Train a single model with WandB sweep parameters."""
    wandb.init()
    config = wandb.config
    
    # Determine experiment type
    exp_type = config.get('experiment_type', 'baseline')
    
    # Resolve parameters (Defaults < Saved < Sweep)
    params = get_params_for_run(config, exp_type)
    
    # Setup Args object
    class Args:
        pass
    args = Args()
    
    # Map params to args
    for k, v in params.items():
        setattr(args, k, v)
        
    # Hardcoded/System args
    args.data_dir = 'ETTm2'
    args.seq_len = 96
    args.pred_len = 24
    args.save_dir = 'results/sweeps'
    args.log_interval = 20  # Less logging for sweeps
    args.use_wandb = True
    args.pai_graphs = False # Disable graphs for speed/storage
    
    # WandB Info
    args.wandb_project = wandb.run.project
    args.wandb_entity = wandb.run.entity
    args.wandb_run_name = wandb.run.name
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Data
    try:
        df_x = pd.read_csv(f'{args.data_dir}/df_x.csv')
        df_y = pd.read_csv(f'{args.data_dir}/df_y.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    train_dataset = ETTm2Dataset(df_x, df_y, args.seq_len, args.pred_len, split='train')
    val_dataset = ETTm2Dataset(df_x, df_y, args.seq_len, args.pred_len, split='val')
    test_dataset = ETTm2Dataset(df_x, df_y, args.seq_len, args.pred_len, split='test')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"\n{'='*40}")
    print(f"Running Sweep: {exp_type}")
    print(f"Params: LR={args.lr}, BS={args.batch_size}, Hidden={args.hidden_size}")
    if 'pai' in exp_type:
        print(f"PAI: MaxD={args.max_dendrites}, Pat={args.patience_dendrite}, N_Ep={args.n_epochs_to_switch}")
    print(f"{'='*40}")

    # Run correct experiment function
    if 'pai' in exp_type:
        results = run_pai_experiment(
            args, train_loader, val_loader, test_loader, device,
            width_multiplier=args.width_multiplier if 'compressed' not in exp_type else args.compressed_width,
            experiment_name=f"{exp_type}_sweep",
            use_wandb=True
        )
    else:
        results = run_baseline_experiment(
            args, train_loader, val_loader, test_loader, device,
            width_multiplier=args.width_multiplier if 'compressed' not in exp_type else args.compressed_width,
            experiment_name=f"{exp_type}_sweep",
            use_wandb=True
        )

    # Log extended metrics to help choice
    wandb.log({
        'final_mae': results['test_mae'], # use test set for final ranking? usually val is cleaner for selection
        'best_val_mae': results['best_val_mae']
    })

def start_sweep_agent(sweep_id=None, count=20, strategy='baseline'):
    if sweep_id is None:
        if strategy not in SWEEP_STRATEGIES:
            print(f"Unknown strategy: {strategy}. Available: {list(SWEEP_STRATEGIES.keys())}")
            return
            
        sweep_config = SWEEP_STRATEGIES[strategy]['config']
        print(f"Initializing sweep for strategy: {strategy}")
        print(f"Description: {SWEEP_STRATEGIES[strategy]['description']}")
        
        sweep_id = wandb.sweep(sweep_config, project='tcn-dendritic-learning')
        print(f"Sweep ID: {sweep_id}")
    
    print(f"Starting agent for {count} runs...")
    wandb.agent(sweep_id, function=train_with_sweep, count=count)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--strategy', type=str, default='baseline', 
                      choices=list(SWEEP_STRATEGIES.keys()), help='Sweep phase to run')
    parser.add_argument('--count', type=int, default=20, help='Number of runs')
    parser.add_argument('--sweep_id', type=str, default=None, help='Attach to existing sweep')
    parser.add_argument('--init_only', action='store_true', help='Just create sweep ID')
    
    args = parser.parse_args()
    
    if args.init_only:
        start_sweep_agent(count=0, strategy=args.strategy)
    else:
        start_sweep_agent(args.sweep_id, args.count, args.strategy)
