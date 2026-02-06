"""
WandB Sweep Configuration and Runner for TCN Dendritic Learning
================================================================
Enhanced sweep runner with parameter efficiency scoring and multiple strategies.

Strategies:
- aggressive: Target < 250K params, prioritize compression
- balanced: Target < 400K params, balance performance and size
- minimal_growth: Focus on limiting dendrite additions

Usage:
    # Initialize and run balanced sweep (recommended)
    python wandb_sweep.py --count 20 --strategy balanced
    
    # Run aggressive compression sweep
    python wandb_sweep.py --count 15 --strategy aggressive
    
    # Continue existing sweep
    python wandb_sweep.py --sweep_id <YOUR_ID> --count 10
    
    # Use YAML config directly
    wandb sweep sweep_configs/balanced.yaml
    wandb agent <sweep_id>
"""

import os
import sys
import os
import sys
import wandb
import yaml

# Hardcoded PAI Credentials
os.environ['PAIEMAIL'] = 'hacker@perforatedai.com'
os.environ['PAITOKEN'] = 'InJ9BjZSB+B+l30bmSzhqOwsXxOx0NRKAe8dtdAqdQcT/pKjmme1fqB1zrnCd5CWNrhJm40PVjaDbIrjR5xU+q2uhcUWX8gk2Kb2lHjafkUnizPXyP+yckbv+UxlU25ZlrvC3XlLu/AZdVKJE7Eov9+4c76sKe2hbRnH1fny2xIPYmy2/m/sY1gxXbhPtTa1mtxk2EgLeo5pRu/eL/7pSXWmEoRmvVorgQEJzt1VYOZyp0vP4bLxF72tOgSjXGBO8SHHcN16CbOVJuIEm3jmEc/AfPyyB+G4TEqhH7UZ0W2R/bnXtNberKqF2bQTuyT26etQw6NEMoXwuugDcrBXEw=='

# Import main training functions
from main import main
import argparse

# =============================================================================
# Sweep Configuration Strategies
# =============================================================================

# Baseline reference values (from your results)
BASELINE_PARAMS = 445336
BASELINE_VAL_MAE = 0.1287
BASELINE_TEST_MAE = 0.1889

SWEEP_STRATEGIES = {
    'aggressive': {
        'name': 'Aggressive Compression',
        'param_budget': 250000,
        'description': 'Target < 250K params with minimal dendrites',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'efficiency_score', 'goal': 'minimize'},
            'parameters': {
                'hidden_size': {'values': [32, 48, 64]},
                'compressed_width': {'values': [0.3, 0.35, 0.4, 0.45]},
                'lr': {'distribution': 'log_uniform_values', 'min': 0.0005, 'max': 0.005},
                'batch_size': {'values': [32, 64]},
                'max_dendrites': {'values': [1, 2]},
                'patience_dendrite': {'values': [10, 12, 15]},
                'improvement_threshold': {'distribution': 'log_uniform_values', 'min': 0.001, 'max': 0.005},
                'param_budget': {'value': 250000},
                'seq_len': {'value': 96},
                'pred_len': {'value': 24},
                'epochs': {'value': 150},
                'patience': {'value': 15},
                'seed': {'value': 42},
                'data_dir': {'value': 'ETTm2'},
                'save_dir': {'value': 'results'},
                'log_interval': {'value': 10}
            }
        }
    },
    'balanced': {
        'name': 'Balanced Optimization',
        'param_budget': 400000,
        'description': 'Target < 400K params with moderate dendrites',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'efficiency_score', 'goal': 'minimize'},
            'parameters': {
                'hidden_size': {'values': [48, 64, 96]},
                'compressed_width': {'values': [0.4, 0.5, 0.6]},
                'lr': {'distribution': 'log_uniform_values', 'min': 0.0003, 'max': 0.005},
                'batch_size': {'values': [32, 64]},
                'max_dendrites': {'values': [2, 3, 4]},
                'patience_dendrite': {'values': [8, 10, 12]},
                'improvement_threshold': {'distribution': 'log_uniform_values', 'min': 0.0005, 'max': 0.003},
                'param_budget': {'value': 400000},
                'seq_len': {'value': 96},
                'pred_len': {'value': 24},
                'epochs': {'value': 150},
                'patience': {'value': 15},
                'seed': {'value': 42},
                'data_dir': {'value': 'ETTm2'},
                'save_dir': {'value': 'results'},
                'log_interval': {'value': 10}
            }
        }
    },
    'minimal_growth': {
        'name': 'Minimal Growth',
        'param_budget': 400000,
        'description': 'Limit dendrite additions with strict thresholds',
        'config': {
            'method': 'bayes',
            'metric': {'name': 'efficiency_score', 'goal': 'minimize'},
            'parameters': {
                'hidden_size': {'values': [64, 96, 128]},
                'compressed_width': {'values': [0.5, 0.6, 0.7]},
                'lr': {'distribution': 'log_uniform_values', 'min': 0.0003, 'max': 0.003},
                'batch_size': {'values': [32, 64]},
                'max_dendrites': {'values': [1, 2, 3]},
                'patience_dendrite': {'values': [12, 15, 18]},
                'improvement_threshold': {'distribution': 'log_uniform_values', 'min': 0.002, 'max': 0.01},
                'param_budget': {'value': 400000},
                'seq_len': {'value': 96},
                'pred_len': {'value': 24},
                'epochs': {'value': 150},
                'patience': {'value': 15},
                'seed': {'value': 42},
                'data_dir': {'value': 'ETTm2'},
                'save_dir': {'value': 'results'},
                'log_interval': {'value': 10}
            }
        }
    }
}


def calculate_efficiency_score(val_mae, final_params, param_budget):
    """
    Calculate efficiency score that penalizes parameter growth exceeding budget.
    
    Formula: efficiency_score = val_mae * (1 + penalty)
    Where penalty = max(0, (final_params - budget) / budget)
    
    This means:
    - If params <= budget: score = val_mae (no penalty)
    - If params > budget: score increases proportionally
    
    Example:
    - val_mae=0.13, params=350K, budget=400K → score=0.13 (no penalty)
    - val_mae=0.13, params=500K, budget=400K → score=0.13*(1+0.25)=0.1625
    """
    if final_params <= param_budget:
        penalty = 0
    else:
        penalty = (final_params - param_budget) / param_budget
    
    efficiency_score = val_mae * (1 + penalty)
    return efficiency_score, penalty


def train_with_sweep():
    """Train a single model with WandB sweep parameters."""
    
    # Initialize WandB run
    wandb.init()
    
    # Get sweep parameters
    config = wandb.config
    
    # Import required modules
    import torch
    import numpy as np
    from torch.utils.data import DataLoader
    import pandas as pd
    from main import ETTm2Dataset, run_pai_experiment
    
    # Build args for experiment
    class Args:
        pass
    
    args = Args()
    
    # Data parameters
    args.data_dir = config.data_dir
    args.seq_len = config.seq_len
    args.pred_len = config.pred_len
    
    # Model parameters
    args.hidden_size = config.hidden_size
    args.num_channels = [32, 64, 64]  # Fixed TCN architecture
    args.compressed_width = config.compressed_width
    
    # Training parameters
    args.epochs = config.epochs
    args.batch_size = config.batch_size
    args.lr = config.lr
    args.patience = config.patience
    
    # PAI parameters
    args.max_dendrites = config.max_dendrites
    args.patience_dendrite = config.patience_dendrite
    args.improvement_threshold = config.improvement_threshold
    
    # Get param budget
    param_budget = getattr(config, 'param_budget', 400000)
    
    # WandB parameters
    args.use_wandb = True
    args.wandb_project = wandb.run.project
    args.wandb_entity = wandb.run.entity
    args.wandb_run_name = wandb.run.name
    args.wandb_tags = ['sweep', 'compressed_pai', f'budget_{param_budget//1000}k']
    args.wandb_notes = (
        f"Sweep: lr={config.lr:.4f}, width={config.compressed_width}, "
        f"dendrites={config.max_dendrites}, budget={param_budget//1000}k"
    )
    
    # Experiment control
    args.experiments = ['compressed_pai']
    # Use a FIXED save_dir - PAI creates complex nested paths internally
    # Using dynamic per-run paths causes directory creation issues
    args.save_dir = 'results/sweeps'
    args.log_interval = config.log_interval
    args.seed = config.seed
    # Disable PAI graph generation during sweeps to avoid directory issues
    # All metrics are still logged to WandB perfectly
    args.pai_graphs = False
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create basic save directory
    # PAI graphs are disabled for sweeps, so we only need the experiment directory
    experiment_name = 'compressed_pai_sweep'
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(f'{args.save_dir}/{experiment_name}', exist_ok=True)

    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    df_x = pd.read_csv(f'{args.data_dir}/df_x.csv')
    df_y = pd.read_csv(f'{args.data_dir}/df_y.csv')
    
    # Create datasets
    train_dataset = ETTm2Dataset(df_x, df_y, args.seq_len, args.pred_len, split='train')
    val_dataset = ETTm2Dataset(df_x, df_y, args.seq_len, args.pred_len, split='val')
    test_dataset = ETTm2Dataset(df_x, df_y, args.seq_len, args.pred_len, split='test')
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Run experiment
    results = run_pai_experiment(
        args, train_loader, val_loader, test_loader, device,
        width_multiplier=args.compressed_width, 
        experiment_name='compressed_pai_sweep',
        use_wandb=True
    )
    
    # Calculate efficiency score
    final_params = results['final_params']
    best_val_mae = results['best_val_mae']
    efficiency_score, penalty = calculate_efficiency_score(best_val_mae, final_params, param_budget)
    
    # Calculate comparison metrics
    params_vs_baseline = (final_params / BASELINE_PARAMS) * 100  # % of baseline params
    mae_vs_baseline = (best_val_mae / BASELINE_VAL_MAE - 1) * 100  # % MAE increase vs baseline
    param_growth_pct = results['param_growth']
    
    # Log final sweep metrics
    wandb.log({
        # Primary efficiency metric
        'efficiency_score': efficiency_score,
        'efficiency_penalty': penalty,
        
        # Performance metrics
        'best_val_mae': best_val_mae,
        'best_val_rmse': results['best_val_rmse'],
        'test_mae': results['test_mae'],
        'test_rmse': results['test_rmse'],
        
        # Parameter metrics
        'initial_params': results['initial_params'],
        'final_params': final_params,
        'param_budget': param_budget,
        'param_growth_pct': param_growth_pct,
        'params_vs_baseline_pct': params_vs_baseline,
        'under_budget': int(final_params <= param_budget),
        
        # Dendrite metrics
        'dendrites_added': results['dendrites_added'],
        
        # Comparison to baseline
        'mae_vs_baseline_pct': mae_vs_baseline,
        'beats_baseline': int(best_val_mae <= BASELINE_VAL_MAE),
    })
    
    # Update summary
    wandb.run.summary['efficiency_score'] = efficiency_score
    wandb.run.summary['under_budget'] = final_params <= param_budget
    wandb.run.summary['beats_baseline'] = best_val_mae <= BASELINE_VAL_MAE
    wandb.run.summary['params_saved_vs_baseline'] = BASELINE_PARAMS - final_params
    
    print(f"\n{'='*60}")
    print("SWEEP RUN SUMMARY")
    print(f"{'='*60}")
    print(f"  Efficiency Score: {efficiency_score:.4f} (penalty: {penalty:.2%})")
    print(f"  Val MAE: {best_val_mae:.4f} (baseline: {BASELINE_VAL_MAE:.4f})")
    print(f"  Final Params: {final_params:,} (budget: {param_budget:,})")
    print(f"  Under Budget: {'✓' if final_params <= param_budget else '✗'}")
    print(f"  Beats Baseline: {'✓' if best_val_mae <= BASELINE_VAL_MAE else '✗'}")
    print(f"{'='*60}\n")


def load_yaml_config(yaml_path):
    """Load sweep configuration from YAML file."""
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)


def start_sweep_agent(sweep_id=None, count=None, strategy='balanced'):
    """Start a WandB sweep agent."""
    
    if sweep_id is None:
        # Get strategy configuration
        if strategy in SWEEP_STRATEGIES:
            strat = SWEEP_STRATEGIES[strategy]
            sweep_config = strat['config']
            print(f"\n{'='*60}")
            print(f"Strategy: {strat['name']}")
            print(f"Description: {strat['description']}")
            print(f"Param Budget: {strat['param_budget']:,}")
            print(f"{'='*60}\n")
        else:
            # Check if strategy is a YAML file path
            if os.path.exists(strategy):
                sweep_config = load_yaml_config(strategy)
                print(f"Loaded config from: {strategy}")
            else:
                print(f"Unknown strategy: {strategy}")
                print(f"Available: {list(SWEEP_STRATEGIES.keys())}")
                return
        
        # Initialize new sweep
        sweep_id = wandb.sweep(
            sweep_config, 
            project='tcn-dendritic-learning'
        )
        print(f'Initialized sweep: {sweep_id}')
    
    # Run sweep agent
    wandb.agent(sweep_id, function=train_with_sweep, count=count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='WandB Sweep for TCN Dendritic Learning Optimization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Strategies:
  aggressive      - Target < 250K params, minimal dendrites
  balanced        - Target < 400K params, moderate dendrites (recommended)
  minimal_growth  - Limit dendrite growth with strict thresholds

Examples:
  python wandb_sweep.py --count 20 --strategy balanced
  python wandb_sweep.py --count 15 --strategy aggressive
  python wandb_sweep.py --sweep_id abc123 --count 10
  python wandb_sweep.py --strategy sweep_configs/custom.yaml --count 5
        """
    )
    parser.add_argument('--sweep_id', type=str, default=None, 
                        help='Existing sweep ID to continue')
    parser.add_argument('--count', type=int, default=20, 
                        help='Number of sweep runs to execute')
    parser.add_argument('--strategy', type=str, default='balanced',
                        choices=['aggressive', 'balanced', 'minimal_growth'],
                        help='Sweep strategy (or path to YAML config)')
    parser.add_argument('--init_only', action='store_true',
                        help='Only initialize sweep, do not run agent')
    parser.add_argument('--list_strategies', action='store_true',
                        help='List available strategies and exit')
    
    args = parser.parse_args()
    
    if args.list_strategies:
        print("\nAvailable Sweep Strategies:")
        print("="*60)
        for name, strat in SWEEP_STRATEGIES.items():
            print(f"\n{name}:")
            print(f"  {strat['description']}")
            print(f"  Param Budget: {strat['param_budget']:,}")
        print()
        sys.exit(0)
    
    if args.init_only:
        # Get strategy configuration
        strat = SWEEP_STRATEGIES.get(args.strategy, SWEEP_STRATEGIES['balanced'])
        sweep_config = strat['config']
        
        # Initialize and print sweep ID
        sweep_id = wandb.sweep(
            sweep_config, 
            project='tcn-dendritic-learning'
        )
        print(f'\n{"="*60}')
        print(f'Sweep initialized: {strat["name"]}')
        print(f'{"="*60}')
        print(f'Sweep ID: {sweep_id}')
        print(f'\nTo run agents:')
        print(f'  wandb agent {sweep_id}')
        print(f'  or')
        print(f'  python wandb_sweep.py --sweep_id {sweep_id} --count 20')
    else:
        start_sweep_agent(args.sweep_id, args.count, args.strategy)
