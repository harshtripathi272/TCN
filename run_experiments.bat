@echo off
REM ============================================================================
REM ETTm2 Time-Series Forecasting with Perforated AI Dendritic Learning
REM ============================================================================
REM This script runs all experiments for the hackathon project.
REM 
REM Before running, set your PAI credentials:
REM   set PAIEMAIL=your_email@example.com
REM   set PAITOKEN=your_token_here
REM ============================================================================

echo ============================================
echo PAI Dendritic Learning - ETTm2 Forecasting
echo ============================================

REM Check if PAI credentials are set
if "%PAIEMAIL%"=="" (
    echo WARNING: PAIEMAIL not set. PAI paid features may not work.
    echo Set it with: set PAIEMAIL=your_email
)
if "%PAITOKEN%"=="" (
    echo WARNING: PAITOKEN not set. PAI paid features may not work.
    echo Set it with: set PAITOKEN=your_token
)

REM Install PAI library from local repo
echo.
echo Installing Perforated AI library...
pip install -e PAI_repo

REM Install other requirements
echo.
echo Installing requirements...
pip install -r requirements.txt

REM Run all experiments
echo.
echo ============================================
echo Running All Experiments
echo ============================================
python main.py ^
    --data_dir ETTm2 ^
    --seq_len 96 ^
    --pred_len 24 ^
    --hidden_size 64 ^
    --num_channels 32 64 64 ^
    --compressed_width 0.5 ^
    --epochs 200 ^
    --batch_size 32 ^
    --lr 0.001 ^
    --patience 15 ^
    --max_dendrites 5 ^
    --patience_dendrite 10 ^
    --experiments baseline baseline_pai compressed compressed_pai ^
    --save_dir results ^
    --log_interval 10 ^
    --seed 42

echo.
echo ============================================
echo Experiments Complete!
echo Results saved to: results/
echo ============================================
pause
