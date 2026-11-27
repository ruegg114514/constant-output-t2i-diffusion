@echo off
REM ============================================================
REM  续训 128x192 (若上次被中断)
REM ============================================================
cd /d D:\ai4fushi\diffusion_demo
python -u train.py --steps 3000 --batch 2 --accum 4 --threads 10 --lr 2e-4 --ema 0.995 --save-every 500 --height 128 --width 192 --base 64 --attn-res 32 --out checkpoints_hires --resume checkpoints_hires\model.pt
pause
