@echo off
REM ============================================================
REM  高分辨率重训 (128x192)  —— 页面文件生效后运行
REM
REM  用法: 双击本文件, 或在 cmd 中运行
REM  说明: batch=2 + accum=4 => 有效 batch=8 (与之前一致)
REM        预计耗时 ~3 小时 (10 线程)
REM ============================================================
cd /d D:\ai4fushi\diffusion_demo
echo ============================================
echo  页面文件状态检查
echo ============================================
powershell -NoProfile -Command "Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue | Select-Object Name,AllocatedBaseSize | Format-List"
echo.
echo ============================================
echo  开始训练 128x192 (3000 步)
echo  中断可随时用 --resume 继续
echo ============================================
python -u train.py --steps 3000 --batch 2 --accum 4 --threads 10 --lr 2e-4 --ema 0.995 --save-every 500 --height 128 --width 192 --base 64 --attn-res 32 --out checkpoints_hires
echo.
echo 训练结束
pause
