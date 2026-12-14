@echo off
chcp 65001 > nul
title Face Emotion Detector - GapGPT

echo ======================================================
echo       در حال آماده‌سازی و اجرای برنامه تشخیص احساسات
echo ======================================================
echo.

:: 1. بررسی فعال بودن venv (در صورت وجود venv یا .venv فعال می‌شود)
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
)

:: 2. بررسی نصب بودن پکیج‌ها (در صورت نیاز نصب می‌کند)
echo در حال بررسی کتابخانه‌ها...
python -c "import deepface, cv2, PIL, arabic_reshaper, bidi" >nul 2>&1
if %errorlevel% neq 0 (
    echo پکیج‌های لازم در حال نصب هستند، لطفاً صبور باشید...
    pip install deepface opencv-python pillow arabic-reshaper python-bidi tf-keras
)

echo.
echo برنامه در حال اجرا است...
echo (برای بستن وبکم کلید q را روی پنجره وبکم بزنید)
echo.

:: 3. اجرای فایل پایتون
python webcam_emotion_fa.py

:: 4. پایان و پیام اتمام
echo.
echo برنامه متوقف شد.
pause
