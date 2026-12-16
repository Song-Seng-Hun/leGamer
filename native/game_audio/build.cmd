@echo off
setlocal
call "%LEGAMER_MSVC_ENV%" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /O2 /W4 /EHsc /MT "%LEGAMER_AUDIO_SOURCE%" ole32.lib mmdevapi.lib /Fe:"%LEGAMER_AUDIO_OUTPUT%"
