set "TORCH_INSTALL_DIR="
if /i "%VSCMD_ARG_TGT_ARCH%"=="arm64" (
    for /f "delims=" %%i in ('python -c "import torch; print(torch.__path__[0])"') do set "TORCH_INSTALL_DIR=%%i"
    if not defined TORCH_INSTALL_DIR exit /b 1
) else (
    call %SCRIPT_HELPERS_DIR%\setup_pytorch_env.bat
    if errorlevel 1 exit /b 1
    set "TORCH_INSTALL_DIR=%TMP_DIR_WIN%\build\torch"
)

:: Save the current working directory so that we can go back there
set CWD=%cd%

set "CPP_TESTS_DIR=%TORCH_INSTALL_DIR%\bin"
set "PATH=%TORCH_INSTALL_DIR%\lib;%PATH%"

if not exist "%CPP_TESTS_DIR%\test_api.exe" (
    echo ERROR: Missing test_api.exe. Build with BUILD_TEST=1 and INSTALL_TEST=1. >&2
    exit /b 1
)
if not exist "%TORCH_INSTALL_DIR%\test\*.exe" (
    echo ERROR: Missing LibTorch test executables. Build with BUILD_TEST=1 and INSTALL_TEST=1. >&2
    exit /b 1
)

set TORCH_CPP_TEST_MNIST_PATH=%CWD%\test\cpp\api\mnist
python tools\download_mnist.py --quiet -d %TORCH_CPP_TEST_MNIST_PATH%
if errorlevel 1 exit /b 1

python test\run_test.py --cpp --verbose -i cpp/test_api
if errorlevel 1 exit /b 1
if not errorlevel 0 exit /b 1

cd /d "%TORCH_INSTALL_DIR%\test"
if errorlevel 1 exit /b 1

:: Enable delayed variable expansion to make the list
setlocal enabledelayedexpansion
set EXE_LIST=
for /r "." %%a in (*.exe) do (
  if "%%~na" == "c10_intrusive_ptr_benchmark" (
    @REM NB: This is not a gtest executable file, thus couldn't be handled by
    @REM pytest-cpp and is excluded from test discovery by run_test
    call "%%~fa"
    if errorlevel 1 goto fail
    if not errorlevel 0 goto fail
  ) else (
    if "%%~na" == "verify_api_visibility" (
      @REM Skip verify_api_visibility as it is a compile-level test
    ) else (
      set EXE_LIST=!EXE_LIST! cpp/%%~na
    )
  )
)

cd /d "%CWD%"
if errorlevel 1 exit /b 1
set "CPP_TESTS_DIR=%TORCH_INSTALL_DIR%\test"

:: Run python test\run_test.py on the list
set NO_TD=True && python test\run_test.py --cpp --verbose -i !EXE_LIST!
if errorlevel 1 goto fail
if not errorlevel 0 goto fail

goto :eof

:eof
exit /b 0

:fail
exit /b 1
