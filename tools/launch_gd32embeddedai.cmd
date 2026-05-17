@echo off
setlocal

set "TOOL_DIR=E:\AI_Workspace\MicroDefect-AI\external\GD32EmbeddedAI_V1.2.0.39432"
set "EXE=%TOOL_DIR%\GD32EmbeddedAI.exe"
set "WORKSPACE=E:\AI_Workspace\MicroDefect-AI\external\GD32EmbeddedAI-workspace"
set "LAUNCHER_DLL=%TOOL_DIR%\plugins\org.eclipse.equinox.launcher.win32.win32.x86_64_1.2.800.v20231003-1442\eclipse_11802.dll"
set "JAVA_W=%TOOL_DIR%\plugins\org.eclipse.justj.openjdk.hotspot.jre.full.win32.x86_64_17.0.10.v20240120-1143\jre\bin\javaw.exe"

if not exist "%EXE%" (
    echo [ERROR] Cannot find GD32EmbeddedAI.exe:
    echo %EXE%
    pause
    exit /b 1
)

if not exist "%LAUNCHER_DLL%" (
    echo [ERROR] Cannot find Eclipse launcher companion DLL:
    echo %LAUNCHER_DLL%
    echo Restore it from the GD32EmbeddedAI zip or the CIMC kit software package.
    pause
    exit /b 1
)

if not exist "%JAVA_W%" (
    echo [ERROR] Cannot find bundled Java runtime:
    echo %JAVA_W%
    echo Restore the JRE bin files from the GD32EmbeddedAI zip or the CIMC kit software package.
    pause
    exit /b 1
)

if not exist "%WORKSPACE%" (
    mkdir "%WORKSPACE%"
)

pushd "%TOOL_DIR%"

start "" /D "%TOOL_DIR%" "%EXE%" -data "%WORKSPACE%"

popd
endlocal
