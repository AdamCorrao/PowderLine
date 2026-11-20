@echo on
setlocal
call javac --release 21 -encoding UTF-8 -d classes src\org\powderline\maud\MemoryPreferencesFactory.java
if errorlevel 1 exit 1
if not exist "%PREFIX%\share\powderline" mkdir "%PREFIX%\share\powderline"
rem A fixed entry date keeps the jar's bytes independent of the build time.
call jar --create --date=2026-01-01T00:00:00Z --file "%PREFIX%\share\powderline\powderline-maud-preferences.jar" -C classes .
if errorlevel 1 exit 1
