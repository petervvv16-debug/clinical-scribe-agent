set scriptPath to POSIX path of (path to me)
set projectDir to do shell script "dirname \"$(dirname " & quoted form of scriptPath & ")\""
set launcherScript to projectDir & "/launcher.py"
set pythonBin to projectDir & "/venv/bin/python"
set logFile to "/tmp/clinical_scribe_agent.log"

do shell script "if ! /usr/bin/pgrep -f " & quoted form of launcherScript & " >/dev/null 2>&1; then cd " & quoted form of projectDir & " && nohup " & quoted form of pythonBin & " " & quoted form of launcherScript & " > " & quoted form of logFile & " 2>&1 & fi"
