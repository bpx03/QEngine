; QEngine for Windows: per-user NSIS installer (no admin rights, no system changes, no PATH edit).
; Built by build_package.sh:  makensis -DVERSION=<v> -DSRCDIR=<staged package folder> -DOUTFILE=<setup.exe> installer.nsi
; Pages: licence, graphics-card check (installer_gpucheck.ps1; an unsupported card is explained and the user may cancel
; or still install), install folder, models folder, files, finish ("Launch QEngine" checked). Shortcuts: "QEngine" on
; the desktop and in the Start menu open the panel (pythonw, no console window); the console tools are in
; Start menu > QEngine > Tools. The models folder goes to HKCU\Software\QEngine ModelsDir and, on a first install, to
; %LOCALAPPDATA%\QEngine\settings.json (an existing settings file is kept).
; The uninstaller closes the panel, stops a running llama-swap (qengine stop), removes only the folders and files it
; installed, and keeps %LOCALAPPDATA%\QEngine (settings, generated config, logs) and every model folder.

!ifndef VERSION
  !error "VERSION is not defined (-DVERSION=...)"
!endif
!ifndef SRCDIR
  !error "SRCDIR is not defined (-DSRCDIR=...)"
!endif
!ifndef GPUCHECK
  !define GPUCHECK "installer_gpucheck.ps1"
!endif
!ifndef OUTFILE
  !define OUTFILE "QEngine-${VERSION}-win-x64-setup.exe"
!endif

Unicode true
SetCompressor /SOLID lzma
SetCompressorDictSize 64
ManifestDPIAware true
RequestExecutionLevel user

Name "QEngine ${VERSION}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\QEngine"
InstallDirRegKey HKCU "Software\QEngine" "InstallDir"
BrandingText "QEngine ${VERSION}"

!include "MUI2.nsh"
!include "nsDialogs.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"
!include "WordFunc.nsh"

Var ModelsDir
Var GpuStatus
Var GpuText
Var GpuInsist
Var BestDrive
Var BestFree
Var Slots
Var SlotR0
Var SlotR1

!define MUI_ICON "${SRCDIR}\panel\qengine.ico"
!define MUI_UNICON "${SRCDIR}\panel\qengine.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Launch QEngine"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchPanel
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\README-WINDOWS.txt"
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Show README-WINDOWS.txt"
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
!insertmacro MUI_PAGE_LICENSE "${SRCDIR}\LICENSE"
Page custom GpuPageCreate GpuPageLeave
!insertmacro MUI_PAGE_DIRECTORY
!define MUI_PAGE_HEADER_TEXT "Models folder"
!define MUI_PAGE_HEADER_SUBTEXT "Where QEngine keeps the models you download."
!define MUI_DIRECTORYPAGE_TEXT_TOP "Models are 20 to 130 GB each. Pick a folder on a drive with plenty of free space (an SSD loads them faster). The QEngine panel downloads them for you, and you can change this folder later in its Settings."
!define MUI_DIRECTORYPAGE_TEXT_DESTINATION "Models folder"
!define MUI_DIRECTORYPAGE_VARIABLE $ModelsDir
!insertmacro MUI_PAGE_DIRECTORY
Page custom SlotsPageCreate SlotsPageLeave
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\QEngine"

; the folders and top-level files the package consists of (install replaces them, uninstall removes only these)
!macro RemovePayload
  RMDir /r "$INSTDIR\build"
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\server"
  RMDir /r "$INSTDIR\launcher"
  RMDir /r "$INSTDIR\panel"
  RMDir /r "$INSTDIR\llama-swap"
  RMDir /r "$INSTDIR\vectors"
  Delete "$INSTDIR\qengine.bat"
  Delete "$INSTDIR\claude-local.bat"
  Delete "$INSTDIR\qetop.bat"
  Delete "$INSTDIR\README-WINDOWS.txt"
  Delete "$INSTDIR\VERSION"
  Delete "$INSTDIR\LICENSE"
!macroend

; the install folder must be new, empty or an earlier QEngine install: the payload folders are replaced on install
; and removed on uninstall, so a folder with other files (D:\, a projects folder) is refused
Function CheckInstDir
  IfFileExists "$INSTDIR\qengine.bat" done
  FindFirst $0 $1 "$INSTDIR\*.*"
  loop:
    StrCmp $1 "" close
    StrCmp $1 "." next
    StrCmp $1 ".." next
    FindClose $0
    MessageBox MB_OK|MB_ICONSTOP "$INSTDIR is not empty and holds no QEngine install. Choose a new or empty folder." /SD IDOK
    Abort
  next:
    FindNext $0 $1
    Goto loop
  close:
    FindClose $0
  done:
FunctionEnd

; ---- default models folder: the last choice, else the fixed drive with the most free space
Function DriveCb
  ${DriveSpace} "$9" "/D=F /S=M" $R0
  ${If} $R0 > $BestFree
    StrCpy $BestFree $R0
    StrCpy $BestDrive $9
  ${EndIf}
  Push $0
FunctionEnd

Function .onInit
  ReadRegStr $Slots HKCU "Software\QEngine" "MaxConversations"
  ${If} $Slots == ""
    StrCpy $Slots "auto"
  ${EndIf}
  ReadRegStr $ModelsDir HKCU "Software\QEngine" "ModelsDir"
  ${If} $ModelsDir == ""
    StrCpy $BestFree 0
    StrCpy $BestDrive ""
    ${GetDrives} "HDD" "DriveCb"
    StrCpy $R1 $WINDIR 3                         ; the system drive, "C:\"
    ${If} $BestDrive == ""
    ${OrIf} $BestDrive == $R1
      StrCpy $ModelsDir "$PROFILE\QEngine\models"
    ${Else}
      StrCpy $R2 $BestDrive 2                    ; "D:"
      StrCpy $ModelsDir "$R2\QEngine\models"
    ${EndIf}
  ${EndIf}
FunctionEnd

; ---- graphics-card page
Function GpuPageCreate
  !insertmacro MUI_HEADER_TEXT "Graphics card" "QEngine runs on NVIDIA RTX 30, 40 and 50 series cards."
  InitPluginsDir
  File "/oname=$PLUGINSDIR\gpucheck.ps1" "${GPUCHECK}"
  nsExec::ExecToStack '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\gpucheck.ps1"'
  Pop $0
  Pop $1
  StrCpy $GpuStatus $1 4
  StrCpy $GpuText $1 "" 5
  ${If} $GpuStatus != "OK  "
  ${AndIf} $GpuStatus != "WARN"
  ${AndIf} $GpuStatus != "FAIL"
    StrCpy $GpuStatus "WARN"
    StrCpy $GpuText "The graphics card could not be checked. QEngine needs an NVIDIA RTX 30, 40 or 50 series card with a current driver."
  ${EndIf}
  nsDialogs::Create 1018
  Pop $0
  ${If} $GpuStatus == "OK  "
    ${NSD_CreateLabel} 0 0 100% 20u "Your computer is ready for QEngine."
  ${ElseIf} $GpuStatus == "WARN"
    ${NSD_CreateLabel} 0 0 100% 20u "QEngine can run here after one fix:"
  ${Else}
    ${NSD_CreateLabel} 0 0 100% 20u "QEngine will not run on this computer:"
  ${EndIf}
  Pop $0
  ${NSD_CreateLabel} 0 24u 100% 70u "$GpuText"
  Pop $0
  ${If} $GpuStatus == "FAIL"
    ${NSD_CreateLabel} 0 98u 100% 24u "You can cancel now. If you still want the files (for example for another card later), tick the box below."
    Pop $0
    ${NSD_CreateCheckbox} 0 124u 100% 12u "Install anyway"
    Pop $GpuInsist
    ${NSD_OnClick} $GpuInsist GpuInsistClick
    GetDlgItem $0 $HWNDPARENT 1
    EnableWindow $0 0
  ${EndIf}
  nsDialogs::Show
FunctionEnd

Function GpuInsistClick
  ${NSD_GetState} $GpuInsist $1
  GetDlgItem $0 $HWNDPARENT 1
  ${If} $1 == ${BST_CHECKED}
    EnableWindow $0 1
  ${Else}
    EnableWindow $0 0
  ${EndIf}
FunctionEnd

Function GpuPageLeave
FunctionEnd

; ---- "Max conversations at once" (the slot count: FLASH_MAX_SEQS / QE_MAX_SEQS in the generated config)
Function SlotsPageCreate
  !insertmacro MUI_HEADER_TEXT "How many conversations at once?" "Max conversations at once. You can change it any time in the QEngine panel (Settings)."
  nsDialogs::Create 1018
  Pop $0
  ${NSD_CreateLabel} 0 0 60u 12u "Conversations:"
  Pop $0
  ${NSD_CreateNumber} 62u 0 30u 12u "4"
  Pop $SlotR1
  ${NSD_CreateLabel} 96u 1u 100u 12u "(1-32)"
  Pop $0
  ${NSD_CreateCheckbox} 0 18u 100% 12u "Automatic (recommended): QEngine picks for your card"
  Pop $SlotR0
  ${NSD_OnClick} $SlotR0 SlotsAutoClick
  ${NSD_CreateLabel} 0 38u 100% 12u "1: just you chatting. Fastest replies: all memory goes to the model."
  Pop $0
  ${NSD_CreateLabel} 0 52u 100% 12u "2-4: a chat plus a coding agent."
  Pop $0
  ${NSD_CreateLabel} 0 66u 100% 12u "8-16: several agents or a small team."
  Pop $0
  ${NSD_CreateLabel} 0 84u 100% 40u "This is the most conversations served at once. Idle conversations wait in memory and don't slow anything down. Each conversation still sets some graphics card memory aside, so on smaller cards a high number leaves less room for long chats. 16 is the most the normal setups serve at once."
  Pop $0
  ${If} $Slots == "auto"
  ${OrIf} $Slots == ""
    ${NSD_Check} $SlotR0
    EnableWindow $SlotR1 0
  ${Else}
    ${NSD_SetText} $SlotR1 $Slots
  ${EndIf}
  nsDialogs::Show
FunctionEnd

Function SlotsAutoClick
  ${NSD_GetState} $SlotR0 $0
  ${If} $0 == ${BST_CHECKED}
    EnableWindow $SlotR1 0
  ${Else}
    EnableWindow $SlotR1 1
  ${EndIf}
FunctionEnd

Function SlotsPageLeave
  ${NSD_GetState} $SlotR0 $0
  ${If} $0 == ${BST_CHECKED}
    StrCpy $Slots "auto"
    Return
  ${EndIf}
  ${NSD_GetText} $SlotR1 $1
  IntOp $2 $1 + 0
  ${If} $1 == ""
  ${OrIf} $2 < 1
  ${OrIf} $2 > 32
    MessageBox MB_OK|MB_ICONEXCLAMATION "Choose a number from 1 to 32, or tick Automatic."
    Abort
  ${EndIf}
  StrCpy $Slots $2
FunctionEnd

Function LaunchPanel
  Exec '"$INSTDIR\python\pythonw.exe" "$INSTDIR\panel\qengine_panel.py"'
FunctionEnd

; a panel still running from this folder holds files open: ask it to exit first
!macro QuitPanel
  IfFileExists "$INSTDIR\panel\qengine_panel.py" 0 +3
    nsExec::Exec '"$INSTDIR\python\python.exe" "$INSTDIR\panel\qengine_panel.py" --quit'
    Sleep 1500
!macroend

Section "QEngine" SecMain
  SectionIn RO
  Call CheckInstDir
  SetOutPath "$INSTDIR"
  ; an older version in the same folder: close its panel, stop its llama-swap, then replace its files (no stale packages)
  !insertmacro QuitPanel
  IfFileExists "$INSTDIR\qengine.bat" 0 +2
    nsExec::Exec '"$SYSDIR\cmd.exe" /c ""$INSTDIR\qengine.bat" stop"'
  !insertmacro RemovePayload
  File /r "${SRCDIR}\*.*"

  WriteRegStr HKCU "Software\QEngine" "InstallDir" "$INSTDIR"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "QEngine ${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "QEngine"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1

  ; models folder: remembered for the next install and the panel; settings.json only on a first install
  WriteRegStr HKCU "Software\QEngine" "ModelsDir" "$ModelsDir"
  WriteRegStr HKCU "Software\QEngine" "MaxConversations" "$Slots"
  ; the panel applies the two choices above to its settings once per install (a new stamp)
  ${GetTime} "" "L" $0 $1 $2 $3 $4 $5 $6
  WriteRegStr HKCU "Software\QEngine" "InstallStamp" "$2$1$0$4$5$6-${VERSION}"
  CreateDirectory "$ModelsDir"
  IfFileExists "$LOCALAPPDATA\QEngine\settings.json" settings_done
    CreateDirectory "$LOCALAPPDATA\QEngine"
    ${WordReplace} "$ModelsDir" "\" "\\" "+" $0
    FileOpen $1 "$LOCALAPPDATA\QEngine\settings.json" w
    StrCpy $2 '"$Slots"'
    ${If} $Slots != "auto"
      StrCpy $2 $Slots
    ${Else}
      StrCpy $2 '""'
    ${EndIf}
    FileWrite $1 '{"modelsDir": "$0", "maxConversations": $2}$\r$\n'
    FileClose $1
  settings_done:

  ; shortcuts: the panel for everyone, the console tools under Tools
  RMDir /r "$SMPROGRAMS\QEngine"
  CreateDirectory "$SMPROGRAMS\QEngine\Tools"
  CreateShortCut "$DESKTOP\QEngine.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\panel\qengine_panel.py"' "$INSTDIR\panel\qengine.ico" 0 SW_SHOWNORMAL "" "QEngine: models, chat and the local server"
  CreateShortCut "$SMPROGRAMS\QEngine\QEngine.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\panel\qengine_panel.py"' "$INSTDIR\panel\qengine.ico" 0 SW_SHOWNORMAL "" "QEngine: models, chat and the local server"
  CreateShortCut "$SMPROGRAMS\QEngine\Uninstall QEngine.lnk" "$INSTDIR\uninstall.exe"
  CreateShortCut "$SMPROGRAMS\QEngine\Tools\QEngine start (console).lnk" "$SYSDIR\cmd.exe" '/k ""$INSTDIR\qengine.bat" start"' "" "" SW_SHOWNORMAL "" "Check the machine and start llama-swap"
  CreateShortCut "$SMPROGRAMS\QEngine\Tools\QEngine stop (console).lnk" "$SYSDIR\cmd.exe" '/k ""$INSTDIR\qengine.bat" stop"' "" "" SW_SHOWNORMAL "" "Stop llama-swap and the model server"
  CreateShortCut "$SMPROGRAMS\QEngine\Tools\QEngine check (console).lnk" "$SYSDIR\cmd.exe" '/k ""$INSTDIR\qengine.bat" check"' "" "" SW_SHOWNORMAL "" "Driver, HAGS, cards, RAM, model folders"
  CreateShortCut "$SMPROGRAMS\QEngine\Tools\qetop.lnk" "$INSTDIR\qetop.bat" "" "" "" SW_SHOWNORMAL "" "Live monitor of the running server"
  CreateShortCut "$SMPROGRAMS\QEngine\Tools\Claude Code (local).lnk" "$INSTDIR\claude-local.bat" "" "" "" SW_SHOWNORMAL "" "Claude Code against the local server"
  CreateShortCut "$SMPROGRAMS\QEngine\Tools\QEngine folder.lnk" "$INSTDIR"
SectionEnd

Section "Uninstall"
  !insertmacro QuitPanel
  IfFileExists "$INSTDIR\qengine.bat" 0 +2
    nsExec::Exec '"$SYSDIR\cmd.exe" /c ""$INSTDIR\qengine.bat" stop"'
  !insertmacro RemovePayload
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"          ; only if empty: a folder with the user's own files (models?) stays
  RMDir /r "$SMPROGRAMS\QEngine"
  Delete "$DESKTOP\QEngine.lnk"
  DeleteRegValue HKCU "Software\Microsoft\Windows\CurrentVersion\Run" "QEngine panel"
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegValue HKCU "Software\QEngine" "InstallDir"   ; ModelsDir stays: a reinstall offers the same folder
SectionEnd
