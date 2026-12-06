; ==============================================================================
; PrelimutensAIWorks — Inno Setup 6 Windows Installer Script
; Produces: dist\PrelimutensAIWorks-Setup.exe (Zero Admin Rights Required)
; ==============================================================================

#define MyAppName "PrelimutensAIWorks"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "PrelimutensAIWorks"
#define MyAppURL "https://github.com/hgabor47/PrelimutensAIWorks"

[Setup]
AppId={{8E9B3F41-5C7A-4D2E-9F10-4A7B2C91E309}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={localappdata}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=PrelimutensAIWorks-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ShowLanguageDialog=yes
InfoBeforeFile=INFO_BEFORE.txt
SetupIconFile=..\assets\prelimutens.ico
UninstallDisplayIcon={app}\assets\prelimutens.ico
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "hungarian"; MessagesFile: "compiler:Languages\Hungarian.isl"

[CustomMessages]
english.RunWizard=Launch Graphical Setup Wizard now (installs uv, llama.cpp & Qwen model)
hungarian.RunWizard=Grafikus Telepítő Varázsló indítása most (uv, llama.cpp és Qwen modell beállítása)
english.SetupShortcut=PrelimutensAIWorks Setup Wizard
hungarian.SetupShortcut=PrelimutensAIWorks Telepítő Varázsló
english.DesktopIcon=Create a &desktop shortcut
hungarian.DesktopIcon=&Asztali parancsikon létrehozása

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Dirs]
Name: "{app}\work"
Name: "{app}\models\fastembed_cache"

[Files]
; Core project files
Source: "..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\uv.lock"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.env.example"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.hu.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\install.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\start.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\install.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\start.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\preinstall.bat"; DestDir: "{app}"; Flags: ignoreversion

; Application icon, source code, web UI, and scripts (excluding caches)
Source: "..\assets\prelimutens.ico"; DestDir: "{app}\assets"; Flags: ignoreversion
Source: "..\src\*"; DestDir: "{app}\src"; Excludes: "__pycache__,*.pyc,*.pyo"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\web\*"; DestDir: "{app}\web"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\scripts\*"; DestDir: "{app}\scripts"; Excludes: "__pycache__,*.pyc,*.pyo"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\start.bat"; WorkingDir: "{app}"; IconFilename: "{app}\assets\prelimutens.ico"
Name: "{group}\{cm:SetupShortcut}"; Filename: "{app}\install.bat"; Parameters: "--lang {code:GetLangCode}"; WorkingDir: "{app}"; IconFilename: "{app}\assets\prelimutens.ico"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\start.bat"; WorkingDir: "{app}"; IconFilename: "{app}\assets\prelimutens.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\install.bat"; Parameters: "--lang {code:GetLangCode}"; WorkingDir: "{app}"; Description: "{cm:RunWizard}"; Flags: postinstall skipifsilent nowait

[Code]
function GetLangCode(Param: String): String;
begin
  if ActiveLanguage() = 'hungarian' then
    Result := 'hu'
  else
    Result := 'en';
end;
