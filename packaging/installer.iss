; Inno Setup script for ChatLM. Build with packaging\build.ps1 (needs Inno Setup 6).
; Installs for the current user (no admin rights), into %LOCALAPPDATA%\Programs\ChatLM.

#define AppName "ChatLM"
#define AppVersion "1.0.0"

[Setup]
AppId={{8F1C2B7A-5D3E-4C1A-9B2E-6A7D4F0C9E31}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName}
AppPublisher={#AppName}
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=ChatLM-Setup
SetupIconFile=chatlm.ico
UninstallDisplayIcon={app}\ChatLM.exe
UninstallDisplayName={#AppName}
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=yes

[Types]
Name: "full"; Description: "Full (chat and images)"
Name: "compact"; Description: "Chat only (1 GB smaller)"
Name: "custom"; Description: "Custom"; Flags: iscustom

[Components]
Name: "main"; Description: "ChatLM"; Types: full compact custom; Flags: fixed
Name: "vision"; Description: "Image understanding"; Types: full

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; an update replaces the program files whole, so nothing stale is left behind
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\models\SmolVLM-500M-Instruct"; Components: not vision

[Files]
Source: "..\dist\ChatLM\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Components: main
Source: "stage\models\chatlm-360m-persona-Q8_0.gguf"; DestDir: "{app}\models"; Flags: ignoreversion; Components: main
Source: "stage\models\SmolVLM-500M-Instruct\*"; DestDir: "{app}\models\SmolVLM-500M-Instruct"; Flags: ignoreversion; Components: vision

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\ChatLM.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\ChatLM.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ChatLM.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
const
  WebView2Key = 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

function HasVersion(Root: Integer; Key: String): Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(Root, Key, 'pv', Version) and (Version <> '') and (Version <> '0.0.0.0');
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  if not (HasVersion(HKLM32, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}')
          or HasVersion(HKCU, WebView2Key)) then
    MsgBox('ChatLM shows its window with the Microsoft Edge WebView2 Runtime, which this computer does not seem ' +
           'to have. It comes with Windows 11 and recent Windows 10; otherwise install it from ' +
           'microsoft.com/edge/webview2 before opening ChatLM.', mbInformation, MB_OK);
end;
