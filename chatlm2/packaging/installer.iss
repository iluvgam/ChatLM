; Inno Setup script for ChatLM-2. Build with chatlm2\packaging\build.ps1 (needs Inno Setup 6).
; Installs for the current user (no admin rights), into %LOCALAPPDATA%\Programs\ChatLM-2.

#define AppName "ChatLM-2"
#define AppVersion "2.0.0"

[Setup]
AppId={{3B7E9A41-2C6D-4F58-A1E3-9D0C5B8F7A62}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName}
AppPublisher=ChatLM
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=ChatLM-2-Setup
SetupIconFile=chatlm2.ico
UninstallDisplayIcon={app}\ChatLM-2.exe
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
Name: "main"; Description: "ChatLM-2"; Types: full compact custom; Flags: fixed
Name: "vision"; Description: "Image understanding"; Types: full

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\models\SmolVLM-500M-Instruct"; Components: not vision

[Files]
Source: "..\..\dist\ChatLM-2\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Components: main
Source: "stage\models\chatlm-2-Q8_0.gguf"; DestDir: "{app}\models"; Flags: ignoreversion; Components: main
Source: "stage\models\SmolVLM-500M-Instruct\*"; DestDir: "{app}\models\SmolVLM-500M-Instruct"; Flags: ignoreversion; Components: vision

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\ChatLM-2.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\ChatLM-2.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ChatLM-2.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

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
    MsgBox('ChatLM-2 shows its window with the Microsoft Edge WebView2 Runtime, which this computer does not seem ' +
           'to have. It comes with Windows 11 and recent Windows 10; otherwise install it from ' +
           'microsoft.com/edge/webview2 before opening ChatLM-2.', mbInformation, MB_OK);
end;
