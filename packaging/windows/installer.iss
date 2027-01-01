#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef BundleDir
  #define BundleDir "..\..\dist\audio-dataset-studio"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\desktop-dist"
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "audio-dataset-studio-setup"
#endif

[Setup]
AppId={{3A7E9D22-B0C1-4B6D-9B9A-6E1C4D5A9F02}
AppName=Audio Dataset Studio
AppVersion={#AppVersion}
AppPublisher=pingshazikdjnd
AppPublisherURL=https://github.com/pingshazikdjnd/audio-dataset-studio
DefaultDirName={localappdata}\Programs\Audio Dataset Studio
DefaultGroupName=Audio Dataset Studio
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Audio Dataset Studio"; Filename: "{app}\audio-dataset-studio.exe"
Name: "{group}\{cm:UninstallProgram,Audio Dataset Studio}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Audio Dataset Studio"; Filename: "{app}\audio-dataset-studio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\audio-dataset-studio.exe"; Description: "{cm:LaunchProgram,Audio Dataset Studio}"; Flags: nowait postinstall skipifsilent
