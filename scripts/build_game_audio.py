"""Build the Windows game-audio helper from the installed MSVC/SDK toolchain."""
import os
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / 'native' / 'game_audio'
    output = root / 'src' / 'legamer' / 'runtime' / '_native'
    build = root / 'build' / 'game_audio'
    installer = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio' / 'Installer'
    result = subprocess.check_output([str(installer / 'vswhere.exe'), '-latest', '-products', '*',
                                      '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                      '-property', 'installationPath'], text=True).strip()
    if not result:
        raise RuntimeError('Install the MSVC x64 build tools and Windows SDK')
    vcvars = Path(result) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
    output.mkdir(parents=True, exist_ok=True)
    build.mkdir(parents=True, exist_ok=True)
    # Use a fixed batch file to pass the toolchain path without shell interpolation.
    env = dict(os.environ, LEGAMER_MSVC_ENV=str(vcvars), LEGAMER_AUDIO_SOURCE=str(source / 'audio_capture.cpp'),
               LEGAMER_AUDIO_OUTPUT=str(build / 'legamer_game_audio.exe'))
    subprocess.run(['cmd.exe', '/d', '/c', str(source / 'build.cmd')], cwd=build, env=env, check=True)
    os.replace(build / 'legamer_game_audio.exe', output / 'legamer_game_audio.exe')
    print(output / 'legamer_game_audio.exe')


if __name__ == '__main__':
    main()
