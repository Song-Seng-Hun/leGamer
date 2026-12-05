"""Write assets/legamer.ico (16-256 px, drawn by legamer.ui.icons) and an optional 256 px PNG preview."""
import argparse,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ico',type=Path,default=ROOT/'assets'/'legamer.ico');parser.add_argument('--preview-png',type=Path)
    args=parser.parse_args()
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtGui import QGuiApplication
    application=QGuiApplication(sys.argv[:1])
    from legamer.ui.icons import ICON_SIZES,app_icon_image,ico_bytes
    args.ico.parent.mkdir(parents=True,exist_ok=True);args.ico.write_bytes(ico_bytes([app_icon_image(n) for n in ICON_SIZES]))
    print('ico',args.ico,args.ico.stat().st_size)
    if args.preview_png:
        args.preview_png.parent.mkdir(parents=True,exist_ok=True)
        if not app_icon_image(256).save(str(args.preview_png)):raise OSError(f'preview save failed: {args.preview_png}')
        print('png',args.preview_png)
    application.quit()

if __name__=='__main__':main()
