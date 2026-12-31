from argparse import ArgumentParser
import json
from pathlib import Path
from .pipeline import run

def main():
    p=ArgumentParser(description="Bilinear daily climate regridding and bias correction")
    p.add_argument("config",type=Path,help="JSON run configuration")
    args=p.parse_args()
    print(run(json.loads(args.config.read_text(encoding="utf-8-sig")),args.config.parent))

if __name__=="__main__":
    main()
