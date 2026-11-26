import subprocess
from finqa_workbench.paths import ROOT

url = "https://github.com/czyssrs/FinQA.git"
commit = "0f16e2867befa6840783e58be38c9efb9229d742"
path = ROOT / "data/raw/finqa"
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", url, str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--detach", commit], check=True)
head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
if head != commit:
    raise SystemExit("Unexpected dataset revision: " + head)
print("FinQA revision:", head)
