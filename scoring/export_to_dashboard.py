"""
export_to_dashboard.py (ZAR)
Copies the SARB index results into the dashboard's data/ folder.
Run it after build_index.py, from scoring/:

  python3 export_to_dashboard.py ..

(the argument is the repo folder; GitHub Actions passes it the same way)
"""
import os
import shutil
import sys

FILES = ["weekly_index.csv", "weekly_articles.csv"]


def main():
    repo = ".."
    if len(sys.argv) > 1:
        repo = os.path.expanduser(sys.argv[1])

    target = os.path.join(repo, "data")
    if not os.path.isdir(repo):
        print("Can't find the repo folder:", repo)
        return
    os.makedirs(target, exist_ok=True)

    for name in FILES:
        if not os.path.exists(name):
            print("Missing", name, "- run python3 build_index.py first")
            return
        shutil.copy(name, os.path.join(target, name))
        print("Copied", name, "->", target)


main()
