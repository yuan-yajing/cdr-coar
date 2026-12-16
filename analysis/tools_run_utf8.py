"""Run another script with UTF-8 stdout, so that minus signs (U+2212) in figure text do not hit the GBK console
codec. Usage: python -E -P tools_run_utf8.py <script.py> [args...]"""
import runpy
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
