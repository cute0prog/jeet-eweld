"""Read-only dedicated-venv ownership and fixed-package metadata check."""
from __future__ import annotations
import argparse, importlib.metadata as md, json, os, platform, re, struct, sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--owned-root',required=True);p.add_argument('--lock');p.add_argument('--torch-lock');a=p.parse_args()
norm=lambda value:os.path.normcase(os.path.abspath(value))
owned=(norm(sys.prefix)==norm(a.owned_root) and norm(sys.prefix)!=norm(sys.base_prefix))
report={'owned':owned,'python_exe':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,'python_version':platform.python_version(),'bits':struct.calcsize('P')*8,'mismatches':[]}
if a.lock:
 for file in (a.lock,a.torch_lock):
  if not file:continue
  for line in Path(file).read_text(encoding='utf-8-sig').splitlines():
   line=line.strip()
   if not line or line.startswith(('#','--')):continue
   match=re.fullmatch(r'([A-Za-z0-9_.-]+)==([^ ;]+)',line)
   if not match:raise ValueError('Unsupported lock entry: '+line)
   name,expected=match.groups()
   try:actual=md.version(name)
   except md.PackageNotFoundError:actual=None
   if actual!=expected:report['mismatches'].append({'package':name,'expected':expected,'actual':actual})
 report['python_allowed']=sys.version_info[:2]==(3,10) and report['bits']==64
print(json.dumps(report,ensure_ascii=False))
sys.exit(0 if owned and not report['mismatches'] and (not a.lock or report['python_allowed']) else 3)
