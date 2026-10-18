"""설치 상태 점검. `python check_env.py` 로 무엇이 빠졌는지 바로 확인한다."""
import importlib, sys
REQ = [("pandas", None), ("numpy", None), ("scipy", None),
       ("sklearn", "scikit-learn"), ("lightgbm", None), ("catboost", None),
       ("joblib", None), ("requests", None)]
OPT = [("torch", "torch  (Transformer 용, 없어도 나머지는 전부 동작)")]
print(f"python {sys.version.split()[0]}\n")
missing = []
for mod, pipname in REQ:
    try:
        m = importlib.import_module(mod)
        print(f"  OK    {mod:14s} {getattr(m, '__version__', '')}")
    except ImportError:
        missing.append(pipname or mod)
        print(f"  없음  {mod:14s} <== 필요")
for mod, note in OPT:
    try:
        m = importlib.import_module(mod)
        print(f"  OK    {mod:14s} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"  (선택) {mod:13s} {note}")
if missing:
    print(f"\n설치 필요:\n  pip install {' '.join(missing)}")
    raise SystemExit(1)
print("\n필수 패키지 전부 준비됨. python cli.py selftest 로 검증할 것.")
