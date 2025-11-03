try:
    from app.green_controller import call_model
except Exception:
    from pathlib import Path
    import importlib.util, sys
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("gc", root/"app"/"green_controller.py")
    mod  = importlib.util.module_from_spec(spec); sys.modules["gc"]=mod; spec.loader.exec_module(mod)
    call_model = mod.call_model

r = call_model("One-line sanity check.")
print({"ok": bool(r.get("text","").strip()), "engine": r.get("engine"), "tokens": r.get("tokens",0)})