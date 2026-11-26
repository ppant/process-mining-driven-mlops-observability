"""
Discovery + Conformance Checker (robust visualization across pm4py versions).
This module:
 - performs inductive miner discovery (version-agnostic imports)
 - runs token-replay conformance
 - attempts to save a Petri-net visualization by dynamically locating
   the correct visualization submodule (petri_net / petrinet / petri_net.factory / etc.)
"""

import os
import importlib
import pkgutil
from typing import Any, Tuple

# -------------------------
# Inductive miner (safe imports)
# -------------------------
try:
    from pm4py.algo.discovery.inductive.algorithm import apply as inductive_apply
except Exception:
    try:
        from pm4py.algo.discovery.inductive.factory import apply as inductive_apply
    except Exception:
        try:
            from pm4py.algo.discovery.inductive import inductive_miner as inductive_apply
        except Exception:
            inductive_apply = None

# -------------------------
# Token replay (safe imports)
# -------------------------
try:
    from pm4py.algo.conformance.tokenreplay.algorithm import apply as token_replay_apply
except Exception:
    try:
        from pm4py.algo.conformance.tokenreplay.factory import apply as token_replay_apply
    except Exception:
        # fallback attempt
        token_replay_apply = None

# -------------------------
# Utility: find visualization submodule names under pm4py.visualization
# -------------------------
def _list_vis_submodules():
    try:
        import pm4py.visualization as vispkg
        names = [name for _, name, _ in pkgutil.iter_modules(vispkg.__path__)]
        return names
    except Exception:
        return []

# Candidate suffixes to try (in order)
_VIS_CANDIDATES = [
    "petrinet", "petri_net", "petri_net.factory", "petrinet.factory",
    "petri_net.visualizer", "petrinet.visualizer", "petri_net", "petri_net_factory"
]

def _is_process_tree(obj):
    """
    Heuristic: many pm4py ProcessTree objects have class name 'ProcessTree'
    """
    return obj is not None and obj.__class__.__name__.lower() == "processtree"

def _convert_process_tree_to_petri(process_tree):
    """
    Try multiple pm4py conversion entry points to convert ProcessTree -> (net, im, fm).
    Returns (net, im, fm) on success or raises RuntimeError.
    """
    # Try common conversion import paths across pm4py versions
    conversion_attempts = [
        ("pm4py.objects.conversion.process_tree.converter", "apply"),
        ("pm4py.algo.conversion.process_tree.factory", "apply"),
        ("pm4py.algo.conversion.process_tree", "apply"),
        ("pm4py.objects.conversion.process_tree", "apply"),
        ("pm4py.algo.conversion.process_tree.converter", "apply"),
    ]
    for mod_name, fn_name in conversion_attempts:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name, None)
            if fn is None:
                # sometimes module exposes 'factory' subobject
                fn = getattr(mod, "factory", None)
                if fn is not None:
                    fn = getattr(fn, "apply", None)
            if fn is None:
                continue
            result = fn(process_tree)
            # result might be (net, im, fm) or dict
            if isinstance(result, tuple) and len(result) == 3:
                return result
            if isinstance(result, dict):
                return result.get("net"), result.get("im"), result.get("fm")
        except Exception:
            # ignore and try next
            continue

    # Last attempt: try pm4py conversion utilities (lower-level)
    try:
        import pm4py
        # some pm4py versions provide a utility under pm4py.objects.conversion
        conv_mod = getattr(pm4py.objects, "conversion", None)
        if conv_mod is not None and hasattr(conv_mod, "process_tree"):
            pt_mod = getattr(conv_mod, "process_tree")
            if hasattr(pt_mod, "apply"):
                res = pt_mod.apply(process_tree)
                if isinstance(res, tuple) and len(res) == 3:
                    return res
    except Exception:
        pass

    raise RuntimeError(
        "Failed to convert ProcessTree to Petri net. Ensure your pm4py installation "
        "includes process-tree conversion modules (try `pip install pm4py` or reinstall pm4py)."
    )


def discover_petri_net(eventlog) -> Tuple[Any, Any, Any]:
    """
    Run Inductive Miner. If it returns a Petri net tuple, return it.
    If it returns a ProcessTree, convert it to a Petri net using available converters.
    """
    if inductive_apply is None:
        raise RuntimeError("Inductive miner apply function not available in pm4py installation.")

    result = inductive_apply(eventlog)

    # Case 1: result is already (net, im, fm)
    if isinstance(result, tuple) and len(result) == 3:
        return result

    # Case 2: result is a dict containing net/im/fm
    if isinstance(result, dict) and "net" in result and "im" in result and "fm" in result:
        return result["net"], result["im"], result["fm"]

    # Case 3: result might be a ProcessTree object
    if _is_process_tree(result):
        # attempt conversion to petri net
        return _convert_process_tree_to_petri(result)

    # Case 4: sometimes the miner returns a wrapper object; try to unpack
    try:
        tup = tuple(result)
        if isinstance(tup, tuple) and len(tup) == 3:
            return tup
    except Exception:
        pass

    # If nothing worked, raise with helpful message
    raise RuntimeError(
        f"Unexpected return type from inductive miner: {type(result)}. "
        "Expected (net, im, fm) or a ProcessTree convertible to a Petri net."
    )


def token_replay_conformance(eventlog, net, im, fm):
    """
    Run token replay; return replay results list/dict as produced by pm4py.
    """
    if token_replay_apply is None:
        raise RuntimeError("Token-replay apply function not available in pm4py installation.")
    replay = token_replay_apply(eventlog, net, im, fm)
    return replay

def _try_save_with_module(mod, net, im, fm, out_path):
    """
    Try calling apply(...) and save(...) on the imported module.
    Return True if succeeded, False otherwise.
    """
    try:
        # Try common names 'apply' and 'save'
        apply_fn = getattr(mod, "apply", None)
        save_fn = getattr(mod, "save", None)
        # Some modules expose visualizer or factory subobject
        if apply_fn is None and hasattr(mod, "visualizer"):
            apply_fn = getattr(mod.visualizer, "apply", None)
            save_fn = getattr(mod.visualizer, "save", None)
        if apply_fn is None and hasattr(mod, "factory"):
            apply_fn = getattr(mod.factory, "apply", None)
            save_fn = getattr(mod.factory, "save", None)

        if apply_fn is None:
            return False
        # call apply
        gviz = apply_fn(net, im, fm)
        # save
        if save_fn is not None:
            save_fn(gviz, out_path)
            return True
        # sometimes save is available under a sibling module, try common 'save' patterns
        # attempt to call module.save(gviz, out_path) above, if not present, try to locate a 'save' function in module
        # last resort: try to use pm4py.visualization.petrinet.factory.save if present
        try:
            # attempt generic.save(gviz, out_path)
            gen_save = getattr(mod, "save", None)
            if gen_save:
                gen_save(gviz, out_path)
                return True
        except Exception:
            pass
        return False
    except Exception:
        return False

def save_petrinet_visual(net, im, fm, out_path="figures/petrinet.png") -> str:
    """
    Attempt to save a Petri net visualization using available pm4py visualization submodules.
    Returns the saved path on success, or None on failure (caller should handle).
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Discover available visualization submodules
    available = _list_vis_submodules()

    # Build a list of candidate full module names to try
    candidates = []
    for c in _VIS_CANDIDATES:
        # try direct: pm4py.visualization.<c>
        candidates.append(f"pm4py.visualization.{c}")
    # also include whatever is actually present
    for name in available:
        candidates.append(f"pm4py.visualization.{name}")

    tried = []
    for module_name in candidates:
        if module_name in tried:
            continue
        tried.append(module_name)
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            continue
        ok = _try_save_with_module(mod, net, im, fm, out_path)
        if ok:
            return out_path

    # If we reach here, visualization not possible
    msg = (
        "Petri net visualization was not saved: no compatible pm4py visualization module found "
        "or Graphviz not available. Install graphviz and python-graphviz and ensure pm4py "
        "visualization submodules are present.\n"
        f"Modules tried: {tried}"
    )
    print(msg)
    return None
