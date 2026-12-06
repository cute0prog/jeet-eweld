"""K5-only synthetic shape adapter; the accepted K3 native runtime is byte-identical.

No fitting, TEST consumption or reusable production state is performed here.
"""
from pathlib import Path
from typing import Mapping
import gc
from .runtime import (MODELS, SERIES_MODELS, TrainingContractError,
    StructuralTransferFallback, runtime_report, _load_source_helpers,
    spec_from_settings, effective_fit_config, apply_native_execution_policy,
    probe_native_window_normalization, _write_native_sources, _atomic_state,
    _torch_load, load_anchor, _atomic_json)

def shape_transfer_probe(source_root,settings: Mapping,ids_by_cluster: Mapping,out_dir,device="gpu"):
    """All8 Global156 and local41/41/36/18/20 shapes; synthetic forward only, no fit."""
    source_root,out_dir=Path(source_root).resolve(),Path(out_dir).resolve()
    out_dir.mkdir(parents=True,exist_ok=True)
    runtime=runtime_report(device)
    import torch
    source,_worker=_load_source_helpers(source_root)
    initial_backend={"cuda_matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark":torch.backends.cudnn.benchmark}
    clusters={int(k):list(v) for k,v in ids_by_cluster.items()}
    if sorted(clusters)!=[0,1,2,3,4]:raise TrainingContractError("Expected fixed clusters0/1/2/3/4.")
    if [len(clusters[k]) for k in (0,1,2,3,4)] != [41,41,36,18,20]:
        raise TrainingContractError("Shape review requires the fixed41/41/36/18/20 K5 membership dimensions.")
    all_ids=sorted([uid for ids in clusters.values() for uid in ids],key=lambda u:int(u[1:]))
    if len(all_ids)!=len(set(all_ids)):raise TrainingContractError("Duplicate fixed cluster IDs.")
    report={"schema":"JEET_EWELD_K5_SHAPE_TRANSFER_REPORT_V1","status":"RUNNING", "runtime":runtime,
            "ids_by_cluster":clusters,"global_n_series":len(all_ids),"model_fit_performed":False,
            "records":[],"failures":[],"structural_transfer_fallbacks":[]}
    for name in MODELS:
        folder=out_dir/name;folder.mkdir(exist_ok=True)
        model=None;local=None
        try:
            source.set_seed(42)
            spec=spec_from_settings({**dict(settings),"device":device},name,"global",42,all_ids,technical=True)
            cfg,fit=effective_fit_config(source_root,spec)
            # Each real job has a fresh interpreter; prevent preceding local
            # probe flags leaking into the next model's Global observation.
            torch.backends.cuda.matmul.allow_tf32=initial_backend["cuda_matmul_allow_tf32"]
            torch.backends.cudnn.allow_tf32=initial_backend["cudnn_allow_tf32"]
            torch.backends.cudnn.benchmark=initial_backend["cudnn_benchmark"]
            flags=apply_native_execution_policy(fit)
            model,constructor=source.build_model(cfg,name,504,42,fit["max_steps"],len(all_ids),[],"shape_"+name)
            model.to(torch.device("cuda:0" if device=="gpu" else "cpu"))
            probe=probe_native_window_normalization(model,folder/"global",len(all_ids) if name in SERIES_MODELS else 1)
            native_sources=_write_native_sources(model,folder)
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            global_state=folder/"SYNTHETIC_UNTRAINED_GLOBAL_STATE.pt"
            _atomic_state(torch,state,global_state)
            reloaded=_torch_load(torch,global_state,map_location="cpu",weights_only=True)
            if any(not torch.equal(state[k],reloaded[k]) for k in state):raise TrainingContractError("Synthetic serialization parity failed.")
            report["records"].append({"model":name,"scope":"global","n_series":len(all_ids),
                "native_n_series":len(all_ids) if name in SERIES_MODELS else 1,
                "multivariate":name in SERIES_MODELS,
                "execution_flags":flags,
                "status":"PASS","constructor":constructor,"native_source_captures":native_sources,
                "parameter_shapes":{k:list(v.shape) for k,v in model.named_parameters()},
                "probe":probe,"save_restore_exact":True,"state_role":"synthetic_untrained_not_reusable"})
            del model;model=None
            if torch.cuda.is_available():torch.cuda.empty_cache()
            for cluster,ids in clusters.items():
                source.set_seed(42)
                local_spec=spec_from_settings({**dict(settings),"device":device},name,"scratch",42,ids,technical=True)
                local_cfg,local_fit=effective_fit_config(source_root,local_spec)
                local_flags=apply_native_execution_policy(local_fit)
                local,construction=source.build_model(local_cfg,name,504,42,local_fit["max_steps"],len(ids),[],"shape_local_"+name)
                local.to(torch.device("cuda:0" if device=="gpu" else "cpu"))
                local_probe=probe_native_window_normalization(local,folder/('c'+str(cluster)),len(ids) if name in SERIES_MODELS else 1)
                try:
                    transferred,anchors=load_anchor(local,global_state,allow_partial=name in SERIES_MODELS,
                                                    minimum_fraction=.5 if name in SERIES_MODELS else 1.)
                    del anchors
                except StructuralTransferFallback as exc:
                    transferred=exc.report
                    report["structural_transfer_fallbacks"].append({"model":name,"cluster":cluster,**transferred})
                report["records"].append({"model":name,"scope":"local","cluster":cluster,"n_series":len(ids),
                    "native_n_series":len(ids) if name in SERIES_MODELS else 1,
                    "multivariate":name in SERIES_MODELS,
                    "execution_flags":local_flags,
                    "status":"PASS","constructor":construction,"probe":local_probe,"transfer":transferred,
                    "parameter_shapes":{k:list(v.shape) for k,v in local.named_parameters()},
                    "neural_fit_completed":False})
                del local;local=None
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
        except Exception as exc:
            report["failures"].append({"model":name,"error_type":type(exc).__name__,"error":str(exc)})
        finally:
            if model is not None:del model
            if local is not None:del local
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            report["status"]="RUNNING"
            _atomic_json(out_dir/"SHAPE_TRANSFER_REPORT.json",report)
    report["status"]="PASS" if not report["failures"] and len(report["records"])==48 else "FAILED"
    report["gpu_forward_verified"]=bool(device=="gpu" and report["status"]=="PASS")
    _atomic_json(out_dir/"SHAPE_TRANSFER_REPORT.json",report)
    return report

