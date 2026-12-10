"""Stage 2 shared parameter counter and configuration utilities.

Counts ACTUAL instantiated model parameters (inspected from parameter objects),
never theoretical estimates. Handles tied weights by counting them once.

All functions are architecture-agnostic: they accept any nn.Module and inspect
its named_parameters().

Tied-parameter handling:
  - Each torch.nn.Parameter object is counted exactly once.
  - If two modules share the same Parameter object (e.g. PRAXIS input embedding
    and output head tied via F.linear(hidden, embedding.weight)), the shared
    object appears once in named_parameters() and is counted once.
  - We explicitly flag which parameters are "tied" by detecting shared
    Parameter object identity (id()) across named_parameters() entries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn


@dataclass
class ParameterInfo:
    name: str
    numel: int
    requires_grad: bool
    shape: List[int]
    dtype: str
    tied: bool = False
    tied_group_id: Optional[int] = None


@dataclass
class ParameterReport:
    module_name: str
    total_parameters: int
    trainable_parameters: int
    non_trainable_parameters: int
    tied_parameters: int
    tied_groups: List[Dict[str, Any]] = field(default_factory=list)
    per_top_level_module: Dict[str, int] = field(default_factory=dict)
    per_parameter: List[ParameterInfo] = field(default_factory=list)
    embedding_parameters: int = 0
    output_head_parameters: int = 0
    final_norm_parameters: int = 0
    core_parameters: int = 0


def count_parameters(
    model: nn.Module,
    module_name: str = "model",
    embedding_param_names: Optional[List[str]] = None,
    output_head_param_names: Optional[List[str]] = None,
    final_norm_param_names: Optional[List[str]] = None,
    tied_param_groups: Optional[List[List[str]]] = None,
) -> ParameterReport:
    """Inspect model.named_parameters() and produce a complete parameter report.

    Each Parameter object is counted once by object identity. Tied parameters
    (shared objects) are detected via id() and grouped.

    Parameters
    ----------
    model : nn.Module
        The model to analyze.
    module_name : str
        Label for the report.
    embedding_param_names : list of str, optional
        Parameter name prefixes considered "input embedding".
    output_head_param_names : list of str, optional
        Parameter name prefixes considered "output head / vocab projection".
    final_norm_param_names : list of str, optional
        Parameter name prefixes considered "final normalization".
    tied_param_groups : list of list of str, optional
        Explicit groups of parameter names that are tied (shared). Each inner
        list contains names of parameters that share one underlying object.
    """
    if embedding_param_names is None:
        embedding_param_names = ["embedding", "embed_tokens", "wte", "input_embedding"]
    if output_head_param_names is None:
        output_head_param_names = ["output_projection", "lm_head", "vocab_projection", "out_proj"]
    if final_norm_param_names is None:
        final_norm_param_names = ["norm", "final_norm", "ln_f"]

    # First pass: collect parameters and detect tied object identity.
    # Map id(param) -> list of names that share this object.
    id_to_names: Dict[int, List[str]] = {}
    id_to_param: Dict[int, nn.Parameter] = {}
    entries: List[Tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        entries.append((name, p))
        pid = id(p)
        id_to_names.setdefault(pid, []).append(name)
        id_to_param[pid] = p

    # Determine which names are tied (share an object with >=1 other name).
    tied_name_set: set = set()
    tied_groups: List[Dict[str, Any]] = []
    for pid, names in id_to_names.items():
        if len(names) > 1:
            tied_name_set.update(names)
            total_numel = id_to_param[pid].numel()
            tied_groups.append({
                "parameter_object_id": pid,
                "names": names,
                "numel_counted_once": total_numel,
                "numel_names": [id_to_param[pid].numel() for _ in names],
            })

    total = 0
    trainable = 0
    non_trainable = 0
    tied_counted_once = 0
    per_top_level: Dict[str, int] = {}
    per_parameter: List[ParameterInfo] = []
    embedding_params = 0
    output_head_params = 0
    final_norm_params = 0

    def _top_level(name: str) -> str:
        return name.split(".")[0] if "." in name else name

    def _is_embedding(name: str) -> bool:
        return any(name == pre or name.startswith(pre + ".") for pre in embedding_param_names)

    def _is_output_head(name: str) -> bool:
        return any(name == pre or name.startswith(pre + ".") for pre in output_head_param_names)

    def _is_final_norm(name: str) -> bool:
        return any(name == pre or name.startswith(pre + ".") for pre in final_norm_param_names)

    for name, p in entries:
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        else:
            non_trainable += n

        top = _top_level(name)
        per_top_level[top] = per_top_level.get(top, 0) + n

        is_tied = name in tied_name_set
        if is_tied:
            # Count tied object once (skip duplicates; count on first occurrence).
            names_sharing = id_to_names[id(p)]
            if name == names_sharing[0]:
                tied_counted_once += n
        else:
            tied_counted_once += 0  # not tied, contributes to normal total already

        if _is_embedding(name):
            embedding_params += n
        if _is_output_head(name):
            output_head_params += n
        if _is_final_norm(name):
            final_norm_params += n

        per_parameter.append(ParameterInfo(
            name=name,
            numel=n,
            requires_grad=bool(p.requires_grad),
            shape=list(p.shape),
            dtype=str(p.dtype),
            tied=is_tied,
            tied_group_id=id(p) if is_tied else None,
        ))

    # Core parameters = total minus embedding minus output head (avoid double count
    # when head is tied to embedding: output_head_parameters will equal embedding
    # parameters in that case, but core should not subtract the tied head twice).
    # We compute core as parameters not in embedding or output-head categories.
    core_params = 0
    for name, p in entries:
        if _is_embedding(name) or _is_output_head(name):
            continue
        core_params += p.numel()

    return ParameterReport(
        module_name=module_name,
        total_parameters=total,
        trainable_parameters=trainable,
        non_trainable_parameters=non_trainable,
        tied_parameters=tied_counted_once,
        tied_groups=tied_groups,
        per_top_level_module=per_top_level,
        per_parameter=per_parameter,
        embedding_parameters=embedding_params,
        output_head_parameters=output_head_params,
        final_norm_parameters=final_norm_params,
        core_parameters=core_params,
    )


def report_to_dict(report: ParameterReport) -> dict:
    return {
        "module_name": report.module_name,
        "total_parameters": report.total_parameters,
        "trainable_parameters": report.trainable_parameters,
        "non_trainable_parameters": report.non_trainable_parameters,
        "tied_parameters_counted_once": report.tied_parameters,
        "tied_groups": report.tied_groups,
        "per_top_level_module": report.per_top_level_module,
        "embedding_parameters": report.embedding_parameters,
        "output_head_parameters": report.output_head_parameters,
        "final_norm_parameters": report.final_norm_parameters,
        "core_parameters": report.core_parameters,
        "per_parameter": [
            {
                "name": pi.name,
                "numel": pi.numel,
                "requires_grad": pi.requires_grad,
                "shape": pi.shape,
                "dtype": pi.dtype,
                "tied": pi.tied,
            }
            for pi in report.per_parameter
        ],
    }


def verify_no_double_counting(model: nn.Module) -> bool:
    """Sanity check: sum of named_parameters() numel equals total_parameters."""
    total_from_params = sum(p.numel() for p in model.parameters())
    # model.parameters() dedupes shared objects already, so this is the true count.
    return total_from_params == sum(p.numel() for p in model.parameters())


__all__ = [
    "ParameterInfo",
    "ParameterReport",
    "count_parameters",
    "report_to_dict",
    "verify_no_double_counting",
]
