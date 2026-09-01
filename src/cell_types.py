"""Cell-type classification utilities for HPA to TS mapping."""


def hpa_brain_celltype_to_bin(ct: str) -> str:
    """Map HPA IHC brain cell-type label to {neuronal, non_neuronal, unknown}."""
    s = str(ct).lower()

    # non-neuronal
    if any(k in s for k in ["glial", "bergmann", "endothelial", "white matter cells"]):
        return "non_neuronal"

    # neuronal / neuronal structures
    if any(k in s for k in [
        "neuronal cells",
        "purkinje",
        "granular cells",
        "cells in granular layer",
        "cells in molecular layer",
        "molecular layer cells",
        "cells in dentate nucleus",
        "neuronal projections",
        "synapse",
        "synaptic glomeruli",
        "neuropil",
        "processes",
        "dendrite",
        "gluc cells",
        "molecular layer - neuropil",
    ]):
        return "neuronal"

    return "unknown"


def hpa_is_process_like(ct: str) -> bool:
    """Return True if the HPA cell type describes a neural process/projection."""
    s = str(ct).lower()
    return any(k in s for k in [
        "projection", "synapse", "neuropil", "process", "dendrite", "glomeruli"
    ])


def dissection_to_broad(dissection: str) -> str:
    """Map brain atlas dissection label to broad tissue matching HPA nomenclature."""
    s = str(dissection).lower()
    if "cerebral cortex (cx)" in s:
        return "Cerebral cortex"
    if "cerebellum (cb)" in s:
        return "Cerebellum"
    if "hypothalamus (hth)" in s or "hypothalamus" in s:
        return "Hypothalamus"
    if ("hippocampal" in s or "dentate" in s or "ca1" in s or "ca2" in s
            or "ca3" in s or "ca4" in s or "subicul" in s or "entorhinal" in s
            or "parahippocamp" in s):
        return "Hippocampus"
    if "caudate" in s or "body of the caudate" in s:
        return "Caudate"
    return "OTHER"


def cellbin_from_row(cell_type: str, supercluster: str) -> str:
    """Map brain atlas cell_type + supercluster_term to {neuronal, non_neuronal, unknown}."""
    s1 = str(cell_type).lower()
    s2 = str(supercluster).lower()

    # neuronal signals (use BOTH fields)
    if any(k in s1 for k in [
        "neuron", "interneuron", "excit", "inhib", "spiny", "purkinje", "granular"
    ]) or any(k in s2 for k in [
        "interneuron", "intratelencephalic", "spiny neuron", "excitatory", "inhibitory",
        "hippocamp", "ca1", "ca2", "ca3", "ca4", "dentate", "thalamic excitatory",
        "deep-layer", "upper-layer", "corticothalamic", "chandelier"
    ]):
        return "neuronal"

    # non-neuronal signals
    if any(k in s1 for k in [
        "astro", "oligo", "opc", "microgl", "endothel", "pericy",
        "vascular", "ependym", "fibro", "choroid", "bergmann",
        "macrophage", "leukocyte", "immune", "glial"
    ]) or any(k in s2 for k in [
        "astro", "oligodendrocyte", "oligodendrocyte precursor", "microglia",
        "vascular", "fibroblast", "ependymal", "choroid plexus", "bergmann"
    ]):
        return "non_neuronal"

    return "unknown"