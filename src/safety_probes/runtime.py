"""Explicit extraction precision and attention settings, with scoped restoration."""

from contextlib import contextmanager, nullcontext


def runtime_settings(protocol):
    model = protocol["model"]
    dtype = model.get("dtype")
    if dtype not in {"bfloat16", "float32"}:
        raise ValueError("supported extraction dtypes are bfloat16 and explicitly configured float32")
    defaults = {"weight_load_dtype": "bfloat16", "attention_implementation": "sdpa",
                "sdpa_backend": "auto", "float32_matmul_precision": "highest"}
    requested = model.get("runtime", {})
    if not isinstance(requested, dict) or set(requested) - set(defaults):
        raise ValueError("unsupported extraction runtime fields")
    if dtype == "float32" and set(requested) != set(defaults):
        raise ValueError("float32 extraction requires all explicit runtime settings")
    settings = {**defaults, **requested, "execution_dtype": dtype}
    if (settings["weight_load_dtype"] != "bfloat16" or settings["attention_implementation"] != "sdpa" or
        settings["sdpa_backend"] not in {"auto", "math"} or settings["float32_matmul_precision"] != "highest"):
        raise ValueError("unsupported extraction runtime setting")
    if dtype == "float32" and settings["sdpa_backend"] != "math":
        raise ValueError("the validated float32 candidate requires math attention")
    return settings


@contextmanager
def extraction_runtime(protocol):
    """Apply the recorded policy to every forward and restore process settings."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    settings = runtime_settings(protocol)
    previous_precision = torch.get_float32_matmul_precision()
    context = sdpa_kernel(SDPBackend.MATH) if settings["sdpa_backend"] == "math" else nullcontext()
    try:
        torch.set_float32_matmul_precision(settings["float32_matmul_precision"])
        with context:
            actual = {"float32_matmul_precision": torch.get_float32_matmul_precision(),
                      "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                      "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
                      "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
                      "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                      "cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled()}
            if actual["float32_matmul_precision"] != "highest" or actual["cuda_matmul_allow_tf32"]:
                raise ValueError("runtime did not apply the requested float32 precision")
            if settings["sdpa_backend"] == "math" and (
                not actual["math_sdp_enabled"] or any(actual[key] for key in
                    ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled"))):
                raise ValueError("runtime did not restrict attention to the math backend")
            yield actual
    finally:
        torch.set_float32_matmul_precision(previous_precision)
