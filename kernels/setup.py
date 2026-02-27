from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="inferx_kernels",
    ext_modules=[
        CUDAExtension(
            name="inferx_kernels",
            sources=["csrc/kv_quant_kernels.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math", "-arch=sm_80"],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
