"""Registers, local memory and size of every CUDA kernel in an object file.

    python scripts/kernel_stats.py [build/cpp/core/CMakeFiles/tetvox_core.dir/csrc/src/cuda.cu.o]

Reads the object with the toolkit's `cuobjdump` (docs/knowledge/build.md): `-elf` lists
`EIATTR_REGCOUNT` and `EIATTR_FRAME_SIZE` per kernel in `.nv.info`, where a non-zero frame size
means the kernel uses local memory, and `-sass` gives the instructions. The numbers belong to the
architecture the object was compiled for. `cuobjdump` is taken from beside the compiler `$CUDACXX`
names, else from PATH.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_OBJECT = Path("build/cpp/core/CMakeFiles/tetvox_core.dir/csrc/src/cuda.cu.o")
# Parts of a demangled kernel name that carry no information in the table.
NOISE = re.compile(r"^void |\((long, |tetvox::).*$|tetvox::cuda::|\(anonymous namespace\)::")


def find_cuobjdump() -> str:
    """The toolkit's cuobjdump: beside the compiler `$CUDACXX` names, else on PATH."""
    compiler = os.environ.get("CUDACXX")
    beside = shutil.which("cuobjdump", path=str(Path(compiler).parent)) if compiler else None
    tool = beside or shutil.which("cuobjdump")
    if tool is None:
        sys.exit("cuobjdump not found: set CUDACXX to the toolkit's nvcc or put cuobjdump on PATH")
    return tool


def run(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def attributes(elf: str, label: str) -> dict[str, str]:
    """Kernel (mangled) -> value of the `.nv.info` attribute printed as `label: value`."""
    return dict(re.findall(rf"function: (\S+)\(0x[0-9a-f]+\)\t{label}: (\S+)", elf))


def instruction_counts(sass: str) -> dict[str, int]:
    """Kernel (mangled) -> number of SASS instructions."""
    counts: dict[str, int] = {}
    kernel = ""
    for line in sass.splitlines():
        header = re.match(r"\s*Function : (\S+)", line)
        if header:
            kernel = header.group(1)
            counts[kernel] = 0
        elif kernel and re.match(r"\s*/\*[0-9a-f]{4}\*/\s+\S", line):
            counts[kernel] += 1
    return counts


def main(path: Path) -> None:
    cuobjdump = find_cuobjdump()
    elf = run(cuobjdump, "-elf", str(path))
    registers = attributes(elf, "register count")
    frames = attributes(elf, "frame size")  # absent for a kernel without a frame
    instructions = instruction_counts(run(cuobjdump, "-sass", str(path)))
    kernels = sorted(registers)
    demangled = subprocess.run(
        ["c++filt"], input="\n".join(kernels), capture_output=True, text=True, check=True
    ).stdout.splitlines()
    print(f"{'registers':>9} {'frame, B':>8} {'SASS':>5}  kernel")
    for name, kernel in sorted(zip(demangled, kernels, strict=True)):
        frame = int(frames.get(kernel, "0"), 16)
        print(f"{registers[kernel]:>9} {frame:>8} {instructions[kernel]:>5}  {NOISE.sub('', name)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OBJECT)
