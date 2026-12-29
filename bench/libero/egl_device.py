#!/usr/bin/env python
"""Pick the EGL device for the LIBERO workers' renderer; print its index (for MUJOCO_EGL_DEVICE_ID) on the last line.

robosuite's EGL context (robosuite/renderers/context/egl_context.py) takes MUJOCO_EGL_DEVICE_ID, else the value of
CUDA_VISIBLE_DEVICES, as an index into eglQueryDevicesEXT(), whose order is EGL's (vendor libraries in glvnd order,
then their devices), not CUDA's. This initialises the devices in order, each in its own subprocess (a driver that
cannot handle a device may crash the process), logs the vendor strings, and prints the index of the first device
from --vendor (default NVIDIA), so that the renderer runs on the job's GPU and never silently on Mesa's software
rasteriser (about 0.3 s per LIBERO step on this node). Exit status 1 if no such device initialises.

  MUJOCO_GL=egl envs/libero/.venv/bin/python -I bench/libero/egl_device.py
"""
import argparse
import importlib.util
import os
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def load_egl_ext():
    """mujoco/egl/egl_ext.py by path: importing mujoco or mujoco.egl would already initialise a display."""
    spec = importlib.util.find_spec("mujoco")
    if spec is None or spec.origin is None:
        raise SystemExit("mujoco is not installed in this environment")
    path = os.path.join(os.path.dirname(spec.origin), "egl", "egl_ext.py")
    mod_spec = importlib.util.spec_from_file_location("mujoco_egl_ext", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


def probe(index: int) -> None:
    """Child: initialise device `index`; print its vendor string, exit 3 if it does not initialise."""
    egl = load_egl_ext()
    from OpenGL import error

    device = egl.eglQueryDevicesEXT()[index]
    display = egl.eglGetPlatformDisplayEXT(egl.EGL_PLATFORM_DEVICE_EXT, device, None)
    if display == egl.EGL_NO_DISPLAY or egl.eglGetError() != egl.EGL_SUCCESS:
        raise SystemExit(3)
    try:
        ok = egl.eglInitialize(display, None, None)
    except error.GLError:
        raise SystemExit(3) from None
    if ok != egl.EGL_TRUE or egl.eglGetError() != egl.EGL_SUCCESS:
        raise SystemExit(3)
    raw = egl.eglQueryString(display, egl.EGL_VENDOR)
    print(raw.decode(errors="replace") if raw else "?")
    egl.eglTerminate(display)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vendor", default="NVIDIA", help="required substring of the EGL vendor string")
    p.add_argument("--probe", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.probe is not None:
        probe(args.probe)
        return
    n = len(load_egl_ext().eglQueryDevicesEXT())
    for i in range(n):
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--probe", str(i)],
                           capture_output=True, text=True, timeout=120)
        vendor = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
        status = "ok" if vendor else ("does not initialise" if r.returncode == 3 else f"probe exit {r.returncode}")
        print(f"EGL device {i} of {n}: {status}{', vendor ' + vendor if vendor else ''}", file=sys.stderr)
        if vendor and args.vendor.lower() in vendor.lower():
            print(i)
            return
    print(f"no EGL device from vendor {args.vendor!r} among {n}", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
