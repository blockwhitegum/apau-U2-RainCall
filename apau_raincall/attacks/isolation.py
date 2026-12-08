"""Run the public-data attack worker in a capability-free Windows AppContainer."""

import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryFile
from uuid import uuid4


def _copy_runtime(destination):
    base = Path(sys.base_prefix)
    destination.mkdir()
    for name in ("python.exe", "python3.dll", f"python{sys.version_info.major}{sys.version_info.minor}.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        source = base / name
        if source.is_file():
            shutil.copyfile(source, destination / name)
    ignored = shutil.ignore_patterns("__pycache__", "site-packages", "test", "tests", "tkinter", "turtledemo", "idlelib")
    for name in ("DLLs", "Lib"):
        shutil.copytree(base / name, destination / name, ignore=ignored)
    for library in (base / "DLLs").glob("*.dll"):
        shutil.copyfile(library, destination / library.name)
    packages = destination / "Lib" / "site-packages"
    packages.mkdir()
    installed = Path(sysconfig.get_path("platlib"))
    for module in ("numpy", "numpy.libs"):
        source = installed / module
        if source.is_dir():
            shutil.copytree(source, packages / module, ignore=ignored)
    return destination / "python.exe"


class _Capabilities(ct.Structure):
    _fields_ = [("sid", ct.c_void_p), ("capabilities", ct.c_void_p),
                ("count", wt.DWORD), ("reserved", wt.DWORD)]


class _Startup(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("reserved", wt.LPWSTR), ("desktop", wt.LPWSTR), ("title", wt.LPWSTR),
        *[(key, wt.DWORD) for key in ("x", "y", "x_size", "y_size", "x_count", "y_count", "fill", "flags")],
        ("show", wt.WORD), ("reserved_size", wt.WORD), ("reserved_data", ct.c_void_p),
        ("stdin", wt.HANDLE), ("stdout", wt.HANDLE), ("stderr", wt.HANDLE),
    ]


class _StartupEx(ct.Structure):
    _fields_ = [("startup", _Startup), ("attributes", ct.c_void_p)]


class _Process(ct.Structure):
    _fields_ = [("process", wt.HANDLE), ("thread", wt.HANDLE), ("pid", wt.DWORD), ("tid", wt.DWORD)]


def _windows_apis():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    profile = ct.WinDLL("userenv", use_last_error=True)
    security = ct.WinDLL("advapi32", use_last_error=True)
    ptr = ct.c_void_p
    kernel.LocalFree.argtypes = [ptr]
    kernel.LocalFree.restype = ptr
    kernel.InitializeProcThreadAttributeList.argtypes = [ptr, wt.DWORD, wt.DWORD, ct.POINTER(ct.c_size_t)]
    kernel.UpdateProcThreadAttribute.argtypes = [ptr, wt.DWORD, ct.c_size_t, ptr, ct.c_size_t, ptr, ptr]
    kernel.DeleteProcThreadAttributeList.argtypes = [ptr]
    kernel.CreateProcessW.argtypes = [wt.LPCWSTR, wt.LPWSTR, ptr, ptr, wt.BOOL, wt.DWORD, ptr, wt.LPCWSTR,
                                      ct.POINTER(_StartupEx), ct.POINTER(_Process)]
    kernel.GetExitCodeProcess.argtypes = [wt.HANDLE, ct.POINTER(wt.DWORD)]
    kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    kernel.WaitForSingleObject.restype = wt.DWORD
    kernel.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    profile.CreateAppContainerProfile.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ptr, wt.DWORD, ct.POINTER(ptr)]
    profile.DeleteAppContainerProfile.argtypes = [wt.LPCWSTR]
    security.ConvertSidToStringSidW.argtypes = [ptr, ct.POINTER(wt.LPWSTR)]
    security.FreeSid.argtypes = [ptr]
    security.FreeSid.restype = ptr
    return kernel, profile, security


class PublicOnly:
    def __init__(self, scratch):
        if os.name != "nt":
            raise RuntimeError("RainCall's public-only runner requires Windows AppContainer")
        self.scratch = Path(scratch).resolve()
        self.name = "RainCall." + uuid4().hex
        self.kernel, self.profile, self.security = _windows_apis()

    def __enter__(self):
        self.sid = ct.c_void_p()
        status = self.profile.CreateAppContainerProfile(self.name, self.name, "Public audio worker",
                                                       None, 0, ct.byref(self.sid))
        if status:
            raise OSError(f"CreateAppContainerProfile returned 0x{status & 0xffffffff:08x}")
        try:
            string = wt.LPWSTR()
            if not self.security.ConvertSidToStringSidW(self.sid, ct.byref(string)):
                raise ct.WinError(ct.get_last_error())
            self.sid_text = string.value
            self.kernel.LocalFree(string)
            self.runtime = _copy_runtime(self.scratch / "runtime")
            self.grant_read(self.runtime.parent)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        self.security.FreeSid(self.sid)
        self.profile.DeleteAppContainerProfile(self.name)

    def grant_read(self, path):
        subprocess.run(["icacls.exe", str(path), "/grant", f"*{self.sid_text}:(OI)(CI)(RX)", "/Q"],
                       capture_output=True, check=True)

    def run(self, script, cwd, *args, timeout=180):
        import msvcrt

        command = ct.create_unicode_buffer(subprocess.list2cmdline(
            [str(self.runtime), "-I", "-B", str(script), *map(str, args)]))
        root = os.environ["SystemRoot"]
        environment = {
            "SystemRoot": root, "WINDIR": root, "PATH": str(self.runtime.parent) + ";" + root + "\\System32",
            "TEMP": str(self.scratch), "TMP": str(self.scratch),
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        }
        for key in ("APPDATA", "LOCALAPPDATA", "USERPROFILE", "ProgramData", "SystemDrive",
                    "ProgramFiles", "ProgramFiles(x86)", "ALLUSERSPROFILE"):
            if key in os.environ:
                environment[key] = os.environ[key]
        env = ct.create_unicode_buffer("\0".join(f"{name}={value}" for name, value in sorted(environment.items())) +
                                       "\0\0")
        with open(os.devnull, "rb") as stdin, TemporaryFile("w+b") as stdout, TemporaryFile("w+b") as stderr:
            handles = (wt.HANDLE * 3)(*(msvcrt.get_osfhandle(f.fileno()) for f in (stdin, stdout, stderr)))
            for handle in handles:
                os.set_handle_inheritable(handle, True)
            cap = _Capabilities(self.sid, None, 0, 0)
            needed = ct.c_size_t()
            self.kernel.InitializeProcThreadAttributeList(None, 2, 0, ct.byref(needed))
            attributes = ct.create_string_buffer(needed.value)
            if not self.kernel.InitializeProcThreadAttributeList(attributes, 2, 0, ct.byref(needed)):
                raise ct.WinError(ct.get_last_error())
            try:
                for attribute, value in ((0x00020009, cap), (0x00020002, handles)):
                    if not self.kernel.UpdateProcThreadAttribute(attributes, 0, attribute,
                                                                 ct.byref(value), ct.sizeof(value), None, None):
                        raise ct.WinError(ct.get_last_error())
                startup = _StartupEx()
                startup.attributes = ct.addressof(attributes)
                startup.startup.cb = ct.sizeof(startup)
                startup.startup.flags = 0x100
                startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = handles
                process = _Process()
                # EXTENDED_STARTUPINFO_PRESENT, CREATE_UNICODE_ENVIRONMENT, CREATE_NO_WINDOW
                if not self.kernel.CreateProcessW(str(self.runtime), command, None, None, True,
                                                  0x08080400, env, str(cwd), ct.byref(startup), ct.byref(process)):
                    raise ct.WinError(ct.get_last_error())
            finally:
                self.kernel.DeleteProcThreadAttributeList(attributes)
            self.kernel.CloseHandle(process.thread)
            try:
                wait = self.kernel.WaitForSingleObject(process.process, int(timeout * 1000))
                if wait == 258:
                    self.kernel.TerminateProcess(process.process, 1)
                    raise TimeoutError("The isolated attack exceeded its execution limit")
                if wait:
                    raise ct.WinError(ct.get_last_error())
                status = wt.DWORD()
                if not self.kernel.GetExitCodeProcess(process.process, ct.byref(status)):
                    raise ct.WinError(ct.get_last_error())
            finally:
                self.kernel.CloseHandle(process.process)
            stdout.seek(0)
            stderr.seek(0)
            output, errors = stdout.read(), stderr.read()
        if status.value:
            raise RuntimeError(f"Isolated attack exited with {status.value}: {errors.decode('utf-8', 'replace')}")
        return output
