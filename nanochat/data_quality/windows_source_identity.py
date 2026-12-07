"""Windows file identity for pinned corpus reads."""

import ctypes
from ctypes import wintypes
import msvcrt
import os
import stat


class FileIdInfo(ctypes.Structure):
    _fields_ = [("volume", ctypes.c_ulonglong), ("identifier", ctypes.c_ubyte * 16)]


class FileBasicInfo(ctypes.Structure):
    _fields_ = [("created", ctypes.c_longlong), ("accessed", ctypes.c_longlong),
                ("written", ctypes.c_longlong), ("changed", ctypes.c_longlong), ("attributes", wintypes.DWORD)]


kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                               wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
kernel.CreateFileW.restype = wintypes.HANDLE
kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
kernel.GetFileInformationByHandleEx.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL
_INVALID_HANDLE = ctypes.c_void_p(-1).value
_FILE_SHARE_ALL = 0x7  # read, write and delete
_OPEN_REPARSE_POINT = 0x00200000
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def open_source(path):
    handle = kernel.CreateFileW(str(path), 0x80000000, _FILE_SHARE_ALL, None, 3, _OPEN_REPARSE_POINT, None)
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(descriptor, "rb")


def handle_signature(handle):
    descriptor = handle.fileno()
    raw = msvcrt.get_osfhandle(descriptor)
    identity, basic = FileIdInfo(), FileBasicInfo()
    for info_class, value in ((18, identity), (0, basic)):
        if not kernel.GetFileInformationByHandleEx(raw, info_class, ctypes.byref(value), ctypes.sizeof(value)):
            raise ctypes.WinError(ctypes.get_last_error())
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or basic.attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise RuntimeError("source is not a regular file")
    return (identity.volume, int.from_bytes(identity.identifier, "little"), info.st_size,
            basic.written, basic.changed)
